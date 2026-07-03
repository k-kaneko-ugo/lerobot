#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for pi0.5 subtask prediction (discrete token loss + two-stage hierarchical inference)."""

import pytest
import torch

pytest.importorskip("transformers")

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.pi05 import (  # noqa: E402
    PI05Config,
    PI05Policy,
    make_pi05_pre_post_processors,
)
from lerobot.utils.constants import (  # noqa: E402
    OBS_LANGUAGE_SUBTASK_ATTENTION_MASK,
    OBS_LANGUAGE_SUBTASK_TOKENS,
)
from lerobot.utils.random_utils import set_seed  # noqa: E402
from tests.utils import require_cuda, require_hf_token  # noqa: E402


def _make_config(**overrides) -> PI05Config:
    config = PI05Config(max_action_dim=7, max_state_dim=14, dtype="float32", **overrides)
    config.input_features = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(14,)),
        "observation.images.base_0_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
    }
    config.output_features = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
    }
    return config


def _make_dataset_stats():
    return {
        "observation.state": {
            "mean": torch.zeros(14),
            "std": torch.ones(14),
            "min": torch.zeros(14),
            "max": torch.ones(14),
            "q01": torch.zeros(14),
            "q99": torch.ones(14),
        },
        "action": {
            "mean": torch.zeros(7),
            "std": torch.ones(7),
            "min": torch.zeros(7),
            "max": torch.ones(7),
            "q01": torch.zeros(7),
            "q99": torch.ones(7),
        },
        "observation.images.base_0_rgb": {
            "mean": torch.zeros(3, 224, 224),
            "std": torch.ones(3, 224, 224),
            "q01": torch.zeros(3, 224, 224),
            "q99": torch.ones(3, 224, 224),
        },
    }


def _make_batch(batch_size=1, device="cpu", with_subtask=True):
    batch = {
        "observation.state": torch.randn(batch_size, 14, dtype=torch.float32, device=device),
        "action": torch.randn(batch_size, 50, 7, dtype=torch.float32, device=device),
        "observation.images.base_0_rgb": torch.rand(
            batch_size, 3, 224, 224, dtype=torch.float32, device=device
        ),
        "task": ["Assemble the robot arm"] * batch_size,
    }
    if with_subtask:
        batch["subtask"] = ["pick up the screw"] * batch_size
    return batch


class TestSegmentedAttentionMask:
    """Unit tests for the segmented 2D attention mask (no model weights needed)."""

    def _build_mask(self, segments, pad_masks):
        # Use the unbound helper without instantiating the (large) model
        from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch

        return PI05Pytorch._build_segmented_attention_mask(None, segments, pad_masks)

    def test_bidirectional_and_causal_blocks(self):
        bsize, n_img, n_lang, n_sub = 2, 3, 4, 3
        total = n_img + n_lang + n_sub
        pad = torch.ones(bsize, total, dtype=torch.bool)
        segments = [("bidirectional", n_img), ("bidirectional", n_lang), ("causal", n_sub)]

        mask = self._build_mask(segments, pad)
        assert mask.shape == (bsize, total, total)

        # Images + language: full bidirectional attention among themselves
        assert mask[:, : n_img + n_lang, : n_img + n_lang].all()
        # Prefix (images + language) must NOT attend to the subtask segment
        assert not mask[:, : n_img + n_lang, n_img + n_lang :].any()
        # Subtask attends fully to the prefix
        assert mask[:, n_img + n_lang :, : n_img + n_lang].all()
        # Subtask attends causally (lower-triangular) among itself
        sub_block = mask[0, n_img + n_lang :, n_img + n_lang :]
        expected = torch.tril(torch.ones(n_sub, n_sub, dtype=torch.bool))
        assert torch.equal(sub_block, expected)

    def test_padding_is_masked(self):
        bsize, n_lang, n_sub = 1, 4, 3
        total = n_lang + n_sub
        pad = torch.ones(bsize, total, dtype=torch.bool)
        pad[:, 2] = False  # padded language position
        pad[:, -1] = False  # padded subtask position
        segments = [("bidirectional", n_lang), ("causal", n_sub)]

        mask = self._build_mask(segments, pad)
        # No token attends to a padded position, padded positions attend to nothing
        assert not mask[:, :, 2].any()
        assert not mask[:, 2, :].any()
        assert not mask[:, :, -1].any()
        assert not mask[:, -1, :].any()


class TestSubtaskConfig:
    def test_defaults_off(self):
        config = _make_config()
        assert config.predict_subtask is False
        assert config.hierarchical_inference is False

    def test_max_subtask_tokens_validation(self):
        with pytest.raises(ValueError, match="max_subtask_tokens"):
            _make_config(max_subtask_tokens=0)
        with pytest.raises(ValueError, match="max_subtask_tokens"):
            _make_config(max_subtask_tokens=999)


class TestSubtaskProcessor:
    def test_prompt_uses_subtask_marker(self):
        from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
        from lerobot.types import TransitionKey

        step = Pi05PrepareStateTokenizerProcessorStep(max_state_dim=14, use_subtask_prompt=True)
        transition = {
            TransitionKey.OBSERVATION: {"observation.state": torch.zeros(1, 14)},
            TransitionKey.COMPLEMENTARY_DATA: {
                "task": ["assemble the arm"],
                "subtask": ["pick_up the\nscrew"],
            },
        }
        result = step(transition)
        prompt = result[TransitionKey.COMPLEMENTARY_DATA]["task"][0]
        assert prompt.startswith("Task: assemble the arm, State: ")
        assert prompt.endswith("\nSubtask: ")
        # Subtask string cleaned like the task
        assert result[TransitionKey.COMPLEMENTARY_DATA]["subtask"] == ["pick up the screw"]

    def test_prompt_keeps_action_marker_when_disabled(self):
        from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
        from lerobot.types import TransitionKey

        step = Pi05PrepareStateTokenizerProcessorStep(max_state_dim=14, use_subtask_prompt=False)
        transition = {
            TransitionKey.OBSERVATION: {"observation.state": torch.zeros(1, 14)},
            TransitionKey.COMPLEMENTARY_DATA: {"task": ["assemble the arm"]},
        }
        result = step(transition)
        prompt = result[TransitionKey.COMPLEMENTARY_DATA]["task"][0]
        assert prompt.endswith("\nAction: ")

    @require_hf_token
    def test_subtask_tokens_have_bos_and_eos(self):
        config = _make_config(predict_subtask=True)
        preprocessor, _ = make_pi05_pre_post_processors(config=config, dataset_stats=_make_dataset_stats())
        batch = preprocessor(_make_batch())

        assert OBS_LANGUAGE_SUBTASK_TOKENS in batch
        tokens = batch[OBS_LANGUAGE_SUBTASK_TOKENS]
        masks = batch[OBS_LANGUAGE_SUBTASK_ATTENTION_MASK]
        assert tokens.shape[1] == config.max_subtask_tokens

        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("google/paligemma-3b-pt-224")
        valid = tokens[0][masks[0]]
        assert valid[0].item() == tok.bos_token_id
        assert valid[-1].item() == tok.eos_token_id


@require_cuda
@require_hf_token
class TestSubtaskTraining:
    def test_forward_with_subtask_loss(self):
        set_seed(42)
        config = _make_config(predict_subtask=True, knowledge_insulation=True)
        policy = PI05Policy(config)
        preprocessor, _ = make_pi05_pre_post_processors(config=config, dataset_stats=_make_dataset_stats())
        batch = preprocessor(_make_batch(device=config.device))

        loss, loss_dict = policy.forward(batch)
        assert "ce_loss" in loss_dict
        assert "mse_loss" in loss_dict
        assert loss.requires_grad
        loss.backward()

        # Knowledge insulation: the flow-matching loss must not push gradients into the VLM.
        # With CE + KI both on, the VLM still gets gradients from the CE term - just check finite.
        assert torch.isfinite(loss)

    def test_knowledge_insulation_blocks_action_gradients(self):
        """With subtask_loss_weight=0 (only the action loss backpropagated), KI must leave the
        VLM without gradients."""
        set_seed(42)
        config = _make_config(predict_subtask=True, knowledge_insulation=True, subtask_loss_weight=0.0)
        policy = PI05Policy(config)
        preprocessor, _ = make_pi05_pre_post_processors(config=config, dataset_stats=_make_dataset_stats())
        batch = preprocessor(_make_batch(device=config.device))

        images, img_masks = policy._preprocess_images(batch)
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        tokens = batch[OBS_LANGUAGE_TOKENS]
        masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        subtask_tokens = batch[OBS_LANGUAGE_SUBTASK_TOKENS]
        subtask_masks = batch[OBS_LANGUAGE_SUBTASK_ATTENTION_MASK]
        actions = policy.prepare_action(batch)
        noise = policy.model.sample_noise(actions.shape, actions.device)
        time = policy.model.sample_time(actions.shape[0], actions.device)

        losses, _ce = policy.model.forward_with_subtask_loss(
            images, img_masks, tokens, masks, subtask_tokens, subtask_masks, actions, noise, time
        )
        losses.mean().backward()

        vlm_lang = policy.model.paligemma_with_expert.paligemma.model.language_model
        for name, p in vlm_lang.named_parameters():
            assert p.grad is None or torch.all(p.grad == 0), f"VLM param {name} received action grads"

        expert = policy.model.paligemma_with_expert.gemma_expert
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in expert.parameters()), (
            "action expert received no gradients"
        )

    def test_fallback_without_subtask_labels(self):
        set_seed(42)
        config = _make_config(predict_subtask=True)
        policy = PI05Policy(config)
        preprocessor, _ = make_pi05_pre_post_processors(config=config, dataset_stats=_make_dataset_stats())
        batch = preprocessor(_make_batch(device=config.device, with_subtask=False))

        loss, loss_dict = policy.forward(batch)
        assert "ce_loss" not in loss_dict
        assert torch.isfinite(loss)


@require_cuda
@require_hf_token
class TestHierarchicalInference:
    def test_two_stage_action_prediction(self):
        set_seed(42)
        config = _make_config(predict_subtask=True, hierarchical_inference=True)
        policy = PI05Policy(config)
        preprocessor, _ = make_pi05_pre_post_processors(config=config, dataset_stats=_make_dataset_stats())
        batch = preprocessor(_make_batch(device=config.device, with_subtask=False))

        with torch.no_grad():
            action = policy.select_action(batch)
        assert action.shape[-1] == 7
        # A decoded subtask should have been recorded (text may be gibberish for untrained heads)
        assert policy.last_decoded_subtask is not None
        assert len(policy.last_decoded_subtask) == 1

    def test_decode_subtask_shapes(self):
        set_seed(42)
        config = _make_config(predict_subtask=True, hierarchical_inference=True)
        policy = PI05Policy(config)
        preprocessor, _ = make_pi05_pre_post_processors(config=config, dataset_stats=_make_dataset_stats())
        batch = preprocessor(_make_batch(device=config.device, with_subtask=False))

        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        images, img_masks = policy._preprocess_images(batch)
        tokens = batch[OBS_LANGUAGE_TOKENS]
        masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

        generated, gen_masks = policy.model.decode_subtask(images, img_masks, tokens, masks)
        assert generated.shape == (1, config.max_subtask_tokens - 1)
        assert gen_masks.shape == generated.shape
        assert gen_masks.dtype == torch.bool

        subtask_tokens, subtask_masks = policy._build_subtask_segment(generated, gen_masks)
        assert subtask_tokens.shape == (1, config.max_subtask_tokens)
        assert subtask_masks[0, 0].item() is True  # BOS is always valid
