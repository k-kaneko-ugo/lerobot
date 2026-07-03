# pi0.5 Subtask Prediction — Verification

Tools to verify that the pi0.5 subtask-prediction feature (discrete subtask cross-entropy loss +
two-stage hierarchical inference + knowledge insulation) behaves as described in the
[π0.5 paper](https://arxiv.org/abs/2504.16054).

Verification is split into four tiers, from cheap/mechanical to expensive/semantic:

| Tier | What it proves | Where | Needs |
| --- | --- | --- | --- |
| **A** | Mechanics: attention-mask shape (bidirectional prefix / causal subtask), knowledge-insulation stop-gradient, tensor shapes, decode round-trip, OFF-path backward compat | `tests/policies/pi0_pi05/test_pi05_subtask.py` (pytest) | CPU (mask/config/processor tests); CUDA + HF token for training/inference tests |
| **B** | Semantics: the subtask head actually **learns** and the decoded subtask **reproduces the trained label** (catches the openpi [#701](https://github.com/Physical-Intelligence/openpi/issues/701) BOS-misalignment first-word-drop bug) | `verify_pi05_subtask.py overfit` | GPU + checkpoint |
| **C** | What subtask capability is **latent in a pretrained checkpoint** before fine-tuning | `verify_pi05_subtask.py probe` | GPU + checkpoint |
| **D** | Cross-check prompt/decoding vs the reference fork [LisavilaLee/openpi_with_subtask](https://github.com/LisavilaLee/openpi_with_subtask) | manual | — |

## Running

```bash
pip install -e ".[pi]"
huggingface-cli login   # needed to pull lerobot/pi05_base and the PaliGemma tokenizer

# Tier A (mechanical) — runs in CI-style pytest
pytest tests/policies/pi0_pi05/test_pi05_subtask.py -v

# Tier B (semantic: overfit + label reproduction) — the definitive "matches the paper" check
python examples/pi05_subtask/verify_pi05_subtask.py overfit \
    --pretrained lerobot/pi05_base --steps 300 --device cuda

# Tier C (zero-shot probe of the base checkpoint)
python examples/pi05_subtask/verify_pi05_subtask.py probe \
    --pretrained lerobot/pi05_base --task "clean up the table" --device cuda
```

`overfit` exits non-zero if either the subtask cross-entropy fails to collapse below
`--ce-threshold` **or** the decoded subtask does not reproduce the trained label — the latter is the
strong signal that the train/inference BOS layout of the subtask segment is aligned.

## Notes

* Inputs (pixels/state) in these scripts are synthetic but **fixed per run**; the overfit check only
  needs constant inputs so the model can memorise the observation→subtask mapping.
* `--pretrained none` initializes from scratch (much slower to overfit; use only when you cannot pull
  a checkpoint).
* These scripts are intentionally **not** part of the pytest suite: they download a multi-GB
  checkpoint and require a GPU.
