# pi05 論文準拠サブタスク機構の実装 + 自社HW組み立てタスク向けLoRAチューニング

> このドキュメントは実装時の設計計画をそのまま保存したものです。使い方は
> [policy_pi05_README.md](policy_pi05_README.md) の "Subtask Prediction (Hierarchical Inference)"
> セクションを参照してください。

## Context

π0.5論文 ([arXiv:2504.16054](https://arxiv.org/abs/2504.16054)) は2段階の階層推論を行う:
1. **高レベル (HL)**: 観測 + HL指令 (例:「部品を組み立てて」) から、VLMが自己回帰でサブタスクテキスト (例:「ネジを拾う」) をデコード — π(ℓ̂|o,ℓ)
2. **低レベル (LL)**: サブタスク条件付きで flow-matching action expert が行動チャンクを予測 — π(a|o,ℓ̂)

学習損失 = サブタスクトークンの交差エントロピー + α·flow-matching MSE (論文 post-training は α=10)。

**ギャップ**: LeRobot pi05 (OpenPI 移植) は flow-matching 損失のみで、サブタスク予測・離散トークン損失・2段階推論は未実装 ([openpi#664](https://github.com/Physical-Intelligence/openpi/issues/664), [lerobot#2464](https://github.com/huggingface/lerobot/issues/2464))。

**目的**: 自社セミヒューマノイドロボット (実機) で**自社ロボットの組み立て**を VTLA として実行するため、pi05 へ論文準拠のサブタスク機構 (学習+推論フル実装) を追加し、HL指令+サブタスクを LoRA でチューニング可能にする。データは実機テレオペで収集予定 (触覚あり/なし両方、未収集)。**今回のスコープは触覚なし (V+L+A)** — 触覚 (タクタイル画像/アレイ) は将来フェーズ (拡張ポイントは下記「エンコーダーと論文との差分」参照)。

## 参照実装

### コミュニティフォーク: [LisavilaLee/openpi_with_subtask](https://github.com/LisavilaLee/openpi_with_subtask) (JAX)
- プロンプト: 学習 `"Task: {HL指令}. Subtask: "` + subtaskトークン + EOS / 推論は同プレフィックスから自己回帰生成
- マスク: プレフィックス双方向 (ar=0)、subtask 部 causal (ar=1)。loss_mask は subtask 部のみ True
- CE損失: subtask 位置の hidden → tied embedding で logits → マスク付き平均 NLL。`subtask_loss + flow_loss` を加算 (重みなし)
- 生成: `generate_subtask` — プレフィックス KV キャッシュ → greedy argmax → 全バッチ EOS (id=1) で停止, max 50 tokens
- 推論頻度: HL プロンプトが変わらない限りサブタスクをキャッシュ
- **未実装**: knowledge insulation (stop-gradient) — 本実装では config フラグで追加する

### コード移植元: pi0_fast (編集対象はあくまで pi05)
現状の `modeling_pi05.py` には CE 損失・自己回帰デコード・causal マスクの機構が**存在しない**ため新規実装が必要。その際、同リポジトリの [modeling_pi0_fast.py](../../src/lerobot/policies/pi0_fast/modeling_pi0_fast.py) が**同一の `PaliGemmaWithExpertModel` バックボーン上でこれらを動作実証済み**なので、コピー元として使う (編集対象ファイルは `modeling_pi05.py`、pi0_fast は変更しない):
- tied `lm_head` からの logits (`:562,614,707`)
- シフト CE 損失 (`logits[:, :-1]` → `targets[:, 1:]`, マスク付き平均, `:560-587`)
- 自己回帰デコード (KV キャッシュ版 `:690` / naive 版 `:595`)
- セグメント式 attention mask (`_create_custom_attention_mask_fast` `:454-488`): 画像+言語は双方向、離散トークン部は causal

### LeRobot pi05 の再利用資産
| 資産 | 場所 | 状態 |
|---|---|---|
| lm_head (tied) | [modeling_pi05.py](../../src/lerobot/policies/pi05/modeling_pi05.py) | checkpoint の `lm_head.weight` を `embed_tokens.weight` にコピー済 → **テキスト生成に新規重み不要** |
| subtask トークナイズ | [tokenizer_processor.py](../../src/lerobot/processor/tokenizer_processor.py) | complementary_data の `subtask` → `OBS_LANGUAGE_SUBTASK_TOKENS`/`..._ATTENTION_MASK` 出力済 |
| プロンプト構築 | [processor_pi05.py](../../src/lerobot/policies/pi05/processor_pi05.py) `Pi05PrepareStateTokenizerProcessorStep` | `f"Task: {task}, State: {state};\nAction: "` (state は256bin離散化テキスト) |
| subtask アノテーション | `src/lerobot/annotations/steerable_pipeline/` (plan_subtasks), `src/lerobot/data_processing/sarm_annotations/` | データセットへの subtask 付与パイプライン既存 |
| LoRA/PEFT | `PeftConfig` ([default.py](../../src/lerobot/configs/default.py)), `wrap_with_peft` ([pretrained.py](../../src/lerobot/policies/pretrained.py)), CLI `--peft.*` | フル実装済。pi05 デフォルト target_modules は expert q/v proj + 射影層のみ → 拡張必要 |

---

## 実装内容

### 1. Config — [configuration_pi05.py](../../src/lerobot/policies/pi05/configuration_pi05.py)
`PI05Config` に追加 (全てデフォルト OFF/no-op = 既存チェックポイント完全互換):
```python
predict_subtask: bool = False          # 学習: subtask CE 損失を有効化
hierarchical_inference: bool = False   # 推論: 2段階デコードを有効化
subtask_loss_weight: float = 1.0       # loss = mse + w * ce (論文はflow側にα=10; 両項ログして調整)
knowledge_insulation: bool = True      # action expert → VLM の勾配を遮断 (predict_subtask時のみ有効)
max_subtask_tokens: int = 48
subtask_temperature: float = 0.0       # 0.0 = greedy
subtask_use_kv_cache: bool = True
```
`__post_init__` 検証: `max_subtask_tokens <= tokenizer_max_length`; `hierarchical_inference and not predict_subtask` → warn; `predict_subtask and train_expert_only` → warn (VLM凍結ではLoRAアダプタ経由でしか学習されない)。

### 2. 学習 — [modeling_pi05.py](../../src/lerobot/policies/pi05/modeling_pi05.py)
- **`PaliGemmaWithExpertModel.forward` は変更しない** (prefix の last_hidden_state は返却済み。logits 化は外側で `paligemma.lm_head` を適用 — pi0_fast 方式)
- `PI05Policy.__init__`: `language_tokenizer` を追加 (`google/paligemma-3b-pt-224`, lazy load、OFF 時はロードしない)
- **新規 `embed_prefix_with_subtask(...)`**: 既存 `embed_prefix` をベースに subtask 教師トークンをプレフィックス末尾に追加。attention mask は `_create_custom_attention_mask_fast` を移植したセグメント式ヘルパー `_build_segmented_attention_mask` で明示構築 (画像+HL指令: 双方向 / subtask→prefix: True / subtask→subtask: `torch.tril`)。cumsum トリックは使わない
- **新規 `forward_with_subtask_loss(...)`** → `(mse_loss, ce_loss)`:
  1. flow-matching 準備は既存 `forward` と同一
  2. **Knowledge Insulation (2パス, `knowledge_insulation=True` 時)**: Pass1 = prefix のみ (`adarms_cond=[None,None]`) で VLM に CE 勾配 / Pass2 = 検出した prefix KV キャッシュを detach してから suffix と結合する joint パスで action 勾配は VLM に届かない。False 時は 1パス joint。gradient checkpointing 有効時は `use_cache=False` が強制されるため、CE パス (checkpointed, 勾配あり) と KV キャッシュ生成パス (`torch.no_grad()`, checkpointing 一時無効化) を分離
  3. CE: `lm_head(subtask_hidden.float())[:, :-1]` vs `subtask_tokens[:, 1:]`、マスク付き平均 (pi0_fast を移植)
- `PI05Policy.forward`: `predict_subtask` かつ subtask テンソルあり → `loss = mse_mean + subtask_loss_weight * ce`、`loss_dict` に `ce_loss`/`mse_loss` を記録。それ以外は既存パスへフォールバック (torch.compile は既存 forward のみ、新パスは compile 対象外)
- プロンプトテンプレート (processor 側): subtask あり時は `f"Task: {HL}, State: {state};\nSubtask: "` + subtask + EOS (フォークのテンプレートと pi05 の state-as-text を融合)

### 3. 推論: 2段階デコード
- **新規 `PI05Pytorch.decode_subtask(...)`**: pi0_fast の `sample_actions_fast_kv_cache` を移植。プレフィックス (画像+HL指令+state+BOS) をプレフィル → `lm_head(last_hidden)` → greedy/サンプリング → **EOS 早期停止を追加** (per-batch finished 追跡)。KVキャッシュ版/naive版の両方をサポート (`subtask_use_kv_cache`)
- **新規 `PI05Policy._build_subtask_segment(generated_tokens, generated_masks)`**: decode 結果を学習時と同じ `[BOS, subtask..., EOS, pad]` レイアウトに整形
- `PI05Policy.predict_action_chunk`: `hierarchical_inference=True` なら `decode_subtask` → `_build_subtask_segment` → `sample_actions(..., subtask_tokens=..., subtask_masks=...)`。`select_action` は変更不要、RTC 互換。生成された subtask テキストは `policy.last_decoded_subtask` で確認可能
- 再生成頻度: 毎チャンク生成をデフォルトとする

### 4. LoRA — `PI05Policy._get_default_peft_targets`
`predict_subtask or hierarchical_inference` で分岐。ON 時は VLM language_model の attn+MLP を追加 (OpenPI 準拠: VLM rank 16 / expert rank 32):
```python
target_modules = (
  r".*\.gemma_expert\..*\.self_attn\.(q|v)_proj"
  r"|.*\.paligemma\.model\.language_model\.layers\.\d+\.self_attn\.(q|k|v|o)_proj"
  r"|.*\.paligemma\.model\.language_model\.layers\.\d+\.mlp\.(gate|up|down)_proj"
  r"|model\.(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out)"
)
# r=32 (expert), rank_pattern/alpha_pattern で language_model 系は 16
```
lm_head/embed_tokens は LoRA 対象にしない (tied weight のため)。CLI の `--peft.r` デフォルト (16) が上書きするため、学習時は明示的に `--peft.r=32` を指定する必要がある。

### 5. エンコーダーと論文との差分
- **Vision**: PaliGemma の SigLIP (224×224) — 論文/openpi と同一、差分なし
- **State**: 256bin 離散化テキストとしてプロンプトに注入 — openpi pi05 と同一、差分なし
- **Action**: flow-matching action expert (gemma_300m, AdaRMS 時刻条件付け) — 差分なし
- **欠落はサブタスク機構のみ** (本実装で追加)
- **触覚 (将来フェーズ)**: 論文・pi05 とも触覚入力は存在しない。タクタイル画像/アレイ形式なら、(a) 追加カメラチャンネル (`observation.images.tactile_*`) として既存 SigLIP に流す (実装最小・事前学習分布外がリスク)、(b) 専用エンコーダ+射影で prefix にトークン注入 (本命だが実装大)。本実装では prefix 構築を `embed_prefix_with_subtask` に集約するため、どちらの拡張も同メソッドへの追加で済む構造にしておく

### 6. データ準備ワークフロー (自社組み立てデータ、これから収集)
1. 実機テレオペで組み立てデモを LeRobotDataset として収集 (触覚あり/なし両方。触覚データは今回は学習入力に使わず記録のみ推奨 — 後続フェーズで利用可能に)。task 文字列 = HL指令「部品Aを組み立てる」等
2. subtask 付与: 既存 `steerable_pipeline` (plan_subtasks プロンプト) で自動アノテーション、または手動でフレーム区間ごとに subtask ラベル → `complementary_data["subtask"]` / `language_persistent` (style="subtask") に格納
3. quantile stats 変換 (`augment_dataset_quantile_stats.py`) — pi05 は QUANTILES 正規化
4. LoRA 学習:
```bash
lerobot-train --dataset.repo_id=<自社組立データ> --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_base \
  --policy.predict_subtask=true --policy.knowledge_insulation=true \
  --peft.method_type=LORA --peft.r=32 \
  --policy.gradient_checkpointing=true --policy.dtype=bfloat16
```

## 変更ファイル
- `src/lerobot/policies/pi05/configuration_pi05.py` — config 追加
- `src/lerobot/policies/pi05/modeling_pi05.py` — 学習 CE/KI、decode_subtask、2段階推論、PEFT targets
- `src/lerobot/policies/pi05/processor_pi05.py` — subtask 込みプロンプト構築
- `src/lerobot/processor/tokenizer_processor.py` — subtask トークン化 (EOS付与・専用max_length)
- `src/lerobot/processor/converters.py` — `subtask` を complementary data キーに追加
- `src/lerobot/scripts/lerobot_train.py` — pretrained からの fine-tune 時の processor override
- `tests/policies/pi0_pi05/test_pi05_subtask.py` — 新規テスト (Tier A)
- `examples/pi05_subtask/` — GPU実機検証スクリプト (Tier B/C、詳細は README 参照)

## リスクと対策
1. **causal subtask × 双方向 prefix のマスク** (最大リスク) → セグメント式ヘルパーで明示構築 + マスク形状の単体テスト
2. **tied lm_head の正当性** → 初回使用時に `lm_head.weight == embed_tokens.weight` をアサート、logits 計算前に float32 化
3. **AdaRMS は expert のみ** → VLM/CE パスは常に `adarms_cond=[None,None]`
4. **後方互換** → 全フラグ OFF がデフォルト、OFF 時は既存コードパスに一切触れない
5. **損失スケール** → `subtask_loss_weight` を公開し ce/mse を個別ログ
6. **subtask なしデータ** → CE は subtask テンソル存在時のみ有効。`predict_subtask=True` なのに subtask が来ない場合は warn

## 実装順序と検証
1. Config + validation → 2. processor のプロンプト/マスク → 3. `embed_prefix_with_subtask` + マスクヘルパー → 4. `forward_with_subtask_loss` (KI 2パス) → 5. `PI05Policy.forward` 配線 → 6. `decode_subtask` → 7. 2段階推論 → 8. PEFT targets 拡張 → 9. テスト

---

## 【追記 2026-07-04】検証設計のギャップと分担

**発覚した抜け**: 当初の検証節は「機構スモーク (Tier A)」と「学習が回る」までしか定義しておらず、**「論文通りに機能しているか」の意味的検証が欠落**していた。具体的には (a) subtask CE が実際に学習され decode が学習ラベルを**再現**するか (= 学習/推論の BOS レイアウト整合。ズレると openpi [#701](https://github.com/Physical-Intelligence/openpi/issues/701) の「先頭単語落ち」バグ)、(b) ベースチェックポイント `pi05_base` が素で持つ subtask 能力の把握、が未定義だった。

**この抜けを埋める検証階層 (Tier A–D)**:
- **Tier A (機構/単体)**: `tests/policies/pi0_pi05/test_pi05_subtask.py` — マスク形状・KI stop-gradient・形状・decode 往復・OFF後方互換
- **Tier B (意味的/過学習)**: `examples/pi05_subtask/verify_pi05_subtask.py overfit` — 固定バッチを既知 subtask ラベルで過学習 → CE が閾値以下に収束 **かつ** decode がラベルを再現。#701 相当の BOS ズレを検出
- **Tier C (ゼロショット探査)**: `examples/pi05_subtask/verify_pi05_subtask.py probe` — `pi05_base` を素でロードし HL プロンプトから subtask を decode → 素の重みが持つ能力を確認
- **Tier D**: 参照フォーク [LisavilaLee/openpi_with_subtask](https://github.com/LisavilaLee/openpi_with_subtask) とプロンプト/デコード整合を突き合わせ (手動)

**検証**:
- 単体: マスク形状 (双方向/causal 境界)、CE 損失スモーク (ダミー subtask 付きバッチ)、decode→detokenize 往復、**OFF 時に既存テスト (`tests/policies/pi0_pi05/`) が変化なしで通ること**
- 統合: `lerobot/pi05_base` をロードし、ダミー LeRobotDataset (subtask 付き) で `lerobot-train` を数十 step 実行 → ce_loss/mse_loss 両方が減少すること
- 推論: `hierarchical_inference=true` で `select_action` を呼び、生成 subtask テキストが可読でアクション形状が既存と同一であること
- LoRA: `--peft.method_type=LORA --peft.r=32` で trainable params に VLM LoRA 層が含まれ、学習が回ること

**注意**: 開発環境 (Windows) には Python 実行環境が無かったため、上記テスト・スクリプトは実装時に**未実行**。**GPU 学習マシンで実行して数値を確認すること**。実行前に `pip install -e ".[pi]"` と `huggingface-cli login` が必要。

```bash
# Tier A (機構) — pytest
pytest tests/policies/pi0_pi05/test_pi05_subtask.py -v
pytest tests/policies/pi0_pi05/test_pi05.py -v   # 既存: OFF時の後方互換

# Tier B (意味的: 過学習 + ラベル再現)
python examples/pi05_subtask/verify_pi05_subtask.py overfit \
    --pretrained lerobot/pi05_base --steps 300 --device cuda

# Tier C (ゼロショット探査)
python examples/pi05_subtask/verify_pi05_subtask.py probe \
    --pretrained lerobot/pi05_base --task "clean up the table" --device cuda
```
