# TAAC 2026: pCVR Prediction

Solution for the pCVR task in the Tencent Advertising Algorithm Competition
(TAAC) 2026 Academic Track, based on the official PyTorch PCVRHyFormer baseline.
The final single model scored `0.830774` online AUC, compared with `0.812646` for
the baseline (`+0.018128`).

<details>
<summary>中文简介</summary>

这是腾讯广告算法大赛（TAAC）2026 学术赛道的 pCVR 参赛方案，基于官方
PCVRHyFormer 基线，线上 AUC 从 `0.812646` 提升至 `0.830774`。

主要改动包括多尺度兴趣查询、行为时间差和当前时间建模、用户 dense 特征分路编码，
以及基于 RankMixer 的非序列特征 Token 化。针对离线验证与线上测试间约 `0.038` AUC 的时间分布漂移，
训练中引入了 Focal Loss、dense 参数 EMA、更高的 query dropout（`q_dropout_mult=3.0`）以及
`eval_monitor` / `ShiftWatch` 漂移监控；缺少负载均衡约束的 Sparse MoE 更容易过拟合本地分布，
移除后线上 AUC 进一步提升。完整指标见下表及 `TAAC_experiments.csv`。

</details>

## Final Model

```mermaid
flowchart LR
  U["User & Item Non-Seq Feats"] --> RM["RankMixer NS Tokenizer (5 User + 2 Item) + Typed UserDenseFusion (1)"]
  S["4 Behavior Domains (seq_a..d) + Bucketed Time Gaps"] --> Q["Multi-Scale Queries (3 Horizons x 4 Domains)"]
  T["Current Calendar (Hour / DoW / DoM)"] --> KV["Per-Domain Time KV Token"]
  RM --> H["Stacked MultiSeqHyFormer Blocks (Per-Token FFN, Dense EMA, q_dropout x3)"]
  Q --> H
  S --> H
  KV --> H
  H --> O["Concat Q Tokens -> Output MLP -> pCVR Logit (Focal Loss)"]
```

The final model uses three queries for each behavior domain (`num_queries=3`) to capture short-,
medium-, and long-term history. Behavior tokens include bucketed time gaps. A
separate KV token for each domain encodes the current hour, weekday, and day of
month, injecting current-time context into cross-attention without polluting
sequence self-attention.

User dense fields are handled by type. Fields `61` and `87` each use a normalized
projection, fields `62–66` use `clamp` and `log1p` before projection, and
quantile tracks `89–91` pass through a 1D convolution. The four representations
are merged into one token. RankMixer maps the remaining non-sequential fields
to five user tokens and two item tokens (`num_ns=8`, total tokens `T=3*4+8=20`).
Because `d_model=64` is not divisible by `T=20`, `--multi_scale_queries`
automatically switches the internal RankMixer block from `full` token mixing to
`ffn_only` (per-token FFN without cross-token mixing).

### Temporal Shift & Generalization

A central challenge of the competition was the ~`0.038` gap between tail-split
local validation AUC (`0.8684`) and online test AUC (`0.8308`). To diagnose and
mitigate temporal drift, the pipeline adds:

- **Distribution monitoring (`eval_monitor` & `ShiftWatch`)**: logs prediction
  quantiles, calendar distributions, and per-domain sequence lengths on
  validation (`eval_monitor.json`) and compares them against test batches during
  inference.
- **Regularization for temporal robustness**: dense-only EMA (`ema_decay=0.999`,
  excluding sparse embedding tables), `q_dropout_mult=3.0` on query tokens to
  curb overfitting to recent time-sensitive signals, and per-epoch sparse
  embedding cold-restart (MultiEpoch).
- **Dense FFN over unregularized Sparse MoE**: a token-level sparse MoE
  (top-2 over 8 experts, without load-balancing auxiliary loss) improved local
  AUC (`0.869321` vs `0.868445`) but underperformed online (`0.829901` vs
  `0.830774`), so the final submission uses the dense FFN.

Training used BF16 AMP, Focal Loss (`alpha=0.1, gamma=2.0`), dense EMA, and
`torch.compile`.

## Experiment History

The table follows the commit history. The same results are recorded in
[`TAAC_experiments.csv`](TAAC_experiments.csv).

| Step | Experiment | Main change | Local AUC | Local loss | Online AUC |
| ---: | --- | --- | ---: | ---: | ---: |
| 0 | `baseline` | Official PyTorch baseline | 0.86219 | 0.22466 | 0.812646 |
| 1 | `bf16_amp` | BF16 mixed-precision training | 0.86247 | 0.22444 | 0.812230 |
| 2 | `recency_dense` | Per-domain recency and sequence-length features | 0.8619777 | 0.224132 | 0.814566 |
| 3 | `tuple_tokens` | Shared tuple tokens for fields 62–66 | 0.864002 | 0.222740 | 0.816017 |
| 4 | `calendar_tokens` | Sequence-side calendar tokens | 0.8655957 | 0.221923 | 0.821676 |
| 5 | `time_din` | Current-time-conditioned DIN pooling | 0.8666739 | 0.2227302 | 0.825175 |
| 6 | `multi_scale_queries` | Short-, medium-, and long-term query views | 0.867078 | 0.221575 | 0.827658 |
| 7 | `time_tokens` | Explicit current-time context | 0.8671137 | 0.220959 | 0.828348 |
| 8 | `core_refactor` | Consolidated temporal and training changes | 0.8675917 | 0.253418 | 0.829255 |
| 9 | `sparse_moe` | Token-level sparse MoE | 0.868110 | 0.254258 | 0.829527 |
| 10 | `feature_tokens` | Typed user-dense tokenization | **0.869321** | 0.253492 | 0.829901 |
| 11 | `final_no_moe` | Removed sparse MoE | 0.868445 | 0.255211 | **0.830774** |

Validation always computes standard BCE LogLoss (`F.binary_cross_entropy_with_logits`).
At Step 8, switching the *training* loss from BCE to Focal Loss (`alpha=0.1, gamma=2.0`)
shifted predicted probability calibration, causing validation BCE LogLoss to rise
from ~`0.221` to ~`0.253` while ranking AUC continued to improve (in production
bidding systems, post-hoc calibration would be applied on top of Focal-trained
logits). Step 10 achieved the best local AUC, while Step 11 was selected for the
final submission because it generalized better online. BF16 cut epoch time from
about 67 to 42 minutes.

## Repository Layout & Usage

- `Train/`: training pipeline (`run.sh`, `train.py`, `trainer.py`, `model.py`, `dataset.py`, `utils.py`).
- `Infer/`: standalone inference package (`infer.py`, `model.py`, `dataset.py`). `model.py` and `dataset.py` are kept byte-identical to `Train/` so `Infer/` can be packaged independently for the competition evaluation container.
- `official_baseline/`: unmodified official PyTorch baseline for reference.

```bash
pip install -r requirements.txt

# Train (expects TRAIN_DATA_PATH, TRAIN_CKPT_PATH, TRAIN_LOG_PATH, TRAIN_TF_EVENTS_PATH)
bash Train/run.sh

# Inference (expects EVAL_DATA_PATH, MODEL_OUTPUT_PATH, EVAL_RESULT_PATH)
python3 Infer/infer.py
```

The competition dataset is not public, so it is not included in this repository.
