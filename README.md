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
以及基于 RankMixer 的非序列特征 Token 化。训练采用 Focal Loss 和 dense 参数 EMA。
Sparse MoE 在线上对比中不如稠密 FFN，因此没有用于最终提交。完整指标见下表及
`TAAC_experiments.csv`。

</details>

## Final Model

The final model uses three queries for each behavior domain to capture short-,
medium-, and long-term history. Behavior tokens include bucketed time gaps. A
separate KV token for each domain encodes the current hour, weekday, and day of
month.

User dense fields are handled by type. Fields `61` and `87` each use a normalized
projection, fields `62–66` use `clamp` and `log1p` before projection, and
quantile tracks `89–91` pass through a 1D convolution. The four representations
are merged into one token. RankMixer maps the remaining non-sequential fields
to five user tokens and two item tokens.

Training used BF16, Focal Loss, EMA for dense parameters, `torch.compile`, and a
query-dropout multiplier of 3. We also tested a token-level sparse MoE with
top-2 routing over eight experts, but the dense FFN scored higher online:
`0.830774` versus `0.829901`.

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

The loss changed from BCE to Focal Loss at Step 8, so local loss values before
and after that step are not directly comparable. Step 10 had the best
local AUC, but Step 11 was used for the final submission because it scored
higher online. BF16 cut epoch time from about 67 to 42 minutes.

The competition dataset is not public, so it is not included in this repository.
