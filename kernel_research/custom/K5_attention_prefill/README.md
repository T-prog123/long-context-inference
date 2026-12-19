# K5 — Attention prefill

Original two-seed result for **4,096 Q / 98,304 KV**. See the [measurement method and environment](../README.md#measurement).

| Version | Implementation | Median µs | Stock µs | Speedup | FP32 check |
|---|---|---:|---:|---:|---|
| [v1](v1/kernel.py) | FlashInfer FA2 | 31,829.02 | 34,817.02 | 1.094× | Pass |

## v1

[All measured shapes](../v1_results.md#k5)

`fa2-prefill-split-24576`

Requests a KV split every 24,576 pages and times any merge. Both full chunks and the partial last chunk are supported. The sweep also tries a Triton prefill kernel.

The table uses non-shuffled pages. See the [shuffled timings](../README.md#kv-page-layout-comparison).

Run from the repository root with the GPU environment active.

```bash
python kernel_research/compare.py --kernels K5
```
