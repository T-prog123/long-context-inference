# K6 — Attention decode

Original two-seed result for **1 Q / 100,001 KV**. See the [measurement method and environment](../README.md#measurement).

| Version | Implementation | Median µs | Stock µs | Speedup | FP32 check |
|---|---|---:|---:|---:|---|
| [v1](v1/kernel.py) | FlashInfer FA2 | 264.19 | 270.34 | 1.023× | Pass |

## v1

[All measured shapes](../v1_results.md#k6)

`fa2-split-2501`

Targets 40 partitions of the BF16 KV cache (103–104 pages per segment near 4K and 2,501 near 100K) and includes the merge with persistent graph metadata.

The table uses non-shuffled pages. See the [shuffled timings](../README.md#kv-page-layout-comparison).

Run from the repository root with the GPU environment active.

```bash
python kernel_research/compare.py --kernels K6
```
