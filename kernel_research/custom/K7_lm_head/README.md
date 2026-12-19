# K7 — LM head

Original two-seed result for **1 × 4096 × 248320**. See the [measurement method and environment](../README.md#measurement).

| Version | Implementation | Median µs | Stock µs | Speedup | FP32 check |
|---|---|---:|---:|---:|---|
| [v1](v1/kernel.py) | Triton | 1,213.42 | 1,282.03 | 1.057× | Pass |

## v1

[All measured shapes](../v1_results.md#k7)

`head-1x4096-w4`

Uses four warps per vocabulary row and accumulates the BF16 dot product in FP32.

Run from the repository root with the GPU environment active.

```bash
python kernel_research/compare.py --kernels K7
```
