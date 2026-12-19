# K4 — INT4 B/A decode

Original two-seed result for **1 × 4096 × 64**. See the [measurement method and environment](../README.md#measurement).

| Version | Implementation | Median µs | Stock µs | Speedup | FP32 check |
|---|---|---:|---:|---:|---|
| [v1](v1/kernel.py) | Triton | 4.10 | 24.58 | 6.000× | Pass |

## v1

[All measured shapes](../v1_results.md#k4)

`narrow-gemv-w8`

Uses eight warps per output column and reads the Marlin-packed weights directly. The Marlin configurations are sweep alternatives.

[Marlin configurations](v1/marlin.cu)

Run from the repository root with the GPU environment active.

```bash
python kernel_research/compare.py --kernels K4
```
