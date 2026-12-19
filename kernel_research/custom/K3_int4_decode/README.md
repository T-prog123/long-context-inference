# K3 — INT4 decode

Original two-seed result for **1 × 4096 × 24576**. See the [measurement method and environment](../README.md#measurement).

| Version | Implementation | Median µs | Stock µs | Speedup | FP32 check |
|---|---|---:|---:|---:|---|
| [v1](v1/kernel.py) | Marlin CUDA | 36.86 | 43.01 | 1.167× | Pass |

## v1

[All measured shapes](../v1_results.md#k3)

`marlin-6-grid384`

Uses an 8 × 64 × 128 tile with 384 blocks and 25 KiB of shared memory per block for the MLP gate/up projection. Other projections use 128, 160 or 192 blocks according to their output width.

[Marlin configurations](v1/marlin.cu)

Run from the repository root with the GPU environment active.

```bash
python kernel_research/compare.py --kernels K3
```
