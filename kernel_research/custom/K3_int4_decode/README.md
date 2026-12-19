# K3 — INT4 decode

Original two-seed result for **1 × 4096 × 24576**. See the [measurement method and environment](../README.md#measurement).

| Version | Implementation | Median µs | Stock µs | Speedup | FP32 check |
|---|---|---:|---:|---:|---|
| [v1](v1/kernel.py) | Marlin CUDA | 36.86 | 43.01 | 1.167× | Pass |

v2 changes only the 1 × 4096 × 4096 shape: 7.04 µs against 8.13 µs for v1 and 10.43 µs for stock, with the precise timer. [K3 v2 results](../results.md#k3-v2)

## v1

[All measured shapes](../results.md#k3)

`marlin-6-grid384`

Uses an 8 × 64 × 128 tile with 384 blocks and 25 KiB of shared memory per block for the MLP gate/up projection. Other projections use 128, 160 or 192 blocks according to their output width.

[Marlin configurations](v1/marlin.cu)

Run from the repository root with the GPU environment active.

```bash
python kernel_research/compare.py --kernels K3
```

## v2

`gemv-w16-g2` for 1 × 4096 × 4096, the v1 Marlin pick elsewhere.

[A dedicated INT4 GEMV](v2/gemv.cu) reads the stock Marlin layout. Each block reduces one 64-column strip over all of K with 16 warps, two 128-row groups per warp.

```bash
python kernel_research/kernel_times.py --kernels K3 --versions v1 v2
python kernel_research/compare.py --kernels K3 --version v2
```
