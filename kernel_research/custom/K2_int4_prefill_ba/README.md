# K2 — INT4 B/A prefill

Original two-seed result for **4096 × 4096 × 64**. See the [measurement method and environment](../README.md#measurement).

| Version | Implementation | Median µs | Stock µs | Speedup | FP32 check |
|---|---|---:|---:|---:|---|
| [v1](v1/kernel.py) | Marlin CUDA | 28.67 | 34.78 | 1.213× | Pass |

## v1

[All measured shapes](../v1_results.md#k2)

`marlin-4-grid256`

Uses a 32 × 64 × 128 tile with 160 blocks through 1,792 rows and 256 above that, using 49 KiB of shared memory per block. The sweep also tries Triton unpacking followed by PyTorch matmul.

[Marlin configurations](v1/marlin.cu)

Run from the repository root with the GPU environment active.

```bash
python kernel_research/compare.py --kernels K2
```
