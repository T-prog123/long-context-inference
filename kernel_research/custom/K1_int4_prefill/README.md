# K1 — INT4 prefill

Original two-seed result for **4096 × 4096 × 24576**. See the [measurement method and environment](../README.md#measurement).

| Version | Implementation | Median µs | Stock µs | Speedup | FP32 check |
|---|---|---:|---:|---:|---|
| [v1](v1/kernel.py) | Marlin CUDA | 3,478.02 | 3,524.59 | 1.013× | Pass |

## v1

[All measured shapes](../v1_results.md#k1)

`marlin-0-grid170`

Processes each of the five projections in one launch with 170 blocks, for both full and tail chunks.

[Marlin configurations](v1/marlin.cu)

Run from the repository root with the GPU environment active.

```bash
python kernel_research/compare.py --kernels K1
```
