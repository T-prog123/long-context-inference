# AutoRound kernel results

All versions run on the same RTX 5090 with the same synthetic inputs.
Speedup is stock time divided by version time, so values above 1 are faster.
Kernels without a newer version keep their previous one.

## End to end in SGLang

`LCI_CUSTOM_KERNELS=1` enables K3 v2, K5 v1 and K7 v1 together in the
server. See [the hook module](../../sglang/python/sglang/srt/layers/lci_custom_kernels.py).
Unset, SGLang runs stock. Both rows below use the Intel AutoRound checkpoint,
`benchmarks/serve.sh intel-autoround`, the same VM and a 575 W limit. The older
[RESULTS.md](../../benchmarks/RESULTS.md) runs used 450 W and are not comparable.
Run on 2026-12-19 with `mcb.py run` and `perf.py` defaults: five runs per
length, 500 generated tokens, medians.

### Speed

| Metric | Stock | Custom kernels | Change |
|---|---:|---:|---:|
| Decode 4K (tok/s) | 215.8 | 230.2 | **+6.7%** |
| Decode 32K | 190.5 | 201.5 | +5.8% |
| Decode 64K | 168.9 | 177.7 | +5.2% |
| Decode 100K | 151.6 | 158.7 | **+4.7%** |
| ITL p50 4K (ms) | 4.63 | 4.33 | -6.5% |
| ITL p50 100K (ms) | 6.58 | 6.30 | -4.3% |
| TTFT cold 4K (s) | 0.288 | 0.288 | 0.0% |
| TTFT cold 32K | 2.620 | 2.625 | +0.2% |
| TTFT cold 64K | 6.022 | 5.946 | -1.3% |
| TTFT cold 100K | 10.477 | 10.206 | **-2.6%** |
| E2E 32K in + 300 out (s) | 4.186 | 4.098 | -2.1% |
| Peak GPU memory at 100K (GiB) | 15.281 | 15.283 | +0.002 |

### Quality

| Benchmark | Stock | Custom kernels |
|---|---:|---:|
| Single needle 4K / 32K / 64K / 100K | 20 / 20 / 20 / 20 | 20 / 20 / 20 / 20 |
| GSM8K | 144/150 (96.00%) | 145/150 (96.67%) |

One GSM8K question is 0.67 points, so the difference is within noise.

### Kernel time inside the server

Summed CUDA kernel time from profiler traces of the same two servers
(`runs/profile_model.sh` scenarios). Concurrent kernels count twice, so
these ratios exceed the wall-clock gains above.

| Phase | Stock | Custom | Speedup |
|---|---:|---:|---:|
| Decode 4K, per token | 4.98 ms | 4.30 ms | 1.157× |
| Decode 100K, per token | 6.97 ms | 6.28 ms | 1.109× |
| Prefill 4K | 271 ms | 271 ms | 1.000× |
| Prefill 100K | 10.05 s | 9.87 s | 1.019× |

The traces confirm each custom kernel ran: the K3 GEMV and v1 Marlin grids
in every decode step, the K7 Triton head, and split FlashInfer prefill with
merges above 24,576 KV tokens. Raw runs are under the Git-ignored
`benchmarks/results/` and `profiling/traces/`.

## Isolated kernel summary

| Kernel | Shapes | v1 vs stock | v2 vs stock | v2 vs v1 |
|---|---:|---:|---:|---:|
| K1 INT4 prefill | 10 | 1.008× | — | — |
| K2 INT4 B/A prefill | 2 | 1.272× | — | — |
| **K3 INT4 decode**, per token | 5 | **1.093×** | **1.108×** | **1.014×** |
| K4 INT4 B/A decode | 1 | 6.000× | — | — |
| K5 attention prefill | 25 | 1.055× | — | — |
| K5 shuffled | 25 | 1.055× | — | — |
| K6 attention decode | 50 | 1.014× | — | — |
| K6 shuffled | 50 | 1.017× | — | — |
| K7 LM head | 1 | 1.056× | — | — |

Rows other than K3 give the geometric mean of the per-shape speedups in the
[v1 run](#v1). K3 weights each shape by its calls per generated token (32,
8, 24, 32 and 32 for the shapes in the [v2 table](#k3-v2)) and uses the
precise timer described there. The K3 shape mean from the v1 run is 1.088×.

## v2

Only K3 has a v2. [The GEMV](K3_int4_decode/v2/gemv.cu) reads the stock
Marlin weight layout without repacking. It runs the 4,096 × 4,096 output
projections and keeps the v1 Marlin configuration for the other four shapes,
where the two tie within 1%. Its output is bit-identical across calls.
Worst row-relative L2 error against FP32 was 0.22%.

### K3 v2

Median **kernel microseconds** over 100 CUDA graph replays per cell, seed 123.

| M × K × N | Calls per token | Stock | v1 | v2 | v1 speedup | v2 speedup |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 12288 × 4096 | 32 | 20.77 | 18.37 | 18.35 | 1.131× | 1.132× |
| 1 × 4096 × 10240 | 8 | 15.97 | 14.91 | 14.91 | 1.071× | 1.071× |
| 1 × 4096 × 12288 | 24 | 18.43 | 17.79 | 17.76 | 1.036× | 1.038× |
| 1 × 4096 × 24576 | 32 | 34.67 | 33.02 | 33.06 | 1.050× | 1.049× |
| 1 × 4096 × 4096 | 32 | 10.43 | 8.13 | **7.04** | 1.283× | **1.482×** |
| **Per token** | 128 | 2,677.9 | 2,450.9 | **2,415.9** | 1.093× | **1.108×** |

These times come from `python kernel_research/kernel_times.py --kernels K3
--versions v1 v2`, which differs from the v1 run in two ways:

- **CUPTI kernel durations** instead of CUDA events. Events on this VM
  advance in 2.048 µs steps and include about 3 µs of graph launch. The
  CUPTI timer has 32 ns resolution and excludes launch gaps, like the
  original model traces.
- **A read-only 256 MiB cache sweep.** The `add_` sweep in compare.py leaves
  L2 full of dirty lines. Writing them back slows each memory-bound kernel by
  1–2 µs, more than the difference being measured.

The compare.py run passed launch identity and both FP32 checks for all five
shapes. It reported 1.000× against stock for 4,096 × 4,096, because both
times fell in the same 12.29 µs event step.

### Hardware limits

Nsight Compute (`python kernel_research/profile_ncu.py`) places all three
priority kernels at or near the limit of this GPU:

| Kernel | Bound by | Stock | Best version | Measured ceiling |
|---|---|---|---|---|
| K1 | Tensor cores | 47% hmma pipe | 47% | 46% for a cuBLAS BF16 GEMM |
| K5 at 98,304 KV | Tensor cores | 39% | 45% (v1) | 46% |
| K3 | DRAM | — | ≈1,720 GB/s incremental | 1,792 GB/s theoretical |
| K7 | DRAM | 91% of DRAM peak | 96.5% (v1) | 100% |

GeForce Blackwell runs BF16 MMA with FP32 accumulation at half the counter's
peak, so about 46% is the practical ceiling. K3 also pays about 2–3 µs per call
for latency, ramp-up and the final reduction. Hiding that requires
overlapping consecutive kernels in the model, which this isolated benchmark
does not measure.

### Why the versions are faster

- **K3.** Stock runs one 256-thread Marlin block per SM with a tile meant
  for at least 8 rows. v1 uses narrower 64-column tiles and sizes the grid
  to the output width, 128–384 blocks, which keeps more memory requests in
  flight. DRAM use rises from 44% to 54% on 4,096 × 4,096 and from 83% to
  87% on 4,096 × 24,576. The v2 GEMV skips the tensor-core path for the
  single row and issues all of its weight loads before any arithmetic.
- **K5.** Stock launches 1,024 blocks at two per SM, 3.01 waves on 170 SMs,
  and the last partial wave leaves most SMs idle. v1 splits each KV range
  into 24,576-page segments, giving 4,096 smaller blocks over 12.05 waves,
  then merges the partial results in 92 µs. The split only applies above
  24,576 KV tokens.
- **K7.** cuBLAS reaches 91% of DRAM peak on the 2 GB vocabulary weight. The
  Triton kernel gives each vocabulary row four warps with evict-first loads
  and reaches 96.5%.

## v1

This fixed-configuration run covered all 94 single-request shapes and both
KV page layouts for attention. All 169 comparisons passed the stock launch
check and both numerical checks against FP32. Across v1 outputs, the worst
row-relative L2 error was 0.370% and the maximum absolute error relative to
the reference peak was 0.589%. The thresholds are 2% and 3%, respectively.

The table gives median **microseconds per operation** over 60 cold-cache
CUDA graph replays per implementation on the same RTX 5090 at a 575 W limit.
Speedup is stock time divided by v1 time. Values below 1 mean stock was
faster. Differences close to 1 can reflect timing noise. These isolated
measurements cannot establish server throughput or model accuracy.

The biggest measured regression was shuffled K6 at 4,121 KV tokens,
from 22.53 µs to 23.38 µs. No other comparison regressed by more than
1% in this run. K3 improved on three projection shapes and tied on two.

Run `python kernel_research/compare.py --seed 123` to repeat the comparison.
See [method and hardware](README.md#measurement). The K6 rows expand the
25 decode steps for each prompt and measure stock at each exact length.

### K1

| M × K × N | v1 configuration | Stock | v1 | Speedup |
|---|---|---:|---:|---:|
| 1792 × 12288 × 4096 | `marlin-0-grid170` | 765.95 | 765.95 | 1.000× |
| 1792 × 4096 × 10240 | `marlin-0-grid170` | 657.41 | 647.15 | 1.016× |
| 1792 × 4096 × 12288 | `marlin-0-grid170` | 782.34 | 771.07 | 1.015× |
| 1792 × 4096 × 24576 | `marlin-0-grid170` | 1,541.12 | 1,528.83 | 1.008× |
| 1792 × 4096 × 4096 | `marlin-0-grid170` | 268.29 | 268.29 | 1.000× |
| 4096 × 12288 × 4096 | `marlin-0-grid170` | 1,729.54 | 1,730.56 | 0.999× |
| 4096 × 4096 × 10240 | `marlin-0-grid170` | 1,484.27 | 1,459.20 | 1.017× |
| 4096 × 4096 × 12288 | `marlin-0-grid170` | 1,774.58 | 1,755.98 | 1.011× |
| 4096 × 4096 × 24576 | `marlin-0-grid170` | 3,551.23 | 3,514.37 | 1.010× |
| 4096 × 4096 × 4096 | `marlin-0-grid170` | 592.86 | 592.88 | 1.000× |

### K2

| M × K × N | v1 configuration | Stock | v1 | Speedup |
|---|---|---:|---:|---:|
| 1792 × 4096 × 64 | `marlin-4-grid160` | 24.58 | 18.43 | 1.333× |
| 4096 × 4096 × 64 | `marlin-4-grid256` | 34.80 | 28.67 | 1.214× |

### K3

| M × K × N | v1 configuration | Stock | v1 | Speedup |
|---|---|---:|---:|---:|
| 1 × 12288 × 4096 | `marlin-6-grid128` | 24.58 | 22.53 | 1.091× |
| 1 × 4096 × 10240 | `marlin-6-grid160` | 18.43 | 18.43 | 1.000× |
| 1 × 4096 × 12288 | `marlin-6-grid192` | 24.58 | 20.48 | 1.200× |
| 1 × 4096 × 24576 | `marlin-6-grid384` | 43.01 | 36.86 | 1.167× |
| 1 × 4096 × 4096 | `marlin-6-grid128` | 12.29 | 12.29 | 1.000× |

### K4

| M × K × N | v1 configuration | Stock | v1 | Speedup |
|---|---|---:|---:|---:|
| 1 × 4096 × 64 | `narrow-gemv-w8` | 24.58 | 4.10 | 6.000× |

### K5

Each row compares the same logical tokens in both physical layouts.

| Q | KV | Non-shuffled stock | v1 | Speedup | Shuffled stock | v1 | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 4,096 | 887.33 | 888.83 | 0.998× | 886.78 | 889.33 | 0.997× |
| 4,096 | 8,192 | 2,178.05 | 2,178.06 | 1.000× | 2,182.14 | 2,182.14 | 1.000× |
| 4,096 | 12,288 | 3,616.16 | 3,615.66 | 1.000× | 3,623.94 | 3,618.82 | 1.001× |
| 4,096 | 16,384 | 5,121.54 | 5,092.38 | 1.006× | 5,119.50 | 5,126.64 | 0.999× |
| 4,096 | 20,480 | 6,592.51 | 6,591.44 | 1.000× | 6,634.50 | 6,583.30 | 1.008× |
| 4,096 | 24,576 | 8,091.65 | 8,122.37 | 0.996× | 8,126.48 | 8,120.32 | 1.001× |
| 4,096 | 28,672 | 9,547.31 | 9,553.41 | 0.999× | 9,595.36 | 9,591.33 | 1.000× |
| 4,096 | 32,768 | 11,124.22 | 10,951.02 | 1.016× | 11,139.58 | 10,960.42 | 1.016× |
| 4,096 | 36,864 | 12,660.72 | 12,233.79 | 1.035× | 12,681.20 | 12,264.48 | 1.034× |
| 4,096 | 40,960 | 14,184.80 | 13,461.02 | 1.054× | 14,169.09 | 13,504.03 | 1.049× |
| 4,096 | 45,056 | 15,699.46 | 14,719.01 | 1.067× | 15,714.16 | 14,795.07 | 1.062× |
| 4,096 | 49,152 | 17,205.15 | 15,921.98 | 1.081× | 17,202.70 | 15,975.97 | 1.077× |
| 4,096 | 53,248 | 18,755.07 | 17,649.70 | 1.063× | 18,731.01 | 17,653.57 | 1.061× |
| 4,096 | 57,344 | 20,271.10 | 18,972.70 | 1.068× | 20,262.91 | 19,034.08 | 1.065× |
| 4,096 | 61,440 | 21,874.69 | 20,405.28 | 1.072× | 21,844.29 | 20,382.24 | 1.072× |
| 4,096 | 65,536 | 23,371.78 | 21,649.95 | 1.080× | 23,422.98 | 21,589.02 | 1.085× |
| 4,096 | 69,632 | 24,896.51 | 22,881.31 | 1.088× | 24,929.28 | 22,941.22 | 1.087× |
| 4,096 | 73,728 | 26,484.74 | 24,304.16 | 1.090× | 26,528.05 | 24,192.54 | 1.097× |
| 4,096 | 77,824 | 27,992.58 | 25,867.20 | 1.082× | 28,066.30 | 25,866.27 | 1.085× |
| 4,096 | 81,920 | 29,578.24 | 27,371.54 | 1.081× | 29,646.37 | 27,334.18 | 1.085× |
| 4,096 | 86,016 | 31,138.82 | 28,750.88 | 1.083× | 31,215.10 | 28,882.98 | 1.081× |
| 4,096 | 90,112 | 32,656.38 | 30,055.46 | 1.087× | 32,744.45 | 30,120.48 | 1.087× |
| 4,096 | 94,208 | 34,280.96 | 31,590.43 | 1.085× | 34,315.26 | 31,605.73 | 1.086× |
| 4,096 | 98,304 | 35,863.55 | 32,717.34 | 1.096× | 35,879.94 | 32,701.42 | 1.097× |
| 1,696 | 100,000 | 16,358.70 | 13,943.30 | 1.173× | 16,346.03 | 13,954.05 | 1.171× |

### K6

Each row compares the same logical tokens in both physical layouts.

| Q | KV | Non-shuffled stock | v1 | Speedup | Shuffled stock | v1 | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,097 | 22.53 | 22.53 | 1.000× | 22.53 | 22.53 | 1.000× |
| 1 | 4,098 | 22.96 | 22.53 | 1.019× | 22.53 | 22.53 | 1.000× |
| 1 | 4,099 | 22.53 | 22.53 | 1.000× | 24.16 | 22.53 | 1.072× |
| 1 | 4,100 | 22.53 | 22.53 | 1.000× | 23.09 | 22.53 | 1.025× |
| 1 | 4,101 | 24.53 | 22.53 | 1.089× | 22.53 | 22.53 | 1.000× |
| 1 | 4,102 | 22.53 | 22.53 | 1.000× | 24.58 | 22.53 | 1.091× |
| 1 | 4,103 | 22.53 | 22.53 | 1.000× | 22.90 | 22.53 | 1.016× |
| 1 | 4,104 | 22.54 | 22.53 | 1.001× | 24.53 | 22.53 | 1.089× |
| 1 | 4,105 | 22.53 | 22.53 | 1.000× | 24.50 | 22.53 | 1.087× |
| 1 | 4,106 | 22.53 | 22.53 | 1.000× | 22.53 | 22.53 | 1.000× |
| 1 | 4,107 | 22.53 | 22.53 | 1.000× | 22.53 | 22.53 | 1.000× |
| 1 | 4,108 | 22.53 | 22.53 | 1.000× | 22.53 | 22.53 | 1.000× |
| 1 | 4,109 | 22.53 | 22.53 | 1.000× | 22.53 | 22.53 | 1.000× |
| 1 | 4,110 | 22.53 | 22.53 | 1.000× | 22.53 | 22.53 | 1.000× |
| 1 | 4,111 | 22.53 | 22.53 | 1.000× | 22.53 | 22.53 | 1.000× |
| 1 | 4,112 | 22.53 | 22.53 | 1.000× | 22.53 | 22.53 | 1.000× |
| 1 | 4,113 | 22.53 | 22.53 | 1.000× | 24.58 | 22.53 | 1.091× |
| 1 | 4,114 | 23.90 | 22.53 | 1.061× | 22.53 | 22.53 | 1.000× |
| 1 | 4,115 | 22.53 | 22.53 | 1.000× | 22.53 | 22.53 | 1.000× |
| 1 | 4,116 | 22.94 | 22.53 | 1.018× | 22.53 | 22.53 | 1.000× |
| 1 | 4,117 | 23.55 | 22.53 | 1.045× | 23.33 | 22.53 | 1.036× |
| 1 | 4,118 | 22.53 | 22.53 | 1.000× | 22.53 | 22.53 | 1.000× |
| 1 | 4,119 | 23.26 | 22.53 | 1.033× | 23.39 | 22.53 | 1.038× |
| 1 | 4,120 | 22.53 | 22.53 | 1.000× | 24.56 | 22.53 | 1.090× |
| 1 | 4,121 | 23.14 | 22.53 | 1.027× | 22.53 | 23.38 | 0.964× |
| 1 | 100,001 | 270.88 | 266.24 | 1.017× | 274.43 | 272.38 | 1.008× |
| 1 | 100,002 | 270.34 | 266.24 | 1.015× | 275.86 | 272.38 | 1.013× |
| 1 | 100,003 | 270.34 | 266.24 | 1.015× | 275.49 | 272.38 | 1.011× |
| 1 | 100,004 | 270.34 | 266.24 | 1.015× | 276.48 | 272.38 | 1.015× |
| 1 | 100,005 | 270.34 | 266.24 | 1.015× | 276.48 | 272.38 | 1.015× |
| 1 | 100,006 | 270.34 | 266.24 | 1.015× | 275.46 | 271.76 | 1.014× |
| 1 | 100,007 | 270.34 | 266.24 | 1.015× | 274.43 | 272.38 | 1.008× |
| 1 | 100,008 | 270.34 | 266.24 | 1.015× | 274.43 | 272.38 | 1.008× |
| 1 | 100,009 | 270.34 | 266.24 | 1.015× | 274.43 | 272.38 | 1.008× |
| 1 | 100,010 | 272.38 | 268.34 | 1.015× | 274.64 | 272.38 | 1.008× |
| 1 | 100,011 | 270.34 | 266.24 | 1.015× | 274.53 | 272.34 | 1.008× |
| 1 | 100,012 | 270.34 | 266.24 | 1.015× | 276.35 | 272.38 | 1.015× |
| 1 | 100,013 | 271.36 | 266.24 | 1.019× | 276.19 | 272.38 | 1.014× |
| 1 | 100,014 | 270.34 | 266.24 | 1.015× | 275.46 | 272.38 | 1.011× |
| 1 | 100,015 | 270.34 | 266.24 | 1.015× | 276.48 | 271.76 | 1.017× |
| 1 | 100,016 | 270.34 | 266.24 | 1.015× | 276.48 | 272.38 | 1.015× |
| 1 | 100,017 | 270.34 | 266.83 | 1.013× | 275.46 | 272.38 | 1.011× |
| 1 | 100,018 | 270.34 | 266.24 | 1.015× | 274.43 | 272.11 | 1.009× |
| 1 | 100,019 | 270.34 | 266.24 | 1.015× | 274.43 | 272.38 | 1.008× |
| 1 | 100,020 | 270.34 | 266.24 | 1.015× | 275.44 | 271.36 | 1.015× |
| 1 | 100,021 | 270.34 | 266.35 | 1.015× | 275.46 | 272.38 | 1.011× |
| 1 | 100,022 | 270.34 | 266.24 | 1.015× | 274.45 | 272.38 | 1.008× |
| 1 | 100,023 | 270.34 | 266.24 | 1.015× | 274.43 | 272.38 | 1.008× |
| 1 | 100,024 | 270.34 | 266.24 | 1.015× | 274.61 | 272.37 | 1.008× |
| 1 | 100,025 | 270.86 | 266.24 | 1.017× | 275.46 | 272.38 | 1.011× |

### K7

| M × K × N | v1 configuration | Stock | v1 | Speedup |
|---|---|---:|---:|---:|
| 1 × 4096 × 248320 | `head-1x4096-w4` | 1,282.05 | 1,214.21 | 1.056× |
