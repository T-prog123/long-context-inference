# Seven isolated RTX 5090 comparisons

Run from the repository root with an idle 5090, the editable SGLang
environment and CUDA 13.4 nvcc on PATH. The compiler builds the Marlin
variants in a temporary directory. The first run may take a few minutes.

```bash
source .venv-sglang/bin/activate
python kernel_research/compare.py --seed 123
python kernel_research/compare.py --list
python kernel_research/compare.py --case K3-1x4096x12288 K5-100000
python kernel_research/compare.py --kernels K5 K6
python kernel_research/compare.py --kernels K3 K4 --sweep
```

[compare.py](../compare.py) defaults to fixed configurations. With
`--sweep` it benchmarks alternatives on ten samples each, selects the
fastest passing median and remeasures it against stock. Each run saves
`summary.json` and separate Chrome traces for stock and the selected
candidate under the Git-ignored `kernel_research/results/compare-*/`.

K5 and K6 report **non-shuffled** and **shuffled** timings. The latter
use a seeded permutation of the active slots. Both K and V move with
their page IDs before timing, preserving the logical sequence. Slot zero
remains reserved.

## Coverage

The default comparison covers every shape from the two single-request
AutoRound traces per phase. It runs **94 shapes** and **169 comparisons**
after adding the shuffled layouts. [Full timing table](results.md).

| Kernel | Shapes | Inputs |
|---|---:|---|
| K1 | 10 | Five K × N projection shapes at M = 1,792 and 4,096 |
| K2 | 2 | B/A projection with K = 4,096 and N = 64 at both prefill sizes |
| K3 | 5 | Same five projection shapes as K1 at M = 1 |
| K4 | 1 | B/A projection at M = 1 |
| K5 | 25 | 24 full prefill chunks and 1,696 queries at 100,000 KV |
| K6 | 50 | One query at each KV length from 4,097–4,121 and 100,001–100,025 |
| K7 | 1 | One hidden state projected to 248,320 logits |

[Case enumeration](../comparison_cases.py) starts with the 43 manifest
cases, adds the three B/A shapes and expands both K6 cases. Each pooled
K6 reference has 200 observations across eight full-attention layers.
The 48 additional lengths use the recorded launch signatures and a fresh
stock measurement. The manifest stays unchanged.

Each JSON result uses the complete case ID, suffixed with `-shuffled`
for the second attention layout. The output also records the version,
configuration, raw samples, traces and numerical errors. Use the fixed
run for comparisons across versions. A sweep selects its winner separately
for each shape and layout.

For additional checks, run `python kernel_research/check_v1_edges.py`.
This exercises unpadded and partial projection tiles, uneven attention
lengths and the end of the KV pool. The script compares outputs against
FP32 without claiming a stock trace match for unrecorded shapes.

## Kernel directories

Each kernel keeps its selected configuration in `v1/kernel.py` as `PICK`
or a shape-dependent `pick()` function.
The sweep alternatives for that version live alongside it. The shared
[Marlin launcher](shared/v1/marlin.cuh), [build helper](shared/v1/build.py),
[Python bindings](shared/v1/marlin.py) and [INT4 decoding helper](shared/v1/packing.py)
are versioned together. The stock implementations stay in [baselines](../baselines/).

| Kernel | Operation | Selected implementation |
|---|---|---|
| [K1](K1_int4_prefill/README.md) | INT4 prefill | [Marlin CUDA](K1_int4_prefill/v1/kernel.py) |
| [K2](K2_int4_prefill_ba/README.md) | INT4 B/A prefill | [Marlin CUDA](K2_int4_prefill_ba/v1/kernel.py) |
| [K3](K3_int4_decode/README.md) | INT4 decode | [Marlin CUDA](K3_int4_decode/v1/kernel.py) |
| [K4](K4_int4_decode_ba/README.md) | INT4 B/A decode | [Triton](K4_int4_decode_ba/v1/kernel.py) |
| [K5](K5_attention_prefill/README.md) | Attention prefill | [FlashInfer FA2](K5_attention_prefill/v1/kernel.py) |
| [K6](K6_attention_decode/README.md) | Attention decode | [FlashInfer FA2](K6_attention_decode/v1/kernel.py) |
| [K7](K7_lm_head/README.md) | LM head | [Triton](K7_lm_head/v1/kernel.py) |

## What changed

- K1–K3 use the existing SGLang [Marlin template](../../sglang/python/sglang/kernels/jit/csrc/gemm/marlin/marlin_template.h)
  with the same symmetric group-128 INT4 packing and BF16 scales.
  K1 handles 4,096 rows in one launch instead of four. K2 uses
  32 × 64 × 128 tiles with 160 blocks for the tail and 256 for full chunks.
  K3 uses 8 × 64 × 128 tiles, with two blocks per 64 columns for N = 4,096
  and one for the wider projections. Tile dimensions are M × N × K.
  Prefill inputs with partial 64-row tiles are padded inside the timed
  operation, then cropped to the logical row count.
- [K4](K4_int4_decode_ba/v1/kernel.py) uses a Triton program per output column. Each reads
  Marlin-packed weights directly and accumulates the dot product in FP32.
  The sweep also tries unpacking the narrow K2 weight to BF16 and calling
  PyTorch matmul, including unpack time.
- [K5](K5_attention_prefill/v1/kernel.py) and [K6](K6_attention_decode/v1/kernel.py) tune FlashInfer FA2 on page-size-one BF16 KV.
  K5 requests 24,576-page segments. K6 sizes each segment to target 40
  partitions, with at least 64 pages per segment. Timing includes any merge.
  K5 uses more of the existing 384 MiB workspace for partial results.
  A split of 16,384 exceeded that workspace. The experimental Triton prefill
  kernels were slower than stock and remain available in the sweep.
- [K7](K7_lm_head/v1/kernel.py) uses four warps per vocabulary row, accumulating the
  4,096-element dot product in FP32 and writing one BF16 logit.

## Measurement

All operations run on the same synthetic inputs as their respective stock
calls. The runner checks the stock trace against the committed manifest and
checks both outputs against the same FP32 reference. Plans, JIT compilation,
the reference and profiling stay outside timing. Each implementation gets
six rounds of ten CUDA graph replays timed individually with CUDA events.
The order alternates each round. The existing 256 MiB cache sweep precedes
every sample. Mean and median times are retained because short intervals
often cluster in roughly 2 µs steps on this machine.

## Original single-shape results on 2026-12-19

Pooled medians in µs over 120 samples per implementation per row, from
fixed configurations with seeds 123 and 456. Linear shapes use M × K × N.
Speedup is stock time divided by candidate time.

| ID | Shape | Stock µs | Candidate µs | Speedup |
|---|---|---:|---:|---:|
| K1 | 4096 × 4096 × 24576 | 3,524.59 | 3,478.02 | 1.013× |
| K2 | 4096 × 4096 × 64 | 34.78 | 28.67 | 1.213× |
| K3 | 1 × 4096 × 24576 | 43.01 | 36.86 | 1.167× |
| K4 | 1 × 4096 × 64 | 24.58 | 4.10 | 6.000× |
| K5 | 4,096 Q / 98,304 KV | 34,817.02 | 31,829.02 | 1.094× |
| K6 | 1 Q / 100,001 KV | 270.34 | 264.19 | 1.023× |
| K7 | 1 × 4096 × 248320 | 1,282.03 | 1,213.42 | 1.057× |

Both seeds passed every launch and output check. Across the 14 candidate
outputs the worst row-relative L2 error was 0.364% and the largest
peak-relative error was 0.399%. The candidate had a lower median in 12 of
12 paired rounds for each ID except K6, which won 11 of 12. Treat the
small K1 and K6 differences as machine-specific.

These measurements used one RTX 5090 at its 575 W limit, driver 580.95.05,
Python 3.12.16, PyTorch 2.15.0+cu134, Triton 3.9.0, FlashInfer 0.7.7 and the
repository SGLang checkout. The original model traces used a 450 W limit.
The table compares both sides on this VM.

This historical table shows one shape per ID. The attention
rows in this table use sequential pages. K4 overlaps K3 in the original model, so
its 6× median speedup may save little on the critical path. K5 saves about
3 ms per full-attention layer at this particular late chunk, and K3 saves
about 6 µs per MLP gate/up projection. Model quality and end-to-end effects still need separate evaluation.

## KV page layout comparison

One paired run with seed 123, 60 samples per cell, on the same RTX 5090.
The fixed configurations and stock kernels passed both layouts.

| Operation | Non-shuffled median | Shuffled median |
|---|---:|---:|
| K5 stock | 34.617 ms | 34.765 ms |
| K5 tuned | 31.669 ms | 31.696 ms |
| K6 stock | 270.34 µs | 274.43 µs |
| K6 tuned | 264.19 µs | 272.38 µs |

## SGLang integration

K3 v2, K5 v1 and K7 v1 run inside the repository's SGLang checkout behind one
environment variable, all or nothing. Unset or `0`, SGLang runs stock.

```bash
export HF_HOME=/path/to/hf_cache   # serve.sh defaults to /workspace/.hf_home
LCI_CUSTOM_KERNELS=1 benchmarks/serve.sh intel-autoround   # custom kernels
benchmarks/serve.sh intel-autoround                        # stock
```

The startup log prints `LCI custom kernels enabled` when the flag is on. The
first start compiles the K3 CUDA sources with the venv's `nvcc`, so the GPU
environment must be active. Only the AutoRound checkpoint was tested. With
BF16 weights, K5 and K7 would apply and K3 would never match.

### What changed

| File | Change |
|---|---|
| [lci_custom_kernels.py](../../sglang/python/sglang/srt/layers/lci_custom_kernels.py) | New. Reads the flag, imports the kernels from `kernel_research/custom/`, and returns `None` for any input outside the measured shapes |
| [marlin_utils.py](../../sglang/python/sglang/srt/layers/quantization/marlin_utils.py) | `apply_gptq_marlin_linear` tries K3 first for one-row, symmetric group-128 INT4 products of the five Qwen3.5-9B shapes |
| [logits_processor.py](../../sglang/python/sglang/srt/layers/logits_processor.py) | The BF16 LM head tries K7 for a single 4,096-wide hidden state |
| [flashinfer_backend.py](../../sglang/python/sglang/srt/layers/attention/flashinfer_backend.py) | Sets the existing `prefill_split_tile_size` to 24,576 pages, which FlashInfer's paged prefill plan already accepts |
| [K3 v2 kernel.py](K3_int4_decode/v2/kernel.py), [K7 v1 kernel.py](K7_lm_head/v1/kernel.py) | New `forward()` functions that SGLang calls per layer. K3 caches one workspace per shape |

Everything else falls back to stock, including prefill projections, K4 B/A
decode, decode attention, multi-row inputs and the piecewise-graph Marlin path.
Deterministic mode keeps its own split sizes. [End-to-end results](results.md#end-to-end-in-sglang).
