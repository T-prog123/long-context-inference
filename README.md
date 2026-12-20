# Fast long-context inference on a laptop memory budget

[Main results](#3-main-results) · [Optimization experiments](#4-optimization-experiments) · [Reproduction](#5-reproducing-the-results) · [Licenses](#8-dependencies-and-licenses)

## 1. Overview

At 100,000 input tokens, the optimized **Qwen3.5-9B** stack in SGLang used **12.65 GiB** of GPU memory on an RTX 5090, 49% less than BF16, and fit up to 261,000 input tokens plus 500 outputs in 15.14 GiB.

Requests finished **1.2–2.3× faster end-to-end** than BF16: 2.3× at 4K, 1.4× at 32K (measured) and 1.2× at 100K, for a 500-token answer (300 at 32K). The gain comes from decode, which rose from 81.4 to 191.1 tokens/s at 100K. Prefill did not speed up: cold time to first token (TTFT) at 100K was 10.31 s for BF16 and 11.07 s for the final stack, so the speedup shrinks as the prompt grows.

BF16 and the final stack both retrieved 20/20 needles at each of 32K and 100K. They answered 89 and 91 of the same 100 tool-calling items correctly, respectively.

**Findings.**

1. Choosing an existing INT4 checkpoint solved most of the memory problem: weights fell from 17.62 to 8.11 GiB with quality intact.
2. Configuration recovered the rest and sped up decode: FP8 KV, five recurrent slots and smaller prefill allocations took stock INT4 from 15.32 to 12.65 GiB at 100K.
3. Custom kernels gained only a few percent. On CUDA, SGLang's Marlin and FlashInfer paths are already well optimized, and three of seven candidates were worth enabling.

## 2. Experimental setup

### Hardware

All experiments used one NVIDIA GeForce RTX 5090 (SM120, 32 GiB, 1,792 GB/s theoretical bandwidth), batch size one and one active request. The main comparison, the checkpoint survey and profiling, and the kernel and memory experiments were separate campaigns, so compare timings only within one campaign.

### Runtime versions

Versions for the main comparison in section 3. The earlier campaigns used other driver and CUDA releases of the same stack.

| Component | Version |
|---|---|
| SGLang | Vendored source tree `b754633af41d`, with [opt-in kernel hooks](sglang/python/sglang/srt/layers/lci_custom_kernels.py) |
| PyTorch | 2.15.0+cu134 |
| CUDA toolkit | 13.2 |
| FlashInfer · Triton | 0.7.7 · 3.9.0 |
| Python | 3.12.3 |
| NVIDIA driver | 595.112.07 |
| Evaluation | `sgl-eval` 0.1.3 |

### Serving configuration

The [server launcher](benchmarks/serve.sh) pins each checkpoint revision. The reference launch sets a 102,400-token window and KV pool, eight recurrent-state slots and a static memory fraction of 0.80. “Stock” means the standard SGLang kernel paths with these explicit serving limits. The limits keep the allocation comparable across checkpoints.

### Measurement protocol

- [Performance](benchmarks/perf.py) uses the same seeded token IDs for each configuration. The last 32 IDs represent a short question. Input lengths are 4,096, 32,768, 65,536 and 100,000 tokens. The server is warm throughout.
- **Decode** uses greedy generation with EOS ignored. The reported rate is 499 intervals divided by elapsed time from the first to the 500th token, then the median over five requests. Inter-token latency (ITL) percentiles pool the intervals across those requests.
- **Cold TTFT** starts after clearing the prefix cache. **Cached TTFT** uses a separately primed document and a new question. End-to-end latency times a fresh 32,768-token prompt through the 300th output token.
- **Memory** is the highest device-wide NVML sample during inference, polled every 20 ms. **Energy** uses the change in the NVML energy counter during decode. GiB means 2³⁰ bytes, GB means 10⁹ bytes.
- [Quality](benchmarks/mcb.py) uses `sgl-eval` 0.1.3, a pinned tokenizer, [frozen inputs](benchmarks/checksums.json), greedy decoding, thinking disabled and natural stopping. Each length has 20 RULER2 `mk_niah_basic` examples. GSM8K uses the first 150 test items. Generation limits are 128 and 2,048 tokens respectively.

## 3. Main results

**BF16** is the original model and accuracy reference. **Stock INT4** is Intel AutoRound with BF16 KV. The **final stack** combines AutoRound with the K3, K5 and K7 changes, five recurrent slots, 2,048-token prefill chunks, prefill graphs disabled and FP8 E4M3 KV.

All three configurations ran on the same host on 20 December 2026. Compared with stock INT4 at 100K, the final stack decoded **24% faster** and saved **2.67 GiB**, but cold TTFT increased by 0.83 s. Both completed the 32K + 300 request in 4.12 s.

| Metric | Measurement order or units | BF16 | Stock INT4 | Final stack |
|---|---|---:|---:|---:|
| Decode | 4K / 32K / 64K / 100K, tokens/s | 96.8 / 91.4 / 86.2 / 81.4 | 221.1 / 194.4 / 172.1 / 154.2 | 239.2 / 220.6 / 205.2 / 191.1 |
| Cold TTFT | 4K / 32K / 100K, s | 0.29 / 2.61 / 10.31 | 0.29 / 2.58 / 10.24 | 0.29 / 2.75 / 11.07 |
| Cached TTFT | 4K / 32K / 100K, ms | 41.5 / 59.7 / 98.1 | 40.5 / 61.7 / 99.8 | 72.1 / 79.2 / 124.2 |
| ITL at 4K | p50 / p95, ms | 10.33 / 13.06 | 4.52 / 4.64 | 4.18 / 6.57 |
| ITL at 100K | p50 / p95, ms | 12.28 / 12.66 | 6.48 / 6.74 | 5.23 / 5.42 |
| End-to-end | 32K in + 300 out, s | 5.89 | 4.12 | 4.12 |
| Share of modeled decode ceiling | 4K / 32K / 64K / 100K | 86.5% / 86.4% / 86.6% / 87.0% | 70.8% / 72.4% / 74.4% / 76.4% | 75.7% / 75.6% / 76.4% / 77.2% |
| Peak memory at 100K | Total GiB (weights + KV + recurrent + other runtime) | 24.70 (17.62 + 3.12 + 0.43 + 3.53) | 15.32 (8.11 + 3.12 + 0.43 + 3.66) | 12.65 (8.11 + 1.56 + 0.29 + 2.69) |
| Longest input demonstrated within 16 GiB | Input tokens, plus 500 outputs | Weights alone exceed budget | 120,000 | 261,000 |
| Decode efficiency | 4K / 100K, tokens/J | 0.248 / 0.208 | 0.545 / 0.368 | 0.582 / 0.452 |
| Retrieval | 32K / 100K, correct | 20/20 at both | 20/20 at both | 20/20 at both |
| Tool-call accuracy | 100 matched items | 89% | 91% | 91% |
| Tool-call accuracy change | Percentage points vs BF16 | Reference | +2 | +2 |
| Invalid tool names | % of items | 0% | 0% | 0% |
| Malformed arguments | % of items | 1% | 0% | 0% |

One retrieval miss changes a score by five percentage points. The [capacity probes](#45-extended-context) establish lower bounds on usable input length. Retrieval testing stopped at 100K.

### End-to-end speed

Only the 32K + 300 request was timed end-to-end. The other rows estimate total time as cold TTFT + 499 / decode rate for a 500-token answer.

| Request | BF16 | Stock INT4 | Final stack | Final vs BF16 |
|---|---:|---:|---:|---:|
| 4K + 500 out (estimate) | 5.45 s | 2.55 s | 2.38 s | 2.3× |
| 32K + 300 out (measured) | 5.89 s | 4.12 s | 4.12 s | 1.4× |
| 100K + 500 out (estimate) | 16.44 s | 13.48 s | 13.68 s | 1.2× |

At 100K the final stack adds 0.83 s of cold prefill over stock INT4 and saves 1.25 ms per generated token, so it finishes first beyond about 660 output tokens. With the document already cached, the TTFT gap is 24 ms and the break-even falls to about 20 tokens. Against BF16, the final stack finishes first beyond about 110 tokens.

### Tool-call scoring

[The evaluator](benchmarks/tool_calling.py) uses the pinned [BFCL v3 multiple split](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/tree/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda), IDs `multiple_0` through `multiple_99`. Each prompt offers several tools and expects one call. It replaces dots in names with underscores, converts Python types to JSON Schema and sends one greedy request with automatic tool choice, thinking disabled and a 512-token limit. No tool is executed.

This is a local strict score on BFCL inputs. A correct answer requires exactly one complete call, the expected tool, schema-valid arguments and a listed value for every required answer field. The empty-string alternative permits omission. Strings and array order must match a supplied alternative. All rates use the same 100 items.

- An invalid name is absent from the offered tools. Choosing an offered distractor is incorrect but has a valid name.
- Malformed arguments include invalid JSON, a non-object or a violation of the selected tool's schema. A schema-valid wrong value only affects accuracy.
- Missing, multiple and truncated calls fail accuracy and have separate counters. Error flags can overlap. Scoring uses the API's parsed calls. A failed HTTP request interrupts the run.

### Computing the ceiling

Decode is bandwidth-bound: each new token re-reads every active weight and the KV cache. Prefill is compute-bound: the whole prompt runs at once and reuses each weight across many tokens.

Only eight of the 32 blocks store full attention history. The other 24 maintain recurrent state per slot. Each retained token needs `2 × 8 × 4 × 256` elements for keys and values across the full-attention layers. That is 32 KiB in BF16 or 16 KiB in FP8.

For text decode, the [projection shapes and call counts](kernel_research/reference/kernel_identification.md) give 6,918,504,448 block weights and a BF16 vocabulary head with 248,320 × 4,096 weights. With one read per weight and active KV element, the estimate is

```text
weight bytes = 6,918,504,448 × w + 2 × 248,320 × 4,096
w            = 2 for BF16, or 0.5 + 2/128 for INT4 with BF16 group scales
ceiling      = 1,792,000,000,000 / (weight bytes + input tokens × KV bytes per token)
share (%)    = 100 × measured tokens/s / ceiling
```

At 100K, stock INT4 reads an estimated 8.88 GB per token, giving 201.8 tokens/s at peak bandwidth. This model excludes the vision encoder, full embedding-table reads, recurrent updates and intermediate traffic. The older `bandwidth_util_pct` field in `perf.py` counts all resident weights and can exceed 100%. The table above uses the active-weight calculation.

For prefill, counting two FLOPs per multiply-add over the same weights `P` and an `N`-token prompt:

```text
FLOPs      = 2 × P × N + 2 × 8 × 4,096 × N × (N + 1)    (projections + causal attention)
ideal time = FLOPs / 209.5 TFLOP/s                       (dense BF16)
```

The attention term is 32% of the work at 100K, and the ideal 100K prefill is 9.73 s. All three configurations measured 10.24–11.07 s. The INT4 checkpoints are W4A16: weights are stored in 4 bits but multiplied in BF16, so quantization leaves prefill compute unchanged. Only FP4 arithmetic changes it, which is why the NVFP4 checkpoint nearly halved cold TTFT in [section 4.1](#41-checkpoint-selection). The model omits softmax, recurrent updates and serving overhead, so treat it as a rough bound.

## 4. Optimization experiments

### 4.1 Checkpoint selection

All five checkpoints used BF16 KV. Memory, decode and cold TTFT below refer to 100K input tokens. Each checkpoint retrieved 20/20 needles at each of the four lengths.

| Checkpoint | Revision | Peak GiB | Decode tokens/s | Cold TTFT (s) | GSM8K correct | Decode tokens/J at 100K |
|---|---|---:|---:|---:|---:|---:|
| Qwen BF16 | `c2022362` | 24.66 | 76.8 | 12.07 | 146/150 | 0.24 |
| cyankiwi AWQ | `e4d2d39c` | 15.62 | 139.5 | 11.92 | 144/150 | 0.42 |
| Intel AutoRound | `29688b89` | **15.28** | **144.8** | 11.91 | 144/150 | 0.42 |
| Red Hat W4A16 | `bc9c6d5d` | 17.34 | 120.1 | 12.06 | 145/150 | 0.36 |
| AxionML NVFP4 | `97aef923` | 15.73 | 144.4 | **6.27** | 139/150 | 0.45 |

AutoRound had the lowest peak and missed two more math questions than BF16. NVFP4 nearly halved cold TTFT but missed seven more. See the [full checkpoint results](benchmarks/RESULTS.md) for all lengths, truncations and memory breakdowns.

### 4.2 Profiling

The [AutoRound traces](kernel_research/reference/profiling_results.md) separate work that grows with context from work that stays nearly constant.

| Operation | 4K | 100K |
|---|---:|---:|
| Main INT4 projections, prefill (ms/prompt) | 287.38 | 7,025.56 |
| FlashInfer attention, prefill (ms/prompt) | 8.17 | 4,059.15 |
| Main INT4 projections, decode (ms/token) | 2.972 | 2.967 |
| Attention including merge, decode (ms/token) | 0.174 | 2.179 |
| BF16 vocabulary head, decode (ms/token) | 1.286 | 1.284 |

Attention explains about 95% of the increase in summed decode kernel time. Overlapping launches count twice, so use the server measurements for wall-clock latency.

### 4.3 Custom kernels

The [isolated comparisons](kernel_research/custom/results.md) cover 94 shapes and 169 comparisons including shuffled KV pages. Stock launches were checked against the trace manifest. Both implementations were checked against FP32 references.

| ID | Operation and candidate | Isolated speedup | Enabled in SGLang |
|---|---|---:|---|
| K1 | INT4 prefill, tuned Marlin | 1.008× | No |
| K2 | Auxiliary prefill projection, tuned Marlin | 1.272× | No |
| K3 | [CUDA GEMV](kernel_research/custom/K3_int4_decode/v2/gemv.cu) for 4,096 × 4,096, tuned Marlin elsewhere | 1.108× | Yes |
| K4 | Auxiliary decode projection, Triton | 6.000× | No |
| K5 | [FlashInfer prefill](kernel_research/custom/K5_attention_prefill/README.md) with 24,576-page splits | 1.055× | Yes |
| K6 | FlashInfer decode partition tuning | 1.014× | No |
| K7 | [Triton vocabulary projection](kernel_research/custom/K7_lm_head/v1/kernel.py) | 1.056× | Yes |

K3 weights each shape by calls per generated token. Other rows use geometric means across shapes with sequential pages for attention. K4 overlapped K3 almost completely, limiting its potential wall-clock benefit. The server enables K3, K5 and K7 together. In the kernel experiments, the joint changes reduced 32K + 300 latency from 4.186 to 4.098 s and increased 4K decode from 215.8 to 230.2 tokens/s.

### 4.4 Runtime and KV cache ablations

The rows through B use the earlier AutoRound memory experiment. The final row comes from the separate run in section 3 and should be compared with the stock INT4 column there. The single-run tests isolate memory savings. Their timings are indicative. The five-run rows report medians for speed and latency. These are independent comparisons, so the gains cannot be added.

| Change from stock at 100K | Runs | Peak GiB | Decode tokens/s | Cold TTFT (s) |
|---|---:|---:|---:|---:|
| Stock reference | 5 | 15.28 | 151.6 | 10.48 |
| K3 + K5 + K7, BF16 KV | 5 | 15.28 | 158.7 | 10.21 |
| Stock reference for individual changes | 1 | 15.28 | 151.6 | 10.21 |
| Five recurrent slots | 1 | 15.13 | 151.5 | 10.33 |
| Disable prefill graphs | 1 | 14.71 | 151.6 | 10.36 |
| Prefill chunks of 2,048 tokens | 1 | 14.80 | 152.2 | 10.75 |
| FP8 KV alone | 1 | 13.72 | 176.3 | 11.41 |
| A · five slots, no prefill graphs, 2,048-token chunks | 5 | 14.21 | 151.6 | 10.90 |
| B · A plus FP8 KV | 5 | 12.64 | 176.4 | 12.12 |
| Final · B plus K3, K5 and K7 (section 3) | 5 | 12.65 | 191.1 | 11.07 |

With INT4 weights fixed, B reduced the 102,400-slot cache from 3.125 to 1.5625 GiB. The [memory breakdown](benchmarks/RESULTS.md#memory-ablation-intel-autoround-launch-settings) shows why savings overlap. Smaller chunks and disabling prefill graphs both affect graph memory. Three recurrent slots prevented startup.

### 4.5 Extended context

In the main comparison, stock INT4 handled 120,000 input tokens at 15.88 GiB and the final stack handled **261,000 at 15.14 GiB**. Each probe ran once and generated 500 tokens. Both fit within 16 GiB and exceeded 16 billion bytes.

The earlier memory experiment used configuration B with stock kernels and a 262,144-slot pool. At 261,000 input tokens it also peaked at 15.14 GiB. Three-run medians were 136.1 tokens/s, 55.1 s cold TTFT and 0.15 s cached TTFT.

## 5. Reproducing the results

### Run the three-configuration comparison

On a prepared Linux RTX 5090 host with port 30000 free, run from the repository root.

```bash
bash runs/benchmark.sh
```

The [runner](runs/benchmark.sh) starts one server at a time for BF16, stock AutoRound and the final stack. Each runs the 100 tool items, the standard performance suite and only the 32K and 100K retrieval rows. It enables SGLang's `qwen3_coder` tool parser. Keep the hardware fixed throughout.

Each run prints its directory under `benchmarks/results/comparison-*/`. For each configuration, read `tools/summary.json` (including accuracy change vs BF16), `perf/*.json` and `retrieval/*/summary.json`. Inspect `server.log`, `server.json` and `tools/predictions.jsonl` for details. Use the [active-weight formula](#computing-the-ceiling) for the ceiling row.

After the three standard runs, two separate server launches probe 120,000 input tokens for stock INT4 and 261,000 for the final stack, each with 500 outputs. BF16 weights exceed 16 GiB. To refine the longest input within budget, repeat a probe with a different token count, e.g. `bash runs/benchmark.sh capacity checkpoint 122000`. Record the longest successful input with a peak at or below 16 GiB. The probes do not establish an exact maximum.

### Prepare the host and inputs

Use Bash from the repository root on Linux with Python 3.12, `uv`, Rust, a C/C++ toolchain, CUDA with `nvcc`, a compatible driver and an idle RTX 5090. The custom CUDA build targets `sm_120f`. Follow [the installation guide, steps 1–3](setup_guide.txt) for prerequisites and the editable SGLang build. The [evaluation guide](benchmarks/README.md) explains the separate environments.

The comparison requires only the original BF16 and Intel AutoRound snapshots. Use the same writable cache for preparation and serving. On an existing host, reuse the two environments and cached models. Ensure the evaluation environment includes the updated [requirements](benchmarks/requirements.txt), including `jsonschema`.

```bash
export HF_HOME=/workspace/.hf_home
uv venv --python 3.12 .venv-eval
uv pip install --python .venv-eval/bin/python -r benchmarks/requirements.txt
.venv-eval/bin/hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a
.venv-eval/bin/hf download Intel/Qwen3.5-9B-int4-AutoRound --revision 29688b8959bebb6d019ddd8f174a5b4bfd670456
.venv-eval/bin/python benchmarks/mcb.py prepare
.venv-eval/bin/python benchmarks/mcb.py check
.venv-eval/bin/python benchmarks/tool_calling.py prepare
.venv-eval/bin/python benchmarks/test_tool_calling.py
```

### Optional checkpoint survey and individual runs

The older wrappers assume `/workspace/.hf_home` and use the full retrieval and GSM8K suite. The five-checkpoint survey needs all five downloads (about 57 GB).

```bash
# Five-checkpoint survey, including BF16. Check the final "Failed" line.
./runs/download_quant_models.sh
LCI_CUSTOM_KERNELS=0 ./runs/full_all.sh bf16
```

For individual runs, choose the relevant command.

```bash
LCI_CUSTOM_KERNELS=0 ./runs/eval_model.sh bf16 full
LCI_CUSTOM_KERNELS=0 ./runs/eval_model.sh intel-autoround full
LCI_CUSTOM_KERNELS=1 ./runs/eval_model.sh intel-autoround full  # BF16 KV
./runs/profile_model.sh intel-autoround
```

To reproduce **configuration B** with stock kernels, start the server in one terminal. The final configuration uses the same invocation with `LCI_CUSTOM_KERNELS=1`.

```bash
export HF_HOME=/workspace/.hf_home
mkdir -p benchmarks/results
LCI_CUSTOM_KERNELS=0 MAMBA_SLOTS=5 ./benchmarks/serve.sh intel-autoround \
  --disable-prefill-cuda-graph --chunked-prefill-size 2048 --kv-cache-dtype fp8_e4m3 \
  2>&1 | tee benchmarks/results/server-B.log
```

In a second terminal, wait for the health check to succeed. Use a distinct log name and label for each configuration.

```bash
export HF_HOME=/workspace/.hf_home
curl -fsS http://127.0.0.1:30000/health
.venv-eval/bin/python benchmarks/mcb.py run --model Intel/Qwen3.5-9B-int4-AutoRound
.venv-sglang/bin/python benchmarks/perf.py --label B --server-log benchmarks/results/server-B.log
```

Stop the foreground server before running [isolated kernel comparisons](kernel_research/custom/README.md).

```bash
source .venv-sglang/bin/activate
python kernel_research/compare.py --seed 123
python kernel_research/compare.py --kernels K3 --version v2 --seed 123
python kernel_research/kernel_times.py --kernels K3 --versions v1 v2
```

Quality reports and per-item predictions go to `benchmarks/results/<timestamp>/`. Check that `summary.json` reports `Complete` and that dataset hashes match. Performance JSON goes to `benchmarks/results/perf/`, traces to `profiling/traces/` and isolated comparisons to `kernel_research/results/`. These generated files are ignored by Git.

## 6. Repository structure

| Path | Purpose |
|---|---|
| [benchmarks/](benchmarks/) | Serving, performance measurement, quality evaluation, input checksums and [results](benchmarks/RESULTS.md) |
| [runs/](runs/) | Checkpoint downloads and wrappers for evaluation and profiling |
| [profiling/](profiling/) | Capture prefill and decode traces for the same model |
| [kernel_research/](kernel_research/kernel_research_readme.md) | Stock fixtures, trace signatures, custom implementations, numerical checks and timings |
| [sglang/](sglang/) | Vendored runtime with opt-in kernel dispatch |

The [integration module](sglang/python/sglang/srt/layers/lci_custom_kernels.py) reads `LCI_CUSTOM_KERNELS` at startup. It connects the [Marlin projection path](sglang/python/sglang/srt/layers/quantization/marlin_utils.py), [FlashInfer prefill planner](sglang/python/sglang/srt/layers/attention/flashinfer_backend.py) and [logits processor](sglang/python/sglang/srt/layers/logits_processor.py) to the selected changes. The [integration notes](kernel_research/custom/README.md#sglang-integration) document dispatch conditions and fallbacks.

## 7. Limitations

- **Laptop validation.** No run used a laptop power limit or a physical 16 GiB laptop. The final stack's 12.65 GiB peak at 100K fits both budget definitions, but the desktop measurements exclude OS and application pressure on shared memory.
- **Memory accounting.** Sampling excludes loading and can miss brief peaks. Runtime overhead includes allocations left over after subtracting logged components. The bandwidth calculation estimates traffic.
- **Workload and quality.** Synthetic token IDs control request length. A single-needle test with 20 items per length gives limited evidence about multi-document reasoning. The 100-item single-turn tool test uses local grading and is not an official BFCL leaderboard score.
- **Attribution.** The three integrated changes share one switch. The server comparison measures their combined effect. Individual memory experiments used one request each.
- **Portability.** Memory arithmetic transfers to other hardware, less what the OS and applications take from shared memory. Quality transfers only where the runtime supports the same INT4 weight and FP8 E4M3 KV formats. MLX, for example, quantizes the KV cache to integers, so a conversion needs re-testing. Speed transfers least: the kernels were tuned on an RTX 5090, and the bandwidth model gives only a rough estimate for integrated GPUs and Apple Silicon.
- **Model coverage.** Only Qwen3.5-9B was tested. Other 8–14B models, such as Gemma 4 12B, are untested.

## 8. Dependencies and licenses

### Model checkpoints

The links point to publisher model cards. Exact snapshot hashes are in [serve.sh](benchmarks/serve.sh).

| Model | License |
|---|---|
| [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | Apache-2.0 |
| [Intel/Qwen3.5-9B-int4-AutoRound](https://huggingface.co/Intel/Qwen3.5-9B-int4-AutoRound) | Intel directs users to the original Qwen license, Apache-2.0 |
| [cyankiwi/Qwen3.5-9B-AWQ-4bit](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit) | Apache-2.0 |
| [RedHatAI/Qwen3.5-9B-quantized.w4a16](https://huggingface.co/RedHatAI/Qwen3.5-9B-quantized.w4a16) | Apache-2.0 |
| [AxionML/Qwen3.5-9B-NVFP4](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4) | Apache-2.0 |

### Runtime, evaluation and data

| Component | License or terms |
|---|---|
| [SGLang](sglang/LICENSE), [Marlin template](sglang/python/sglang/kernels/jit/csrc/gemm/marlin/marlin_template.h), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [Apache TVM FFI](https://github.com/apache/tvm-ffi) | Apache-2.0 |
| [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) | BSD-style, including third-party notices |
| [Triton](https://github.com/triton-lang/triton) | MIT |
| [sgl-eval and vendored NeMo-Skills evaluation code](https://github.com/sgl-project/sgl-eval/blob/main/README.md), [RULER](https://github.com/NVIDIA/RULER) | Apache-2.0 |
| [GSM8K](https://github.com/openai/grade-school-math/blob/master/LICENSE), [Wonderwords](https://pypi.org/project/wonderwords/) | MIT |
| [BFCL dataset](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) | Apache-2.0 |
| [jsonschema](https://github.com/python-jsonschema/jsonschema) | MIT |
| [Transformers](https://github.com/huggingface/transformers), [Tokenizers](https://github.com/huggingface/tokenizers), [Hugging Face Hub](https://github.com/huggingface/huggingface_hub) | Apache-2.0 |
| [HTTPX](https://github.com/encode/httpx), [Jinja2](https://github.com/pallets/jinja), [nvidia-ml-py](https://pypi.org/project/nvidia-ml-py/) | BSD-3-Clause |
| [NVIDIA CUDA toolkit and libraries](https://docs.nvidia.com/cuda/eula/), driver and profiling tools | NVIDIA terms apply separately |

The [client requirements](benchmarks/requirements.txt) and [SGLang build metadata](sglang/python/pyproject.toml) list package requirements. [Section 2](#runtime-versions) lists the runtime versions used for the main comparison.
