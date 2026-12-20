# Fast long-context inference on a laptop memory budget

[Main results](#3-main-results) · [Optimization experiments](#4-optimization-experiments) · [Reproduction](#5-reproducing-the-results) · [Licenses](#8-dependencies-and-licenses)

## 1. Overview

How much of a 100,000-token document can a single user keep on the GPU while leaving room for other applications? This project studies **Qwen3.5-9B in SGLang** on an RTX 5090, targeting a 16 GiB inference budget and answers of 200–500 tokens.

Three experiments capture the main trade-offs at a 575 W power limit.

- **Kernel changes** raised decode throughput from 151.6 to 158.7 tokens/s at 100K and cut cold time to first token (TTFT) from 10.48 to 10.21 s with BF16 KV.
- **Smaller runtime allocations and FP8 KV** reduced peak memory from 15.28 to 12.64 GiB at 100K with stock kernels. Decode reached 176.4 tokens/s, but cold TTFT rose to 12.12 s.
- **Longer context** with the same memory settings and a larger KV pool reached 261,000 input tokens plus 500 output tokens at 15.14 GiB. Accuracy at this length is unknown.

The [main comparison](#3-main-results) measures BF16, stock INT4 and the combined stack in a separate run on one host.

## 2. Experimental setup

### Hardware and software

All experiments used one NVIDIA GeForce RTX 5090 (SM120, 32 GiB, 1,792 GB/s theoretical bandwidth), batch size one and one active request. Compare timings within each experiment.

| | Checkpoint selection and initial profiling | Kernel and memory experiments |
|---|---|---|
| GPU power limit | 450 W | 575 W |
| NVIDIA driver | 610.57.04 | 580.95.05 |
| Python | 3.12.3 | 3.12.16 |
| PyTorch | 2.15.0+cu134 | 2.15.0+cu134 |
| CUDA toolkit | 13.3 | 13.4 |
| SGLang | Source tree `fc793a54fd70` | Same base with [opt-in hooks](sglang/python/sglang/srt/layers/lci_custom_kernels.py) |
| Kernel libraries | FlashInfer 0.7.7 pinned | FlashInfer 0.7.7, Triton 3.9.0 |

The [server launcher](benchmarks/serve.sh) pins each checkpoint revision. The reference launch sets a 102,400-token window and KV pool, eight recurrent-state slots and a static memory fraction of 0.80. “Stock” means the standard SGLang kernel paths with these explicit serving limits. The limits keep the allocation comparable across checkpoints.

### Measurement protocol

- [Performance](benchmarks/perf.py) uses the same seeded token IDs for each configuration. The last 32 IDs represent a short question. Input lengths are 4,096, 32,768, 65,536 and 100,000 tokens. The server is warm throughout.
- **Decode** uses greedy generation with EOS ignored. The reported rate is 499 intervals divided by elapsed time from the first to the 500th token, then the median over five requests. Inter-token latency (ITL) percentiles pool the intervals across those requests.
- **Cold TTFT** starts after clearing the prefix cache. **Cached TTFT** uses a separately primed document and a new question. End-to-end latency times a fresh 32,768-token prompt through the 300th output token.
- **Memory** is the highest device-wide NVML sample during inference, polled every 20 ms. **Energy** uses the change in the NVML energy counter during decode. GiB means 2³⁰ bytes, GB means 10⁹ bytes.
- [Quality](benchmarks/mcb.py) uses `sgl-eval` 0.1.3, a pinned tokenizer, [frozen inputs](benchmarks/checksums.json), greedy decoding, thinking disabled and natural stopping. Each length has 20 RULER2 `mk_niah_basic` examples. GSM8K uses the first 150 test items. Generation limits are 128 and 2,048 tokens respectively.

## 3. Main results

**BF16** is the original model and accuracy reference. **Stock INT4** is Intel AutoRound with BF16 KV. The **final stack** combines AutoRound with the K3, K5 and K7 changes, five recurrent slots, 2,048-token prefill chunks, prefill graphs disabled and FP8 E4M3 KV.

All three columns come from the same 20 December 2026 desktop run with the host power limit unchanged. The RTX 5090 ran driver 595.112.07, CUDA toolkit 13.2, Python 3.12.3, PyTorch 2.15.0+cu134, FlashInfer 0.7.7 and Triton 3.9.0. The server used SGLang source tree `b754633af41d`. The table in section 2 describes the earlier experiments.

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

One retrieval miss changes a score by five percentage points. The capacity probes ran once each. Stock INT4 peaked at 15.88 GiB for 120,000 inputs and the final stack at 15.14 GiB for 261,000 inputs. These lengths are lower bounds on capacity. Retrieval testing stopped at 100K.

### Tool-call scoring

[The evaluator](benchmarks/tool_calling.py) uses the pinned [BFCL v3 multiple split](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/tree/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda), IDs `multiple_0` through `multiple_99`. Each prompt offers several tools and expects one call. It replaces dots in names with underscores, converts Python types to JSON Schema and sends one greedy request with automatic tool choice, thinking disabled and a 512-token limit. No tool is executed.

This is a local strict score on BFCL inputs. A correct answer requires exactly one complete call, the expected tool, schema-valid arguments and a listed value for every required answer field. The empty-string alternative permits omission. Strings and array order must match a supplied alternative. All rates use the same 100 items.

- An invalid name is absent from the offered tools. Choosing an offered distractor is incorrect but has a valid name.
- Malformed arguments include invalid JSON, a non-object or a violation of the selected tool's schema. A schema-valid wrong value only affects accuracy.
- Missing, multiple and truncated calls fail accuracy and have separate counters. Error flags can overlap. Scoring uses the API's parsed calls. A failed HTTP request interrupts the run.

### Computing the ceiling

Only eight of the 32 blocks store full attention history. The other 24 maintain recurrent state per slot. Each retained token needs `2 × 8 × 4 × 256` elements for keys and values across the full-attention layers. That is 32 KiB in BF16 or 16 KiB in FP8.

For text decode, the [projection shapes and call counts](kernel_research/reference/kernel_identification.md) give 6,918,504,448 block weights and a BF16 vocabulary head with 248,320 × 4,096 weights. With one read per weight and active KV element, the estimate is

```text
weight bytes = 6,918,504,448 × w + 2 × 248,320 × 4,096
w            = 2 for BF16, or 0.5 + 2/128 for INT4 with BF16 group scales
ceiling      = 1,792,000,000,000 / (weight bytes + input tokens × KV bytes per token)
share (%)    = 100 × measured tokens/s / ceiling
```

At 100K, stock INT4 reads an estimated 8.88 GB per token, giving 201.8 tokens/s at peak bandwidth. This model excludes the vision encoder, full embedding-table reads, recurrent updates and intermediate traffic. The older `bandwidth_util_pct` field in `perf.py` counts all resident weights and can exceed 100%. The table above uses the active-weight calculation.

## 4. Optimization experiments

### 4.1 Checkpoint selection

All five checkpoints used BF16 KV at **450 W**. Memory, decode and cold TTFT below refer to 100K input tokens. Each checkpoint retrieved 20/20 needles at each of the four lengths.

| Checkpoint | Revision | Peak GiB | Decode tokens/s | Cold TTFT (s) | GSM8K correct | Decode tokens/J at 100K |
|---|---|---:|---:|---:|---:|---:|
| Qwen BF16 | `c2022362` | 24.66 | 76.8 | 12.07 | 146/150 | 0.24 |
| cyankiwi AWQ | `e4d2d39c` | 15.62 | 139.5 | 11.92 | 144/150 | 0.42 |
| Intel AutoRound | `29688b89` | **15.28** | **144.8** | 11.91 | 144/150 | 0.42 |
| Red Hat W4A16 | `bc9c6d5d` | 17.34 | 120.1 | 12.06 | 145/150 | 0.36 |
| AxionML NVFP4 | `97aef923` | 15.73 | 144.4 | **6.27** | 139/150 | 0.45 |

AutoRound had the lowest peak and missed two more math questions than BF16. NVFP4 nearly halved cold TTFT but missed seven more. See the [full checkpoint results](benchmarks/RESULTS.md) for all lengths, truncations and memory breakdowns.

### 4.2 Profiling

The [450 W AutoRound traces](kernel_research/reference/profiling_results.md) separate work that grows with context from work that stays nearly constant.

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

K3 weights each shape by calls per generated token. Other rows use geometric means across shapes with sequential pages for attention. K4 overlapped K3 almost completely, limiting its potential wall-clock benefit. The server enables K3, K5 and K7 together. At 575 W, the joint changes reduced 32K + 300 latency from 4.186 to 4.098 s and increased 4K decode from 215.8 to 230.2 tokens/s.

### 4.4 Runtime and KV cache ablations

The rows through B use the earlier **575 W** AutoRound experiment. The final row comes from the separate run in section 3 and should be compared with the stock INT4 column there. The single-run tests isolate memory savings. Their timings are indicative. The five-run rows report medians for speed and latency. These are independent comparisons, so the gains cannot be added.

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

For a cold 100K prompt and 500 outputs, `TTFT + 499 / decode rate` estimates **13.77 s for stock and 14.95 s for B**. Faster decode recovers only 0.46 s of the 1.64 s cold TTFT penalty. With a cached prefix the TTFT difference falls to 31 ms.

### 4.5 Extended context

With B and a 262,144-slot pool, **261,000 input tokens plus 500 outputs** ran at 136.1 tokens/s, with 55.1 s cold TTFT and 0.15 s cached TTFT (three-run medians). Peak memory was 15.14 GiB, within 16 GiB but above 16 billion bytes. This was a capacity test with stock kernels. Retrieval was tested only through 100K.

## 5. Reproducing the results

### Run the three-configuration comparison

On a prepared Linux RTX 5090 host with port 30000 free, run from the repository root.

```bash
bash runs/benchmark.sh
```

The [runner](runs/benchmark.sh) starts one server at a time for BF16, stock AutoRound and the final stack. Each runs the 100 tool items, the standard performance suite and only the 32K and 100K retrieval rows. It enables SGLang's `qwen3_coder` tool parser and leaves the GPU power limit unchanged. Keep the hardware and power limit fixed throughout.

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

- **Laptop validation.** No 150 W profile or physical 16 GiB laptop run was performed. The desktop measurements exclude OS and application pressure on shared memory. The 100K configuration B peak fits both 16 GiB and 16 decimal GB.
- **Memory accounting.** Sampling excludes loading and can miss brief peaks. Runtime overhead includes allocations left over after subtracting logged components. The bandwidth calculation estimates traffic.
- **Workload and quality.** Synthetic token IDs control request length. A single-needle test with 20 items per length gives limited evidence about multi-document reasoning. The 100-item single-turn tool test uses local grading and is not an official BFCL leaderboard score.
- **Attribution.** The three integrated changes share one switch. The server comparison measures their combined effect. Individual memory experiments used one request each.
- **Portability.** Kernel shapes, launch geometry and cache behavior were tuned on an RTX 5090. Performance on integrated GPUs and Apple Silicon is unknown.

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

The [client requirements](benchmarks/requirements.txt) and [SGLang build metadata](sglang/python/pyproject.toml) list package requirements. The run archive includes package versions and available license metadata for both Python environments in `setup/*-packages.tsv`.
