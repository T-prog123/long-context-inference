# Results: 4-bit Qwen3.5-9B checkpoints vs BF16

Runs from 2026-12-15 on one RTX 5090 (32 GiB, 450 W limit, driver 610.57.04).
The software was SGLang source tree `fc793a54fd70`, torch 2.15.0+cu134 and sgl-eval 0.1.3.
All runs used a batch size of 1, served with `benchmarks/serve.sh`:
- context 102,400 tokens
- KV cache capped at 102,400 tokens (BF16 KV)
- 8 recurrent-state slots
- `--mem-fraction-static 0.80`

| Key | Checkpoint | Revision | Format |
|---|---|---|---|
| bf16 | Qwen/Qwen3.5-9B | c2022362 | BF16 |
| cyankiwi-awq | cyankiwi/Qwen3.5-9B-AWQ-4bit | e4d2d39c | INT4 weights, group 32 (compressed-tensors) |
| intel-autoround | Intel/Qwen3.5-9B-int4-AutoRound | 29688b89 | INT4 weights, group 128 (AutoRound) |
| redhat-w4a16 | RedHatAI/Qwen3.5-9B-quantized.w4a16 | bc9c6d5d | INT4 weights, group 128; linear-attention layers kept BF16 |
| axion-nvfp4 | AxionML/Qwen3.5-9B-NVFP4 | 97aef923 | NVFP4 weights and activations (ModelOpt) |

## Quality (MCB)

The scores below are correct answers out of 20 for each needle length and out of 150 for GSM8K.
Every model decoded greedily with thinking disabled.

| Model | Needle 4K | 32K | 64K | 100K | GSM8K | vs BF16 | GSM8K truncated | Suite time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bf16 | 20 | 20 | 20 | 20 | 146 (97.33%) | reference | 3 | 17.9 min |
| cyankiwi-awq | 20 | 20 | 20 | 20 | 144 (96.00%) | -1.33 pts | 4 | 12.7 min |
| intel-autoround | 20 | 20 | 20 | 20 | 144 (96.00%) | -1.33 pts | 3 | 12.6 min |
| redhat-w4a16 | 20 | 20 | 20 | 20 | **145 (96.67%)** | **-0.67 pts** | 5 | 14.0 min |
| axion-nvfp4 | 20 | 20 | 20 | 20 | 139 (92.67%) | -4.67 pts | 4 | 8.5 min |

GSM8K answers were capped at 2,048 tokens for every model. The needles show no loss at
any length. On GSM8K, the INT4 checkpoints lose 1 or 2 questions out of 150, which is
within noise, while NVFP4 loses 7. One GSM8K question is worth 0.67 points.

The earlier BF16 reference run capped GSM8K at 512 tokens and scored 137/150, with 12
answers truncated. That run is superseded here.

## Speed

Each model ran 5 times per length with 500 generated tokens; the table gives medians.
Prompts are seeded synthetic token ids. For the cached measurement, the same document
was asked a new question after it had been cached.

Decode throughput (tok/s):

| Model | 4K | 32K | 64K | 100K |
|---|---:|---:|---:|---:|
| bf16 | 91.3 | 86.1 | 81.2 | 76.8 |
| cyankiwi-awq | 196.4 | 173.8 | 154.8 | 139.5 |
| intel-autoround | **207.0** | **182.0** | **161.4** | **144.8** |
| redhat-w4a16 | 160.0 | 144.3 | 131.3 | 120.1 |
| axion-nvfp4 | 206.2 | 181.5 | 161.0 | 144.4 |

Time to first token (s), cold / cached:

| Model | 4K | 32K | 64K | 100K |
|---|---:|---:|---:|---:|
| bf16 | 0.35 / 0.06 | 3.06 / 0.08 | 6.97 / 0.11 | 12.07 / 0.12 |
| cyankiwi-awq | 0.34 / 0.06 | 3.02 / 0.08 | 6.89 / 0.10 | 11.92 / 0.13 |
| intel-autoround | 0.34 / 0.07 | 3.01 / 0.08 | 6.87 / 0.10 | 11.91 / 0.10 |
| redhat-w4a16 | 0.35 / 0.07 | 3.07 / 0.13 | 6.95 / 0.11 | 12.06 / 0.13 |
| axion-nvfp4 | **0.11** / 0.07 | **1.16** / 0.08 | **3.18** / 0.11 | **6.27** / 0.10 |

Inter-token latency p50 / p95 (ms), end-to-end time for 32K in and 300 out, and energy at the 450 W limit:

| Model | ITL 4K | ITL 100K | E2E 32K+300 | Tokens/J at 4K / 100K |
|---|---:|---:|---:|---:|
| bf16 | 10.96 / 11.25 | 13.03 / 13.37 | 6.54 s | 0.28 / 0.24 |
| cyankiwi-awq | 5.09 / 5.38 | 7.17 / 7.43 | 4.73 s | 0.57 / 0.42 |
| intel-autoround | 4.83 / 5.13 | 6.91 / 7.16 | 4.65 s | 0.61 / 0.42 |
| redhat-w4a16 | 6.25 / 6.59 | 8.33 / 8.65 | 5.13 s | 0.49 / 0.36 |
| axion-nvfp4 | 4.84 / 5.20 | 6.93 / 7.22 | **2.82 s** | **0.64 / 0.45** |

## Estimated decode traffic relative to peak bandwidth

The estimate assumes one read of the loaded weights and the active KV cache per
generated token. We scale the KV pool by input length / 102,400, convert GiB to
bytes and multiply by measured tokens/s. The RTX 5090 ceiling is 1,792 × 10⁹ bytes/s.

| Model | 4K | 32K | 64K | 100K |
|---|---:|---:|---:|---:|
| bf16 | 97.1% | 96.0% | 95.5% | 95.1% |
| cyankiwi-awq | 100.7% | 98.2% | 96.7% | 96.0% |
| intel-autoround | 102.1% | 99.3% | 97.8% | 96.8% |
| redhat-w4a16 | 100.5% | 98.2% | 97.2% | 96.4% |
| axion-nvfp4 | 105.0% | 101.9% | 100.0% | 98.8% |

Values above 100% expose an overestimate of bytes read per token. For example,
the weight allocation includes the vision encoder, which text decode skips.
Actual DRAM traffic was not measured.

## GPU memory at 100K input tokens (GiB)

We interpret the brief's “16 GB” as 16 GiB (17,179,869,184 bytes) of GPU memory.
Peak is the highest device-wide NVML sample during the 100K benchmark, polled
every 20 ms. Sampling starts after server startup and excludes model loading.
The 100K peaks were within 0.002 GiB of the idle reservations.

| Model | Weights | KV cache (102,400 tok) | Recurrent state | CUDA graphs | Other overhead | **Peak** |
|---|---:|---:|---:|---:|---:|---:|
| bf16 | 17.62 | 3.12 | 0.43 | 0.85 | 2.64 | **24.66** |
| cyankiwi-awq | 8.43 | 3.12 | 0.43 | 1.03 | 2.61 | **15.62** |
| intel-autoround | 8.11 | 3.12 | 0.43 | 1.01 | 2.61 | **15.28** |
| redhat-w4a16 | 10.36 | 3.12 | 0.43 | 0.86 | 2.57 | **17.34** |
| axion-nvfp4 | 8.37 | 3.12 | 0.43 | 1.15 | 2.66 | **15.73** |

The original reports mixed decimal NVML totals with SGLang components already
in GiB. We converted the totals and recomputed overhead as peak minus the four
logged components. This residual includes CUDA context, activations, allocator
cache and any other device usage. SGLang initially reserved 66 recurrent-state
slots (~3.2 GiB). Eight slots (0.43 GiB) sufficed for these single-request runs.

The 4-bit checkpoints saved 7.32–9.38 GiB versus BF16 at 100K. AutoRound,
cyankiwi AWQ and AxionML NVFP4 stayed below 16 GiB. AutoRound had the lowest
peak, leaving about 733 MiB. None stayed below 16 billion bytes.

### Memory ablation: intel-autoround launch settings

Stock `serve.sh` settings, then one change at a time, then all changes combined.
Each row is one 100K request (`perf.py --lengths 100000 --runs 1`), RTX 5090 at 575 W,
2026-12-19. Memory is deterministic; the speed columns are single runs and only indicative.

| Config | Change | KV | Rec. state | CUDA graphs | Other | **Peak** | Saved | Decode 100K (tok/s) | TTFT cold 100K (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock | – | 3.12 | 0.43 | 1.03 | 2.59 | **15.28** | – | 151.6 | 10.21 |
| FP8 KV | `--kv-cache-dtype fp8_e4m3` | 1.56 | 0.43 | 1.03 | 2.59 | **13.72** | 1.56 | 176.3 | 11.41 |
| No prefill graphs | `--disable-prefill-cuda-graph` | 3.12 | 0.43 | 0.10 | 2.95 | **14.71** | 0.57 | 151.6 | 10.36 |
| 5 recurrent slots | `MAMBA_SLOTS=5` | 3.12 | 0.29 | 1.03 | 2.58 | **15.13** | 0.15 | 151.5 | 10.33 |
| Chunk 2048 | `--chunked-prefill-size 2048` | 3.12 | 0.43 | 0.66 | 2.48 | **14.80** | 0.48 | 152.2 | 10.75 |
| Combined | all four | 1.56 | 0.29 | 0.10 | 2.58 | **12.64** | 2.64 | 178.1 | 12.09 |

- FP8 KV halves the KV cache exactly. It is the only change here that can affect answers (MCB pending).
- Disabling prefill graphs frees 0.93 GiB of graphs, but eager prefill activations add 0.36 GiB to "other".
- Chunk 2048 saves mostly through smaller prefill graphs (captured only up to 2,048 tokens), not activations.
  Combined with no prefill graphs, it brings "other" back from 2.95 to 2.58 GiB.
- SGLang needs 5 recurrent slots per request for this model; 3 slots refused to start
  ("state cache is too small to serve any requests").
- Individual savings sum to 2.76 GiB; combined saves 2.64 GiB.
- Raw: `benchmarks/results/perf/20261219T21*-mem-*.json` and `benchmarks/results/server-mem-*.log` (git-ignored).

### Lean launch configs: full speed and quality

- **A**: `--disable-prefill-cuda-graph --chunked-prefill-size 2048`, `MAMBA_SLOTS=5` (BF16 KV). Cannot change answers in a meaningful way, so speed only.
- **B**: A + `--kv-cache-dtype fp8_e4m3`. Speed and MCB.

Full `perf.py` (median of 5) and `mcb.py run`, 2026-12-19, same VM at 575 W. Stock is the same day's
`intel-autoround-lci0` run (custom kernels off).

| | Stock | A | B (FP8 KV) |
|---|---:|---:|---:|
| **Peak at 100K (GiB)** | **15.28** | **14.21** | **12.64** |
| Decode 4K / 32K / 64K / 100K (tok/s) | 215.8 / 190.5 / 168.9 / 151.6 | 217.6 / 190.3 / 168.9 / 151.6 | 217.2 / 201.3 / 189.3 / 176.4 |
| TTFT cold 4K / 32K / 100K (s) | 0.29 / 2.62 / 10.48 | 0.29 / 2.63 / 10.90 | 0.29 / 2.80 / 12.12 |
| TTFT cached 4K / 32K / 100K (s) | 0.041 / 0.051 / 0.068 | 0.070 / 0.078 / 0.095 | 0.069 / 0.080 / 0.099 |
| ITL p50 / p95 4K (ms) | 4.63 / 4.73 | 4.60 / 4.71 | 4.61 / 4.71 |
| ITL p50 / p95 100K (ms) | 6.58 / 6.73 | 6.59 / 6.71 | 5.67 / 5.79 |
| E2E 32K + 300 (s) | 4.19 | 4.22 | 4.27 |
| Needles 4K / 32K / 64K / 100K | 20 / 20 / 20 / 20 | not run | 20 / 20 / 20 / 20 |
| GSM8K (/150) | 144 | not run | 143 (BF16 ref: 146) |

- A saves 1.07 GiB with no decode cost; cold TTFT at 100K is 4% slower and cached TTFT ~27 ms slower
  (likely because the short uncached tail now runs without a prefill graph; not verified).
- B saves 2.64 GiB. FP8 KV halves attention reads, so decode is faster as context grows (+16% at 100K)
  but cold prefill is slower (+16% at 100K). Retrieval is unchanged; GSM8K is one answer lower, within noise.
- Raw: `benchmarks/results/perf/20261219T212254Z-lean-A.json`, `20261219T214103Z-lean-B-fp8kv.json`,
  MCB `benchmarks/results/20261219T212354.574447Z` (git-ignored).

### Config B at the model's context limit (262,144 tokens)

B with `--context-length 262144 --max-total-tokens 262144` (Qwen3.5-9B `max_position_embeddings`).
One 261,000-token prompt + 500 output tokens, median of 3 runs, 2026-12-19, 575 W. Memory and time only;
quality was not measured at this length.

| | KV (FP8) | Rec. state | CUDA graphs | Other | **Peak** | TTFT cold | TTFT cached | Decode | ITL p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B, 100,000 tokens | 1.56 | 0.29 | 0.10 | 2.58 | **12.64 GiB** | 12.1 s | 0.10 s | 176.4 tok/s | 5.67 / 5.79 ms |
| B, 261,000 tokens | 4.00 | 0.29 | 0.10 | 2.64 | **15.14 GiB** | 55.1 s | 0.15 s | 136.1 tok/s | 7.35 / 7.49 ms |

- 261,000 tokens fit in 16 GiB with ~0.86 GiB to spare; only the KV cache grows.
- Raw: `benchmarks/results/perf/20261219T220419Z-lean-B-262k.json` (git-ignored).

## Not yet measured

- Startup and inference on a physical 16 GiB GPU, and performance at 150 W.
