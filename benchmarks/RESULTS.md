# Results: 4-bit Qwen3.5-9B checkpoints vs BF16

Runs from 2026-12-15 on one RTX 5090 (32 GB, 450 W limit, driver 610.57.04).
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

Decode runs at 88% to 98% of the memory-bandwidth ceiling, which is 1,792 GB/s. That
ceiling assumes every token reads all weights once plus the KV cache. It slightly
overstates utilisation, because the weights include the vision encoder, which decode
never reads.

## Memory (GB)

Peak GPU memory equals the reservation made at startup. It did not grow during the
100K requests.

| Model | Weights | KV cache (102,400 tok) | Recurrent state | CUDA graphs | Other overhead | **Peak** |
|---|---:|---:|---:|---:|---:|---:|
| bf16 | 17.62 | 3.12 | 0.43 | 0.85 | 4.46 | **26.48** |
| cyankiwi-awq | 8.43 | 3.12 | 0.43 | 1.03 | 3.76 | **16.77** |
| intel-autoround | 8.11 | 3.12 | 0.43 | 1.01 | 3.75 | **16.41** |
| redhat-w4a16 | 10.36 | 3.12 | 0.43 | 0.86 | 3.85 | **18.62** |
| axion-nvfp4 | 8.37 | 3.12 | 0.43 | 1.15 | 3.83 | **16.89** |

"Other overhead" is the peak minus the listed parts. It covers the CUDA context, activation
buffers and the PyTorch allocator cache, and it has not been broken down further. No
configuration fits within 16 GB yet. By default, SGLang reserved 66 recurrent-state slots
(3.2 GB) for this model, where 8 slots (0.43 GB) are enough for a batch size of 1.

The 4-bit checkpoints decode 1.6x to 2.3x faster than BF16 and use 7.9 to 10.1 GB less memory.

## Not yet measured

- The constrained configuration: a 16 GB budget and a 150 W limit.
