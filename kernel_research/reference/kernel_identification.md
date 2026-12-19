# Mapping K1, K3, K5, K6 and K7 to SGLang

These IDs are local to this study. A mathematical operation can launch multiple
CUDA kernels. A single compiled signature can also serve many matrix shapes.
[expected_kernels.json](expected_kernels.json) records the exact demangled names
and geometry taken from the AutoRound traces. The shape assignments combine
recorded CPU shapes, source dispatch rules and the order of the CUDA launches.

## Model path

The text backbone has 32 blocks, repeating three gated DeltaNet (GDN) blocks
and one full-attention block eight times. All 32 use a dense gated MLP. The
projections use symmetric INT4 weights with one BF16 scale per 128 input
features for each output channel. Hidden states, the KV cache and the untied
vocabulary head are BF16. The GDN recurrent state is FP32.

| Operation | Prefill | Decode |
|---|---|---|
| GDN QKVZ projection | K1 | K3 |
| GDN auxiliary B/A projection | K2 | K4 |
| Full attention QKV and output gate projection | K1 | K3 |
| Full attention over stored keys and values | K5 | K6 + merge |
| Output projection after GDN or attention | K1 | K3 |
| Fused MLP gate/up projection, then separate down projection | K1 twice | K3 twice |
| Vocabulary logits for the last hidden state | K7 | K7 |

K2 accounts for 0.12% of summed 100K prefill kernel time. K4 overlaps the
main projection on another stream. Both are tracked in the reference totals
and excluded from the five baseline targets. Embedding lookup, GDN updates,
normalization, RoPE, cache writes, SiLU, residuals and sampling are separate.

## K1 and K3 — Marlin

[The fixture](../baselines/marlin.py) calls
[`gptq_marlin_gemm`](../../sglang/python/sglang/kernels/ops/gemm/gptq_marlin.py#L37).
It follows the [runtime wrapper](../../sglang/python/sglang/srt/layers/quantization/marlin_utils.py#L530)
and the [SGLang test](../../sglang/test/registered/kernels/ops/gemm/test_gptq_marlin.py).
The test's FP16 example uses different flags. Our BF16 cases enable FP32
reduction, use full K, and disable atomic reduction, activation ordering,
explicit zero points and bias.

For X[M,K] × W[K,N] → Y[M,N], both activations and output are contiguous BF16.
The case name gives M × K × N. The source of each shape follows from the
[QKVZ](../../sglang/python/sglang/srt/models/qwen3_5.py#L675),
[attention](../../sglang/python/sglang/srt/models/qwen3_5.py#L1337) and
[MLP](../../sglang/python/sglang/srt/models/qwen2_moe.py#L279) projections.

| Projection | K | N | Calls per chunk or decode step |
|---|---:|---:|---:|
| GDN QKVZ | 4096 | 12288 | 24 |
| Full attention Q, gate, K and V | 4096 | 10240 | 8 |
| Either output projection | 4096 | 4096 | 32 |
| MLP gate + up | 4096 | 24576 | 32 |
| MLP down | 12288 | 4096 | 32 |

The [packing helper](../../sglang/python/sglang/test/test_marlin_utils.py#L128)
generates synthetic `uint4b8` codes with bias 8. Eight codes occupy one int32.
Marlin uses a tiled, permuted int32 tensor [K/16, 2N] and permuted BF16
scales [K/128, N]. The [runtime loader](../../sglang/python/sglang/srt/hardware_backend/gpu/quantization/gptq_kernels.py#L121)
repacks the original GPTQ export into this layout. A raw checkpoint tensor
cannot be passed directly. The numerical reference multiplies X by the
dequantized fixture weights in FP32, excluding quantization error from the test.

[CUDA dispatch](../../sglang/python/sglang/kernels/jit/csrc/gemm/marlin/gptq_marlin.cuh#L644)
splits M at 1,024 rows when N exceeds 4,096 for these shapes. One wide
M=4,096 call therefore launches K1 four times. The final chunk of the 100K
prompt has 1,696 valid rows padded to 1,792 in the captured projections and
launches K1 twice for wide N. N=4,096 needs one launch. M=1 always needs one
K3 launch and uses the small-M tile. A dedicated GEMV would be a replacement
for this GEMM specialization.

## K5 and K6 — FlashInfer

[The fixture](../baselines/flashinfer_attention.py) uses the SGLang
[FA2 backend](../../sglang/python/sglang/srt/layers/attention/flashinfer_backend.py#L374)
and the [FlashInfer paged API](https://docs.flashinfer.ai/api/attention.html).
One request has 16 query heads, four KV heads, head width 256 and softmax
scale 1/16. RoPE is already applied. Layout is NHD, one token per page.
Q has shape [query tokens, 16, 256]. K and V are separate BF16 pools of
[102401, 4, 256], each equivalent to [102401, 1, 4, 256] with the page axis.
Page IDs are contiguous int32 values from 1 through the active length, with
slot zero reserved. Actual allocator fragmentation cannot be inferred from
the traces. The synthetic page mapping is a controlled assumption.

- **K5.** [BatchPrefillWithPagedKVCacheWrapper](../../sglang/python/sglang/srt/layers/attention/flashinfer_backend.py#L1664)
  uses causal attention aligned to the end of the active cache. A 100K request
  has 24 chunks of 4,096 queries and a final 1,696. The case suffix gives the
  full KV length **including** the current chunk. The last grid has 106 blocks
  in X instead of 256. K5-4096 also represents the standalone 4K prefill.
- **K6.** [BatchDecodeWithPagedKVCacheWrapper](../../sglang/python/sglang/srt/layers/attention/flashinfer_backend.py#L1330)
  enables tensor cores and persistent graph metadata. Its
  [forward call](../../sglang/python/sglang/srt/layers/attention/flashinfer_backend.py#L1810)
  launches a kernel named `BatchPrefillWithPagedKVCacheKernel` with mask mode 0,
  followed by `PersistentVariableLengthMergeStatesKernel`. Verify both. For
  4K and 100K prompts the fixture uses one new query and respectively 4,097
  and 100,001 valid keys, representing the first decode step. Trace medians
  pool the 25 adjacent steps per prompt.

K5 and K6 time only the forward call on a prepared cache. KV allocation, writes,
index creation and planning are excluded. The independent reference uses
FP32 grouped matrix products and stable softmax, tiled into 32 query rows to
avoid materializing the full 100K attention matrix.

## K7 — BF16 vocabulary projection

[The fixture](../baselines/lm_head.py) mirrors
[`torch.matmul(lhs, lm_head.weight.T)`](../../sglang/python/sglang/srt/layers/logits_processor.py#L1920).
The 4K prefill trace links the cuBLAS GEMV to `aten::mm` by external ID 83699.
BF16 inputs have shapes [1, 4096] and [4096, 248320] with strides [4096, 1]
and [1, 4096]. Transpose a contiguous [248320, 4096] weight **without**
making the transpose contiguous. The BF16 output is [1, 248320]. The FP32
reference processes 8,192 vocabulary rows at a time. No sampling or softcap
kernel is included.

## Launch geometry on the recorded RTX 5090

| ID | Grid | Block | Shared bytes | Specialization |
|---|---|---|---:|---|
| K1 | 170 × 1 × 1 | 256 × 1 × 1 | 101376 | M,N,K tile 64,256,64 |
| K3 | 170 × 1 × 1 | 256 × 1 × 1 | 101376 | M,N,K tile 8,128,128 |
| K5 | 256 × 1 × 4 | 32 × 4 × 1 | 49152 | Causal mask |
| K5 tail | 106 × 1 × 4 | 32 × 4 × 1 | 49152 | Same signature as K5 |
| K6 | 85 × 1 × 4 | 32 × 1 × 4 | 73728 | No mask |
| K6 merge | 170 × 1 × 1 | 32 × 4 × 1 | 8704 | Split-KV reduction |
| K7 | 62080 × 1 × 1 | 16 × 4 × 1 | 272 | cuBLAS BF16 GEMV |

Changing GPU, driver, runtime, graph settings or library version can change
dispatch. Report any mismatch even if the numerical comparison passes.
