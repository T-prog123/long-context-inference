"""Opt-in custom kernels from kernel_research/ for the Qwen3.5-9B experiments.

Set LCI_CUSTOM_KERNELS=1 to enable all three; unset, SGLang runs stock.
- K3: INT4 Marlin single-token projections (AutoRound decode).
- K5: FlashInfer FA2 paged prefill with a fixed 24,576-page KV split.
- K7: BF16 LM head for one hidden state.
Each hook returns None for any input outside its measured shapes, and the
caller then runs the stock path.
"""
import logging
import os
import sys
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("LCI_CUSTOM_KERNELS", "0") == "1"
# kernel_research/custom/K5_attention_prefill/v1/kernel.py, PICK.
K5_PREFILL_SPLIT_SIZE = 24576
# (K, N) of the five Qwen3.5-9B projections benchmarked for K3.
_K3_SHAPES = {(4096, 4096), (4096, 10240), (4096, 12288), (4096, 24576), (12288, 4096)}
_K7_SHAPE = (248320, 4096)

_k3 = _k7 = None


def _load():
    global _k3, _k7
    if _k3 is not None:
        return
    # This file is sglang/python/sglang/srt/layers/; kernel_research/ sits beside sglang/.
    research = Path(__file__).resolve().parents[5] / "kernel_research"
    if str(research) not in sys.path:
        sys.path.append(str(research))
    from custom.K3_int4_decode.v2 import kernel as k3
    from custom.K7_lm_head.v1 import kernel as k7

    k3._library("gemv.cu")
    k3._library("marlin.cu")
    _k3, _k7 = k3, k7
    logger.info("LCI custom kernels enabled: K3 v2, K5 v1 split %d, K7 v1",
                K5_PREFILL_SPLIT_SIZE)


def k3_marlin_decode(x, weight, scales, *, size_k, size_n, wtype_id, weight_zp, g_idx,
                     is_k_full, bias):
    """Return the K3 output for a one-row symmetric group-128 product, else None."""
    from sgl_kernel.scalar_type import scalar_types

    if not (ENABLED and x.shape[0] == 1 and (size_k, size_n) in _K3_SHAPES
            and wtype_id == scalar_types.uint4b8.id and is_k_full and bias is None
            and x.dtype == torch.bfloat16 and scales.shape == (size_k // 128, size_n)
            and (weight_zp is None or weight_zp.numel() == 0)
            and (g_idx is None or g_idx.numel() == 0) and x.is_contiguous()):
        return None
    _load()
    return _k3.forward(x, weight, scales)


def k7_lm_head(hidden_states, weight, out=None):
    """Return BF16 logits for one hidden state, else None."""
    if not (ENABLED and hidden_states.shape == (1, 4096) and tuple(weight.shape) == _K7_SHAPE
            and hidden_states.dtype == weight.dtype == torch.bfloat16
            and hidden_states.is_contiguous() and weight.is_contiguous()
            and (out is None or (out.dtype == torch.bfloat16 and out.is_contiguous()))):
        return None
    _load()
    return _k7.forward(hidden_states, weight, out=out)


if ENABLED:
    _load()  # Compile the CUDA sources at startup, not during graph capture.
