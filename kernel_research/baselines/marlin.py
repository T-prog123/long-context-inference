"""K1 / K3. Use the same Marlin loader format and reduction flags as SGLang."""

import torch


def prepare(case, *, with_inputs=False):
    from sgl_kernel.scalar_type import scalar_types
    from sglang.kernels.ops.gemm.gptq_marlin import gptq_marlin_gemm
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
    from sglang.test.test_marlin_utils import marlin_quantize

    m, k, n = case["m"], case["k"], case["n"]
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
    qtype = scalar_types.uint4b8
    # SGLang's fixture generates a matching dequantized reference and Marlin
    # permutation. This setup, including CPU packing, stays outside the timer.
    w_ref, packed, scales, groups, perm, _ = marlin_quantize(
        w, qtype, group_size=128, act_order=False
    )
    if packed.shape != (k // 16, 2 * n) or scales.shape != (k // 128, n):
        raise ValueError("Unexpected Marlin layout")
    if packed.dtype != torch.int32 or scales.dtype != x.dtype or groups.numel() or perm.numel():
        raise ValueError("Expected group-128 symmetric W4A16 without activation reordering")
    workspace = marlin_make_workspace(x.device)

    def invoke():
        return gptq_marlin_gemm(
            a=x, c=None, b_q_weight=packed, b_scales=scales, global_scale=None,
            b_zeros=None, g_idx=groups, perm=perm, workspace=workspace, b_q_type=qtype,
            size_m=m, size_n=n, size_k=k, is_k_full=True, use_atomic_add=False,
            use_fp32_reduce=True, is_zp_float=False,
        )

    def reference():
        return x.float() @ w_ref.float()

    if with_inputs:
        return invoke, reference, (x, packed, scales)
    return invoke, reference
