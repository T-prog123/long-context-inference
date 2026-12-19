"""K7. BF16 vocabulary projection via the traced PyTorch matmul path."""

import torch


def reference_mm(x, weight, rows=8192):
    # Avoid an additional 3.8 GiB FP32 allocation for the whole vocabulary.
    lhs = x.float()
    return torch.cat([lhs @ part.float().T for part in weight.split(rows)], dim=1)


def prepare(case, *, with_inputs=False):
    x = torch.randn(case["m"], case["k"], device="cuda", dtype=torch.bfloat16)
    w = torch.randn(case["n"], case["k"], device="cuda", dtype=torch.bfloat16)

    def invoke():
        # Keep the transposed view: the original RHS strides are (1, 4096).
        return torch.matmul(x, w.T)

    def reference():
        return reference_mm(x, w)

    if with_inputs:
        return invoke, reference, (x, w)
    return invoke, reference
