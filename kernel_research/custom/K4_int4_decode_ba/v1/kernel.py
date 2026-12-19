import triton
import triton.language as tl

from custom.shared.v1.packing import _weights
from custom.shared.v1 import marlin

PICK = "narrow-gemv-w8"
CONFIGS = [(6, 4), (6, 8), (6, 16), (6, 32)]


@triton.jit
def _gemv(X, W, S, Out):
    col = tl.program_id(0)
    k = tl.arange(0, 4096)
    weights = _weights(W, S, col, k)
    x = tl.load(X + k)
    tl.store(Out + col, tl.sum(x.to(tl.float32) * weights.to(tl.float32), 0))


def candidates(x, packed, scales):
    marlin.validate(x, packed, scales, decode=True, ba=True)
    out = x.new_empty(1, 64)
    for warps in (4, 8, 16):
        def invoke(warps=warps):
            _gemv[(64,)](x, packed, scales, out, num_warps=warps)
            return out
        yield f"narrow-gemv-w{warps}", invoke

    yield from marlin.candidates(__file__, x, packed, scales, CONFIGS, decode=True)
