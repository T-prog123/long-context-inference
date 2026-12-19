import triton
import triton.language as tl
import torch

from custom.shared.v1.packing import _weights
from custom.shared.v1 import marlin

CONFIGS = [(2, 256), (2, 320), (3, 128), (3, 160), (4, 256), (4, 160)]


@triton.jit
def _unpack(W, S, Out):
    col = tl.program_id(0) // 4
    k = tl.program_id(0) % 4 * 1024 + tl.arange(0, 1024)
    tl.store(Out + col * 4096 + k, _weights(W, S, col, k))


def pick(x, packed, scales):
    return "marlin-4-grid160" if len(x) <= 1792 else "marlin-4-grid256"


def candidates(x, packed, scales):
    marlin.validate(x, packed, scales, ba=True)
    w = x.new_empty(64, 4096)

    def invoke():
        _unpack[(256,)](packed, scales, w)
        return torch.mm(x, w.T)
    yield "unpack-and-mm", invoke

    yield from marlin.candidates(__file__, x, packed, scales, CONFIGS)
