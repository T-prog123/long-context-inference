"""One program computes a small group of vocabulary logits."""
import torch
import triton
import triton.language as tl


PICK = "head-1x4096-w4"


@triton.jit
def _head(X, W, Y, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, WIDTH)
    acc = tl.full((ROWS, WIDTH), 0.0, tl.float32)
    for i in tl.static_range(4096 // WIDTH):
        k = cols + i * WIDTH
        x = tl.load(X + k)
        w = tl.load(W + rows[:, None] * 4096 + k[None, :], eviction_policy="evict_first")
        acc += x[None, :].to(tl.float32) * w.to(tl.float32)
    tl.store(Y + rows, tl.sum(acc, axis=1))


def candidates(x, w):
    assert x.shape == (1, 4096) and w.shape == (248320, 4096)
    y = torch.empty((1, len(w)), device=x.device, dtype=x.dtype)
    for rows, width, warps in [(1, 4096, 4), (1, 1024, 4), (2, 1024, 4),
                               (4, 512, 4), (4, 1024, 8), (8, 512, 8)]:
        def invoke(rows=rows, width=width, warps=warps):
            _head[(len(w) // rows,)](x, w, y, rows, width, num_warps=warps)
            return y
        yield f"head-{rows}x{width}-w{warps}", invoke
