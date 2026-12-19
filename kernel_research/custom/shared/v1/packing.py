"""64-column BA projections using the original 16 x 64 Marlin packing."""
import triton
import triton.language as tl


@triton.jit
def _weights(W, S, col, k):
    # One packed word covers a pair of columns eight apart and four K rows.
    word = (k // 16) * 128 + (col % 8) * 16 + (k % 8 // 2) * 4 + col // 16
    nibble = (k % 2) * 4 + (col % 16 // 8) * 2 + k % 16 // 8
    code = (tl.load(W + word) >> (4 * nibble)) & 15
    scale = tl.load(S + (k // 128) * 64 + col % 8 * 8 + col // 8)
    return ((code - 8).to(tl.float32) * scale).to(tl.bfloat16)
