"""Validation and launch support for the v1 Marlin specializations."""
import ctypes
from pathlib import Path

import torch

from .build import library


# (M, N) tile sizes for the CUDA CONFIG IDs. Small-M reductions still
# reserve a 16-row temporary tile even when computing a single vector.
TILES = {0: (64, 256), 1: (64, 128), 2: (64, 64), 3: (64, 64),
         4: (32, 64), 5: (16, 128), 6: (16, 64), 7: (16, 128)}


def validate(x, packed, scales, *, decode=False, ba=False):
    """Infer M, K, N from the tensors and check all Marlin tile constraints."""
    if x.ndim != 2 or scales.ndim != 2:
        raise ValueError("Expected 2D activations and scales")
    m, k = x.shape
    n = scales.shape[1]
    if (m < 1 or (decode and m != 1) or k < 128 or k % 128
            or (ba and (k, n) != (4096, 64))
            or (not ba and (n < 256 or n % 256))
            or packed.shape != (k // 16, 2 * n) or scales.shape != (k // 128, n)
            or x.dtype != torch.bfloat16 or packed.dtype != torch.int32
            or scales.dtype != x.dtype
            or not all(t.is_contiguous() and t.device == torch.device("cuda", torch.cuda.current_device())
                       for t in (x, packed, scales))):
        raise ValueError(f"Invalid symmetric group-128 Marlin shapes or layout: {m=}, {k=}, {n=}")
    return m, k, n


def candidates(source, x, packed, scales, configs, *, decode=False):
    m, k = x.shape
    n = scales.shape[1]
    # The prefill templates process whole tiles. Pad any partial tile
    # inside the timed call and return only the logical output rows.
    rows = m if decode else ((m + 63) // 64) * 64
    launch = library(Path(source).with_name("marlin.cu")).launch
    launch.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 7
    out = x.new_empty(rows, n)
    for variant, grid in dict.fromkeys(configs):
        # The Marlin reduction indexes by block or output tile, whichever
        # count is smaller. One block per tile needs no partial reductions.
        tile_m, tile_n = TILES[variant]
        tiles = ((rows + tile_m - 1) // tile_m) * (n // tile_n)
        slots = 1 if grid == tiles else min(grid, tiles)
        locks = x.new_zeros(slots, dtype=torch.int32)
        tmp = x.new_empty(slots, tile_m, tile_n, dtype=torch.float32)

        def invoke(variant=variant, grid=grid, locks=locks, tmp=tmp):
            a = x if rows == m else torch.nn.functional.pad(x, (0, 0, 0, rows - m))
            error = launch(variant, grid, rows, n, k, a.data_ptr(), packed.data_ptr(),
                           scales.data_ptr(), out.data_ptr(), tmp.data_ptr(),
                           locks.data_ptr(), torch.cuda.current_stream().cuda_stream)
            if error:
                raise RuntimeError(f"CUDA launch failed with code {error}")
            return out[:m]
        yield f"marlin-{variant}-grid{grid}", invoke
