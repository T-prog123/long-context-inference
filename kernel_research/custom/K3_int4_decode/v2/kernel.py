"""K3 v2: a dedicated INT4 GEMV over the stock Marlin layout, see gemv.cu."""
import ctypes
from pathlib import Path

import torch

from custom.K3_int4_decode.v1 import kernel as v1
from custom.shared.v1.build import library
from custom.shared.v1.marlin import TILES, validate

# (warps per block, groups per warp). K / 128 / warps / groups blocks split K.
CONFIGS = [(2, 1), (4, 1), (8, 1), (16, 1), (2, 2), (4, 2), (8, 2), (16, 2),
           (4, 3), (8, 3), (4, 4), (8, 4)]


def pick(x, packed, scales):
    # The GEMV only beats v1 Marlin on the 4096 x 4096 output projections.
    # The other shapes tie within 1% after a clean-L2 sweep, so keep v1 there.
    if x.shape[1] == scales.shape[1] == 4096:
        return "gemv-w16-g2"
    return v1.pick(x, packed, scales)


def candidates(x, packed, scales):
    _, k, n = validate(x, packed, scales, decode=True)
    launch = library(Path(__file__).with_name("gemv.cu")).launch
    launch.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 7
    out = x.new_empty(1, n)
    for warps, groups in CONFIGS:
        if k % (128 * warps * groups):
            continue
        splits = k // (128 * warps * groups)
        partial = torch.empty(max(splits, 1) * n, device=x.device, dtype=torch.float32)
        counters = torch.zeros(n // 64, device=x.device, dtype=torch.int32)

        def invoke(warps=warps, groups=groups, splits=splits, partial=partial, counters=counters):
            error = launch(warps, groups, splits, n, k, x.data_ptr(), packed.data_ptr(),
                           scales.data_ptr(), out.data_ptr(), partial.data_ptr(),
                           counters.data_ptr(), torch.cuda.current_stream().cuda_stream)
            if error:
                raise RuntimeError(f"CUDA launch failed with code {error}")
            return out
        yield f"gemv-w{warps}-g{groups}", invoke
    yield from v1.candidates(x, packed, scales)


_buffers = {}


def _buffer(key, make):
    if key not in _buffers:
        _buffers[key] = make()
    return _buffers[key]


def forward(x, packed, scales):
    """Single-token product with Marlin-packed weights, using the v2 pick for this shape.

    Workspaces are cached per shape and reused by every layer of that shape. Calls must
    therefore run in order on one stream, as SGLang's decode projections do.
    """
    _, k, n = validate(x, packed, scales, decode=True)
    name = pick(x, packed, scales)
    stream = torch.cuda.current_stream().cuda_stream
    out = x.new_empty(1, n)
    if name.startswith("gemv"):
        warps, groups = (int(p[1:]) for p in name.split("-")[1:])
        splits = k // (128 * warps * groups)
        partial = _buffer(("partial", k, n, splits), lambda: torch.empty(
            splits * n, device=x.device, dtype=torch.float32))
        counters = _buffer(("counters", n), lambda: torch.zeros(
            n // 64, device=x.device, dtype=torch.int32))
        launch = _library("gemv.cu")
        error = launch(warps, groups, splits, n, k, x.data_ptr(), packed.data_ptr(),
                       scales.data_ptr(), out.data_ptr(), partial.data_ptr(),
                       counters.data_ptr(), stream)
    else:
        variant, grid = (int(p.removeprefix("grid")) for p in name.split("-")[1:])
        tile_m, tile_n = TILES[variant]
        tiles = n // tile_n
        slots = 1 if grid == tiles else min(grid, tiles)
        # Marlin leaves its locks at zero after each call, ready for reuse.
        locks = _buffer(("locks", variant, grid, n), lambda: torch.zeros(
            slots, device=x.device, dtype=torch.int32))
        tmp = _buffer(("tmp", variant, grid, n), lambda: torch.empty(
            slots, tile_m, tile_n, device=x.device, dtype=torch.float32))
        launch = _library("marlin.cu")
        error = launch(variant, grid, 1, n, k, x.data_ptr(), packed.data_ptr(),
                       scales.data_ptr(), out.data_ptr(), tmp.data_ptr(), locks.data_ptr(), stream)
    if error:
        raise RuntimeError(f"K3 {name} launch failed with CUDA error {error}")
    return out


def _library(source):
    if source == "gemv.cu":
        lib = library(Path(__file__).with_name("gemv.cu")).launch
        lib.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 7
    else:
        lib = library(Path(v1.__file__).with_name("marlin.cu")).launch
        lib.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 7
    return lib
