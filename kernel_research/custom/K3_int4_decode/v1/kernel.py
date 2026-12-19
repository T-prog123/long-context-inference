from custom.shared.v1 import marlin


def pick(x, packed, scales):
    # One block per 64 columns, with a second K partition for narrow outputs.
    tiles = scales.shape[1] // 64
    return f"marlin-6-grid{2 * tiles if tiles < 128 else tiles}"


def candidates(x, packed, scales):
    _, _, n = marlin.validate(x, packed, scales, decode=True)
    tiles = n // 64
    configs = [(5, 340), (5, tiles // 2), (6, 384), (6, 510),
               (7, 384), (7, 576), (6, tiles), (6, min(2 * tiles, 512)), (6, min(4 * tiles, 512))]
    yield from marlin.candidates(__file__, x, packed, scales, configs, decode=True)
