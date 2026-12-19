from custom.shared.v1 import marlin

PICK = "marlin-0-grid170"


def candidates(x, packed, scales):
    m, _, n = marlin.validate(x, packed, scales)
    tiles = ((m + 63) // 64) * (n // 256)
    configs = [(0, 170), (0, tiles), (1, 340), (1, 2 * tiles)]
    yield from marlin.candidates(__file__, x, packed, scales, configs)
