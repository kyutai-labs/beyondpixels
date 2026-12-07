"""Canonical soccar arena geometry: the boost pad layout.

Pad positions, amounts, radii and respawn delays are Rocket League's documented values (game
knowledge: a 4-second clip cannot reveal a pad layout). The respawn delays matter as much as the
positions: without them a car parked on a pad refills forever (OBSERVATIONS.md #14).
"""

from __future__ import annotations

#: The six big pads: full boost, in the corners and at midfield against the side walls.
BIG_PADS: tuple[tuple[float, float], ...] = (
    (3072.0, 4096.0),
    (-3072.0, 4096.0),
    (3072.0, -4096.0),
    (-3072.0, -4096.0),
    (3584.0, 0.0),
    (-3584.0, 0.0),
)

#: The 28 small pads: a partial top-up each, and the reason a real player is rarely on empty.
SMALL_PADS: tuple[tuple[float, float], ...] = (
    (0.0, -4240.0),
    (-1792.0, -4184.0),
    (1792.0, -4184.0),
    (-940.0, -3308.0),
    (940.0, -3308.0),
    (0.0, -2816.0),
    (-3584.0, -2484.0),
    (3584.0, -2484.0),
    (-1788.0, -2300.0),
    (1788.0, -2300.0),
    (-2048.0, -1036.0),
    (0.0, -1024.0),
    (2048.0, -1036.0),
    (-1024.0, 0.0),
    (1024.0, 0.0),
    (-2048.0, 1036.0),
    (0.0, 1024.0),
    (2048.0, 1036.0),
    (-1788.0, 2300.0),
    (1788.0, 2300.0),
    (-3584.0, 2484.0),
    (3584.0, 2484.0),
    (0.0, 2816.0),
    (-940.0, 3308.0),
    (940.0, 3308.0),
    (-1792.0, 4184.0),
    (1792.0, 4184.0),
    (0.0, 4240.0),
)

BIG_PAD_RADIUS = 160.0
SMALL_PAD_RADIUS = 80.0
#: A big pad fills the tank; a small pad gives 12 of 100.
BIG_PAD_BOOST = 1.00
SMALL_PAD_BOOST = 0.12
#: Rocket League's pad respawn delays.
BIG_PAD_RESPAWN_S = 10.0
SMALL_PAD_RESPAWN_S = 4.0

#: `(x, y, radius, amount, respawn_s)` for every pad, which is all the pickup rule needs.
PADS: tuple[tuple[float, float, float, float, float], ...] = tuple(
    [(x, y, BIG_PAD_RADIUS, BIG_PAD_BOOST, BIG_PAD_RESPAWN_S) for x, y in BIG_PADS]
    + [(x, y, SMALL_PAD_RADIUS, SMALL_PAD_BOOST, SMALL_PAD_RESPAWN_S) for x, y in SMALL_PADS]
)

#: Pads bucketed into a coarse grid, so a pickup check looks at the two or three pads that could
#: possibly be in range instead of all 34. The pads never move, so this is built once at import.
#: Cheap but worth it: the naive 34-pads-by-4-cars scan was 10% of total simulation time.
_CELL = 512.0
_PAD_GRID: dict[tuple[int, int], list[int]] = {}
for _i, (_x, _y, _r, _amount, _respawn) in enumerate(PADS):
    # A pad belongs to every cell its radius overlaps, so one lookup per car is enough.
    for _cx in range(int((_x - _r) // _CELL), int((_x + _r) // _CELL) + 1):
        for _cy in range(int((_y - _r) // _CELL), int((_y + _r) // _CELL) + 1):
            _PAD_GRID.setdefault((_cx, _cy), []).append(_i)


def pads_near(x: float, y: float) -> list[int]:
    """Indices into `PADS` of the pads that could contain this point. Empty almost everywhere."""
    return _PAD_GRID.get((int(x // _CELL), int(y // _CELL)), ())


assert len(BIG_PADS) == 6, "soccar has exactly six big pads"
assert len(SMALL_PADS) == 28, "soccar has exactly 28 small pads"
assert len(set(BIG_PADS) & set(SMALL_PADS)) == 0, "a pad cannot be both big and small"
