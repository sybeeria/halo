"""Independent dimensional and occupancy checks for the supplementary L1 solids."""

from math import cos, pi, sin, sqrt

import pytest

from competition.cad.geometry import build_reference
from competition.eval.physical import build_row, excluded, profiles


def quarter_integral(f):
    steps = 256
    dt = pi / (2 * steps)
    return dt * sum(f((i + 0.5) * dt) for i in range(steps))


# The area removed by a planar inset d is perimeter*d - pi*d² until the first cusp.
perimeter = 4 * quarter_integral(lambda t: sqrt((40 * sin(t)) ** 2 + (25 * cos(t)) ** 2))
ellipse_chamfer = perimeter * 0.8**2 / 2 - pi * 0.8**3 / 3
# Perpendicular bores intersect in rectangular slices at x = 5 sin(t).
cross_bore = 8 * quarter_integral(lambda t: sqrt(225 - 25 * sin(t) ** 2) * 25 * cos(t) ** 2)
cap = pi * 0.5**2 * (30.5 - 0.5 / 3)
hole_chamfer = pi * (5 * 0.8**2 + 0.8**3 / 3)

# Dimensions, analytical volume, points in material and points in void.
cases = {
    "L1_14": ((50, 50, 60), pi * 625 * (20 + 40 / 3), [(24, 0, 19), (12, 0, 40)], [(13, 0, 40)]),
    "L1_52": (
        (120, 50, 6),
        6 * (6000 - (4 - pi) * 16 - 62 * 18 - 81 * pi),
        [(41, 0, 3), (58, 23, 3)],
        [(39, 0, 3), (59, 24, 3)],
    ),
    "L1_25": ((40, 40, 40), pi * (375 * 30 + 300 * 10), [(6, 0, 29)], [(6, 0, 31), (4, 0, 5)]),
    "L1_54": ((50, 50, 48), 4 * pi * 24**3 / 3, [(8, 0, 23)], [(6, 0, 0), (8, 0, 24)]),
    "L1_16": ((120, 40, 10), 10 * (4800 - 50 * pi), [(0, 0, 5)], [(-40, 0, 5), (40, 0, 5)]),
    "L1_53": (
        (80, 50, 25),
        25 * pi * (1000 - 64) - ellipse_chamfer,
        [(39.6, 0, 24), (-10, 0, 24), (18.2, 0, 24.9)],
        [(39.6, 0, 24.9), (10, 0, 12)],
    ),
    "L1_30": ((30, 30, 60), pi * 225 * 60 - cross_bore, [(10, 0, 30)], [(0, 10, 30)]),
    "L1_28": ((60, 60, 60), 60**3 - 4 * pi * 30.5**3 / 3 + 6 * cap, [(29.9, 7, 0)], [(29.9, 0, 0)]),
    "L1_36": ((80, 80, 20), 20 * pi * 1200, [(-15, 0, 10)], [(25, 0, 10)]),
    "L1_60": (
        (100, 100, 12),
        12 * pi * (2500 - 4 * 25) - 4 * hole_chamfer,
        [(40.4, 0, 11), (0, 0, 6)],
        [(40.4, 0, 11.9), (-35, 0, 1), (0, -35, 1), (0, 35, 1), (35, 0, 1)],
    ),
    "L1_29": ((60, 60, 30), 14000 * pi, [(29, 0, 5), (19, 0, 15), (9, 0, 25)], [(21, 0, 15), (11, 0, 25)]),
}


def test_l1_selection():
    assert profiles.keys() == cases.keys()
    assert excluded.keys() == {"L1_33", "L1_57", "L1_20"}


@pytest.mark.parametrize("source_id", cases)
def test_l1_reference(source_id):
    dimensions, volume, material, void = cases[source_id]
    row = build_row({"source_id": source_id})
    assert row["ref_stats"]["bbox"] == pytest.approx(dimensions, rel=0, abs=1e-6)
    assert row["ref_stats"]["volume"] == pytest.approx(volume, rel=1e-6)
    solid = build_reference(row["reference_code"])
    for point in material:
        assert solid.is_inside(point), point
    for point in void:
        assert not solid.is_inside(point), point
