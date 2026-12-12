"""Analytic feature measurements on independently constructed and serialized solids."""

import json
from io import BytesIO

import pytest
from build123d import Axis, Box, Compound, Cylinder, Pos, fillet
from OCP.BRepTools import BRepTools

from competition.cad.geometry import read_brep, single_solid
from competition.cad.metrology import MAX_FEATURES, measure, recesses


def _roundtrip(shape):
    data = BytesIO()
    BRepTools.Write_s(single_solid(shape).wrapped, data)
    solid = read_brep(data.getvalue())
    assert solid is not None
    return solid


@pytest.mark.parametrize(
    ("rotation", "axis", "center"),
    [(Axis.X, "Y", [3, 0, -2]), (Axis.Y, "X", [0, -2, -3]), (Axis.Z, "Z", [2, 3, 0])],
)
def test_off_axis_hole_after_rotation_and_translation(rotation, axis, center):
    plate = Box(40, 30, 10) - Pos(3, -2, 0) * Cylinder(2.25, 16)
    solid = _roundtrip(plate.rotate(rotation, 90).translate((7.5, 320, -6)))
    assert json.loads(json.dumps(measure(solid), allow_nan=False)) == [
        {"axis": axis, "center": center, "diameter": 4.5, "depth": 10, "through": True}
    ]


def test_blind_and_through_in_stock_with_a_raised_boss():
    stock = Box(50, 30, 10) + Pos(0, 0, 7) * Cylinder(4, 6)
    solid = _roundtrip(stock - Pos(12, 2, 0) * Cylinder(2, 18) - Pos(-10, 3, 4) * Cylinder(3, 6))
    assert measure(solid) == [
        {"axis": "Z", "center": [-10, 3, 0.5], "diameter": 6, "depth": 4, "through": False},
        {"axis": "Z", "center": [12, 2, -2.5], "diameter": 4, "depth": 10, "through": True},
    ]


def test_stepped_bore_sections_have_distinct_depths():
    solid = _roundtrip(Cylinder(12, 10) - Cylinder(2, 12) - Pos(0, 0, 5) * Cylinder(4, 6))
    assert measure(solid) == [
        {"axis": "Z", "center": [0, 0, -1.5], "diameter": 4, "depth": 7, "through": None},
        {"axis": "Z", "center": [0, 0, 3.5], "diameter": 8, "depth": 3, "through": None},
    ]


def test_partial_rounds_sealed_voids_and_external_cylinders_are_not_bores():
    plate = Box(40, 30, 10)
    rounded = fillet(plate.edges().filter_by(Axis.Z), 3)
    cut = Pos(19, 0, 0) * Cylinder(3, 12)
    angled = Pos(8, 0, 0) * Cylinder(2, 25, rotation=(15, 0, 0))
    groove = Pos(-9, 0, 4) * (Cylinder(4, 6) - Cylinder(2, 8))
    assert measure(_roundtrip(rounded - cut - angled - groove - Cylinder(1, 5))) == []
    assert measure(_roundtrip(Cylinder(7, 5))) == []


def test_short_post_on_pocket_floor_blocks_bore():
    stock = Box(20, 20, 10) - Pos(0, 0, 3) * Cylinder(4, 8)
    assert measure(_roundtrip(stock + Pos(0, 0, -1) * Cylinder(1, 2))) == []


def test_refuse_excess_bores_without_reporting_partial_counts():
    cutters = [Pos(4 * i, 0, 0) * Cylinder(1, 6) for i in range(MAX_FEATURES + 1)]
    blank = Pos(2 * MAX_FEATURES, 0, 0) * Box(4 * len(cutters), 8, 4)
    solid = _roundtrip(blank.cut(*cutters))
    with pytest.raises(ValueError, match="Too many cylindrical sections"):
        measure(solid)


@pytest.mark.parametrize(
    ("rotation", "axis", "center", "size"),
    [(Axis.X, "Y", [3, -3, -2], [6, 4, 10]), (Axis.Y, "X", [3, -2, -3], [4, 10, 6])],
)
def test_rectangular_pocket(rotation, axis, center, size):
    pocket = Box(30, 40, 10) - Pos(3, -2, 4) * Box(6, 10, 6)
    solid = _roundtrip(pocket.rotate(rotation, 90).translate((40, 7, -6)))
    assert recesses(solid) == [{"axis": axis, "center": center, "size": size}]


def test_count_window_once_and_exclude_boss_open_notch_and_intersected_pocket():
    stock = Box(50, 40, 10) + Pos(-12, 0, 6) * Box(5, 6, 6)
    stock -= Pos(24, 0, 0) * Box(6, 9, 16)
    stock -= Pos(12, 0, 4) * Box(8, 8, 6)
    stock -= Pos(12, 0, 0) * Cylinder(1, 14)
    solid = _roundtrip(stock - Pos(-2, 1, 0) * Box(4, 14, 18))
    assert recesses(solid) == [{"axis": "Z", "center": [-2, 1, -2], "size": [4, 14, 10]}]


@pytest.mark.parametrize("detect", [measure, recesses])
def test_reject_compound(detect):
    pair = Compound(children=[Box(6, 4, 5), Pos(10, 0, 0) * Cylinder(2, 6)])
    with pytest.raises(ValueError, match="one validated Solid"):
        detect(pair)
