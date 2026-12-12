import pytest

from competition.cad.inspection import inspect_spec


def bore(x=0, y=0, axis="Z", diameter=4, through=True):
    return {"axis": axis, "diameter": diameter, "center": [x, y, 0], "through": through, "depth": 8}


def statuses(spec, **metrics):
    return {row["feature"]: row["status"] for row in inspect_spec(spec, metrics)}


@pytest.mark.parametrize(
    "spec",
    [
        "An 80x45x8 mm plate.",
        "80 x 45 x 8 mm",
        "Start with a rectangular plate 80 mm along X, 45 mm along Y and 8 mm thick along Z.",
        "Make a block 80 mm by 45 mm by 8 mm.",
        "Overall dimensions 80 × 45 × 8 mm.",
        "Blank: 80 X × 45 Y × 8 Z (mm).",
        "Envelope Y=45 mm, X=80 mm, Z=8 mm.",
        "Rectangular stock, X 80 mm × Y 45 mm × Z 8 mm.",
        "Make a plate 80 mm along X, 45 mm along Y and 8 mm thick along Z. Round the corners.",
    ],
)
def test_envelope(spec):
    assert inspect_spec(spec, {"bbox": [80, 45.01, 8.012]}) == [
        {"feature": "Envelope X", "status": "match", "detail": "Expected 80 mm, measured 80 mm."},
        {"feature": "Envelope Y", "status": "match", "detail": "Expected 45 mm, measured 45.01 mm."},
        {"feature": "Envelope Z", "status": "mismatch", "detail": "Expected 8 mm, measured 8.012 mm."},
    ]


@pytest.mark.parametrize(
    "spec",
    [
        "A 10 x 20 x 5 mm pocket in a plate.",
        "Outer dimensions 50 x 25 x 8 mm or 45 x 25 x 8 mm.",
        "Dimensions X=40 X=45 Y=25 Z=8.",
        "Box center X=40 Y=25 Z=8.",
        "Plate 8 x 25 x 40 mm (Z x Y x X).",
        "Create a round Ø22 mm section, extend it 12 mm along Z and bore the centre through to 5 mm.",
        "Drill 2 x 3 holes.",
        "Diameter 3/4 through holes.",
        "Drill a 4 mm hole in the foot, then 2 more in the upright.",
        "Drill 2 pairs of 4 mm through holes.",
        "Plate 40 x 25 x 8. Raise a boss on top.",
        "40 x 25 x 8 mm base with three fins on top.",
        "Plate 40 x 25 x 8 mm. Drill 0.5 inch holes.",
        'Plate 40 x 25 x 8 mm, with two 1/8" holes.',
        "Plate 40cm x 25cm x 8cm. Drill two Ø4 mm holes.",
        "Plate 4 x 5 x 6 in. Drill two Ø4 mm holes.",
        "Plate 40 x 25 x 8 x 4.",
        "Drill two to four holes.",
        "Drill two Ø4 mm through holes per side.",
        "Drill a row of three holes on each face.",
        "Drill two Ø4 holes and two Ø6 holes.",
        "Countersink the four Ø4 holes to Ø8.",
        "Drill 2 through holes of diameter 4. Counterbore each to diameter 8.",
        "Cut two half-holes on the edge.",
        "Drill a pair of holes at 30 degrees to Z.",
        "A plate with a smooth finish.",
        "3" * 4096 + " holes",
    ],
)
def test_no_unsupported_claims(spec):
    rows = inspect_spec(spec, {"bbox": [40, 25, 8], "bores": [bore()]})
    assert [row["status"] for row in rows] == ["unknown"]


@pytest.mark.parametrize(
    "spec",
    [
        "Drill two Z-through holes of diameter 4 mm, centred across X with 16 mm between neighbours.",
        "Drill 2 Ø4 mm holes through Z on a 16 mm X pitch.",
        "Holes: 2 × Ø4 mm thru Z, X pitch 16 mm.",
        "Make a pair of 4 mm diameter through holes along Z, 16 mm apart along X.",
    ],
)
def test_pair(spec):
    assert statuses(spec, bores=[bore(8), bore(-8)]) == {
        "Bore count": "match",
        "Bore axis": "match",
        "Bore diameter": "match",
        "Through bores": "match",
        "Bore pitch": "match",
    }


def test_positions_are_relative_and_spacing_uses_every_interval():
    rows = inspect_spec(
        "Drill 3 Z-through holes Ø4, spaced 16 mm apart along X.",
        {"bores": [bore(20), bore(-12), bore(5, diameter=3.5, through=False)]},
    )
    assert rows[2:] == [
        {"feature": "Bore diameter", "status": "mismatch", "detail": "Expected 4 mm, measured 3.5, 4 mm."},
        {"feature": "Through bores", "status": "mismatch", "detail": "Expected 3 through, measured 2."},
        {"feature": "Bore pitch", "status": "mismatch", "detail": "Expected 16 mm along X, measured 15, 17 mm."},
    ]


def test_groups_do_not_confuse_row_and_drill_axes():
    spec = (
        "In the foot, drill 2 Z-through holes of diameter 4 mm at Y=20, centered across X with 20 mm between neighbors. "
        "In the upright, drill 2 Y-through holes of diameter 4 mm at Z=29, X pitch 14 mm."
    )
    rows = inspect_spec(spec, {"bores": [bore(-10), bore(10), bore(-6, axis="Y"), bore(6, axis="Y")]})
    assert [(row["feature"], row["detail"]) for row in rows if row["status"] == "mismatch"] == [
        ("Y bore pitch", "Expected 14 mm along X, measured 12 mm.")
    ]


def test_bore_axis_count_and_unresolved_ends():
    spec = "Drill two through holes Ø4 mm parallel to Z."
    assert statuses(spec, bores=[bore(axis="X"), bore(axis="X")])["Bore axis"] == "mismatch"
    assert inspect_spec(spec, {"bores": []}) == [
        {"feature": "Bore count", "status": "mismatch", "detail": "Expected 2, measured 0."}
    ]
    assert statuses(spec, bores=[bore(-6, through=None), bore(6)])["Through bores"] == "unknown"
    assert list(statuses(spec).values()) == ["unknown"]


def test_offset_requires_explicit_datum_and_unambiguous_measurements():
    metrics = {"recesses": [{"axis": "Z", "center": [3, -4, 2], "size": [11, 5, 4]}]}
    cut = "Mill a rectangular pocket centered at X=3 and Y=-5 mm"
    assert list(statuses(cut, **metrics).values()) == ["unknown"]
    relative = cut + " relative to the block center."
    assert statuses(relative, **metrics) == {"Recess X offset": "match", "Recess Y offset": "mismatch"}
    assert list(statuses(relative, recesses=metrics["recesses"] * 2).values()) == ["unknown"]
    assert list(statuses(relative).values()) == ["unknown"]


def test_independent_constraints_are_not_assigned_to_other_features():
    spec = "Plate 50 x 25 x 8 with two Ø4 holes. Fillet the exterior edges."
    assert statuses(spec, bbox=[50, 25, 8], bores=[bore(-12), bore(12)]) == {
        "Envelope X": "match",
        "Envelope Y": "match",
        "Envelope Z": "match",
        "Bore count": "match",
        "Bore diameter": "match",
    }
    assert statuses(spec + " Counterbore the holes.", bbox=[50, 25, 8], bores=[bore()]) == {
        "Envelope X": "match",
        "Envelope Y": "match",
        "Envelope Z": "match",
        "Bores": "unknown",
    }


def test_pair_pitch_only_uses_coordinates_perpendicular_to_drilling():
    spec = "Drill two holes Ø4 mm, spaced 10 mm apart. <unrelated markup>"
    rows = inspect_spec(spec, {"bores": [bore(2, -5, axis="X"), bore(8, 5, axis="X")]})
    assert rows[-1] == {"feature": "Bore pitch", "status": "match", "detail": "Expected 10 mm, measured 10 mm."}
    assert "markup" not in str(rows)


def test_row_axis_is_not_a_drill_direction():
    spec = "Drill two holes on the X axis, 14 mm apart."
    assert statuses(spec, bores=[bore(-7), bore(7)]) == {"Bore count": "match", "Bore pitch": "match"}
