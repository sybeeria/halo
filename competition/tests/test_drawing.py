import pytest

from competition.cad.drawing import additional_checks
from competition.cad.inspection import inspect_spec


def row(feature, expected, measured, status="match"):
    return {"feature": feature, "status": status, "detail": f"Expected {expected}, measured {measured}."}


@pytest.mark.parametrize(
    "spec",
    [
        "For the shim use a rectangular plate, thickness 3.75 mm with 20 mm in Y and 51.5 mm in X.",
        "Use 3.75 mm plate stock, cut to 51.5 mm along X by 20 mm along Y.",
        "For a spacer use a 3.75 mm thick blank, 51.5 mm long in X, 20 mm wide in Y.",
    ],
)
def test_separate_thickness_and_labelled_dimensions(spec):
    result = additional_checks(spec, {"bbox": [51.49, 20, 3.77]})
    assert sorted(result, key=lambda r: r["feature"]) == [
        row("Envelope X", "51.5 mm", "51.49 mm"),
        row("Envelope Y", "20 mm", "20 mm"),
        row("Envelope Z", "3.75 mm", "3.77 mm", "mismatch"),
    ]


@pytest.mark.parametrize(
    "change",
    [
        "Now face off 1 mm from the bottom.",
        "Machine to 4 mm thick.",
        "Build a rib across the top.",
        "Add an external pad.",
        "Use a second plate 15 mm by 13 mm by 5 mm.",
        "Rotate 30 degrees about X.",
        "Or leave it oversize.",
        "One inch wide slot.",
        "Shift the right edge inwards 1 mm.",
    ],
)
def test_ambiguous_or_superseded_stock(change):
    assert (
        additional_checks("Plate, 7 mm thick with 45 mm in X and 19 mm in Y. " + change, {"bbox": [13, 15, 1]}) == []
    )


def test_lateral_window_and_blind_cut_have_independent_span_and_offsets():
    spec = "Pierce a centred rectangular window through Y, 6.25 mm along X by 10 mm along Z."
    cut = {"axis": "Y", "center": [1.5, -1, 0], "size": [10, 8, 6.25]}
    metrics = {"bbox": [30, 10, 16], "recesses": [cut]}
    assert additional_checks(spec, metrics) == [
        row("Recess axis", "Y", "Y"),
        row("Recess X size", "6.25 mm", "10 mm", "mismatch"),
        row("Recess Z size", "10 mm", "6.25 mm", "mismatch"),
        row("Through recess span", "10 mm", "8 mm", "mismatch"),
        row("Recess X offset", "0 mm", "1.5 mm", "mismatch"),
        row("Recess Z offset", "0 mm", "0 mm"),
    ]
    cut["axis"] = "Z"
    assert additional_checks(spec, metrics) == [row("Recess axis", "Y", "Z", "mismatch")]


@pytest.mark.parametrize(
    "spec",
    [
        "Rectangular pocket centered at (8, 6), 7 mm X × 4.5 mm Y, depth 2.25 mm.",
        "Rectangular pocket 7 mm X × 4.5 mm Y centered at (8, 6), depth 2.25 mm.",
    ],
)
def test_no_offset_assumption_when_datum_is_unspecified(spec):
    cut = {"axis": "Z", "center": [-3, 1, 0], "size": [7, 4.5, 2]}
    assert additional_checks(spec, {"recesses": [cut]}) == [
        row("Recess axis", "Z", "Z"),
        row("Recess X size", "7 mm", "7 mm"),
        row("Recess Y size", "4.5 mm", "4.5 mm"),
        row("Recess depth", "2.25 mm", "2 mm", "mismatch"),
    ]
    assert additional_checks(spec, {"recesses": [cut, cut]}) == []


def bore(x, y):
    return {"axis": "Z", "center": [x, y, 0], "diameter": 3.75, "depth": 12, "through": True}


def test_margins_use_extremes_and_pitch_uses_every_interval():
    spec = (
        "Drill two rows of three Ø3.75 mm holes through along Z, X pitch 11.5 mm. "
        "Keep the outer centers 5 mm in from both adjacent edges."
    )
    holes = [bore(x, y) for y in (4, -4) for x in (12, 0, -11)]
    measurements = {"bbox": [34, 18, 12], "bores": holes}
    assert additional_checks(spec, measurements) == [
        row("Bore count", 6, 6),
        row("Bore diameter", "3.75 mm", "3.75 mm"),
        row("Through bores", 6, 6),
        row("Bore axis", "Z", "Z"),
        row("Bore X margin", "5 mm", "5, 6 mm", "mismatch"),
        row("Bore X pitch", "11.5 mm", "11, 12 mm", "mismatch"),
        row("Bore Y margin", "5 mm", "5 mm"),
    ]
    holes.pop()
    assert additional_checks(spec, measurements) == [row("Bore count", 6, 5, "mismatch")]


def test_drilling_checks_are_complementary():
    spec = "A pair of Ø3.75 mm holes through Z, 12 mm apart along X."
    metrics = {"bores": [bore(-6, 0), bore(6, 0)]}
    assert [r["feature"] for r in inspect_spec(spec, metrics)] == [
        "Bore count",
        "Bore axis",
        "Bore diameter",
        "Through bores",
        "Bore pitch",
    ]
    assert additional_checks(spec, metrics) == []
    assert additional_checks("Cut a pair 12 mm apart along X. Use a 4 mm drill through Z.", metrics) == [
        row("Bore count", 2, 2),
        row("Bore diameter", "4 mm", "3.75 mm", "mismatch"),
        row("Through bores", 2, 2),
        row("Bore axis", "Z", "Z"),
        row("Bore pitch", "12 mm", "12 mm"),
    ]


@pytest.mark.parametrize(
    "spec",
    [
        "Drill two rows of 3 holes.",
        "Drill two rows of 3.75 mm holes.",
        "A rectangular pocket centered at 12 mm along X and 3 mm along Y.",
        "Place a rectangular cut in the blank, then machine to 4 mm thick.",
        "Drill 2 rows of 3 Ø3 mm holes per side.",
        "Drill two rows of three Ø4 holes, then counterbore.",
        "Drill a pair of Ø5 holes and one Ø3 hole.",
        "Drill two rows of three Ø4 holes, plus a locating hole.",
        "Plate 80 X by 55 Y by 7 Z mm.",
        "Two alternative blanks, each 5 mm thick, 44 mm along X and 20 mm along X.",
        "An opening, 15 mm along X and 24 mm along Y, with rounded ends.",
        "X" * 4097,
    ],
)
def test_no_new_claims(spec):
    metrics = {
        "bbox": [80, 55, 7],
        "bores": [bore(-3, 0)],
        "recesses": [{"axis": "Y", "size": [7, 8, 9], "center": [0, 0, 0]}],
    }
    assert additional_checks(spec, metrics) == []


def test_normal_side_and_signed_offsets_require_datum():
    spec = (
        "Make a top pocket with square corners, 8 mm X × 6 mm Y × 3 mm deep, "
        "center offsets X: -1.25 mm and Y: +2.5 mm from the plate center."
    )
    metrics = {"bbox": [40, 22, 9], "recesses": [{"axis": "Z", "center": [-1.25, -2.5, -3], "size": [8, 6, 3]}]}
    assert additional_checks(spec, metrics) == [
        row("Recess axis", "Z", "Z"),
        row("Recess X size", "8 mm", "8 mm"),
        row("Recess Y size", "6 mm", "6 mm"),
        row("Recess depth", "3 mm", "3 mm"),
        row("Recess gap to +Z face", "0 mm", "6 mm", "mismatch"),
        row("Recess X offset", "-1.25 mm", "-1.25 mm"),
        row("Recess Y offset", "2.5 mm", "-2.5 mm", "mismatch"),
    ]
    assert [r["feature"] for r in additional_checks(spec.replace("plate center", "datum B"), metrics)] == [
        "Recess axis",
        "Recess X size",
        "Recess Y size",
        "Recess depth",
        "Recess gap to +Z face",
    ]


def test_four_corners_axis_and_bad_diameter():
    holes = [bore(x, y) for x in (-8, 8) for y in (-5, 5)]
    holes[0].update(axis="Y", diameter=3.5, through=False)
    assert additional_checks("Four-corner pattern. Drill Ø3.75 through Z.", {"bores": holes}) == [
        row("Bore count", 4, 4),
        row("Bore diameter", "3.75 mm", "3.5, 3.75 mm", "mismatch"),
        row("Through bores", 4, 3, "mismatch"),
        row("Bore axis", "Z", "Y, Z", "mismatch"),
    ]
