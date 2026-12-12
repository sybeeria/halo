import json
from pathlib import Path

import pytest

from competition.cad.prompt import extract_code
from competition.demo.parameters import parameters, revise


def test_archived_bracket_height():
    archive = Path(__file__).resolve().parents[1] / "results/shipped/b1-eval_final_600-seed1.json"
    replies = json.loads(archive.read_text())["evaluation"]["completions"].splitlines()
    (reply,) = (row["reply"] for row in map(json.loads, replies) if row["id"] == "l_bracket-ffe57362807b321b061d")
    code = extract_code(reply)
    controls = parameters(code)
    assert [p["name"] for p in controls] == [
        "length",
        "foot_length",
        "height",
        "thickness",
        "hole_diameter",
        "foot_y",
        "upright_z",
        "pitch",
    ]
    assert controls[2] == {"name": "height", "value": 48, "min": 24, "max": 96, "step": 0.1, "unit": "mm"}
    expected = code.replace("99, 44, 48, 6", "99, 44, 62, 6")
    assert expected != code
    assert revise(code, {"height": 62}) == expected


def test_edit_spans_keep_other_tokens_and_newlines():
    code = (
        "début, [x, y] = 4, [-  4, +3.5]  # 4, -4, +3.5\r\n"
        "offset: float = -(  # décale\r\n    4.50)\r\n"
        "result = Pos(x, y, offset) * Box(début, 4, 4)"
    )
    assert [(c["name"], c["value"]) for c in parameters(code)] == [
        ("début", 4),
        ("x", -4),
        ("y", 3.5),
        ("offset", -4.5),
    ]
    assert revise(code, {"début": 5.25, "x": -6, "y": -2, "offset": 3}) == (
        "début, [x, y] = 5.25, [-  6, -2]  # 4, -4, +3.5\r\n"
        "offset: float = (  # décale\r\n    3)\r\n"
        "result = Pos(x, y, offset) * Box(début, 4, 4)"
    )
    assert revise(code, {"offset": -4.5, "x": -4, "y": 3.5}) == code
    assert revise(code, {}) == code


@pytest.mark.parametrize(
    "use",
    [
        "for i in range(parts + 1): pass",
        "GridLocations(8, 9, parts, 1)",
        "PolarLocations(8, count=parts)",
        "bd.RegularPolygon(5, parts)",
    ],
)
def test_count_uses_are_whole_numbers(use):
    code = f"parts = 4\n{use}"
    assert parameters(code) == [{"name": "parts", "value": 4, "min": 2, "max": 8, "step": 1, "unit": "count"}]
    assert revise(code, {"parts": 5.0}) == f"parts = 5\n{use}"
    with pytest.raises(ValueError):
        revise(code, {"parts": 5.25})


def test_fractional_width_and_signed_position():
    code = "width, slot_x = 3.5, 2.25\nresult = Pos(slot_x, 0, 0) * Box(3, width, 4)"
    width, position = parameters(code)
    assert width == {"name": "width", "value": 3.5, "min": 1.8, "max": 7, "step": 0.1, "unit": "mm"}
    assert position["step"] == 0.01
    assert revise(code, {"slot_x": -2.25}) == code.replace("2.25", "-2.25")


def test_named_counts_offsets_and_angles():
    code = "bolt_count, offset_x, angle = 8, 0, 45\nresult = pattern(bolt_count, offset_x, angle)"
    assert [p["unit"] for p in parameters(code)] == ["count", "mm", "°"]
    assert revise(code, {"offset_x": -1.25, "bolt_count": 10, "angle": 60}) == (
        "bolt_count, offset_x, angle = 10, -1.25, 60\nresult = pattern(bolt_count, offset_x, angle)"
    )


@pytest.mark.parametrize(
    "code",
    [
        "h = (",
        "h = 4\nresult = h\n#\ud800",
        "h = 4\nresult = h\n#" + "é" * 10_000,
        "h = True\nresult = h",
        "h = 1e999\nresult = h",
        "h = 10**6\nresult = h",
        "h = +(-4)\nresult = h",
        "h = other = 4\nresult = h",
        "h, other = 4, 6, 8\nresult = h",
        "h = 4\nh = 6\nresult = h",
        "h = 4\nh += 1\nresult = h",
        "h = 4\nfor h in range(3): result = h",
        "h = 4\nimport math as h\nresult = h",
        "h = 4\ndef f(h): return h",
        "h = 4\nresult = Box(4, 4, 4)",
        "with BuildPart():\n    h = 4\n    Box(4, 4, h)",
    ],
)
def test_no_editable_dimensions(code):
    assert parameters(code) == []
    with pytest.raises(ValueError):
        revise(code, {"h": 5})


@pytest.mark.parametrize("value", [True, "4", None, 0, -1, 1000, 10**400, float("inf"), float("-inf"), float("nan")])
def test_invalid_values(value):
    with pytest.raises(ValueError):
        revise("h = 4\nresult = h", {"h": value})


def test_unknown_or_malformed_edits_and_no_execution():
    code = "width, h = 6, 4\nraise RuntimeError(width * h)"
    assert revise(code, {"h": 5}) == "width, h = 6, 5\nraise RuntimeError(width * h)"
    for invalid in (None, [], {"h": 5, "depth": 2}):
        with pytest.raises(ValueError):
            revise(code, invalid)
