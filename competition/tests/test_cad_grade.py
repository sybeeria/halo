import json
import os
import pwd
import random
import subprocess
import sys
from collections import defaultdict

import pytest

from competition.cad import grade as grader
from competition.cad.families import RANGES, recipe
from competition.cad.generate import SPLITS, make_item, variants_for
from competition.cad.grade import IOU_MIN, grade, grade_many
from competition.cad.prompt import fenced


def calibration_items():
    for split in SPLITS[:-1]:
        for family, variant in variants_for(split):
            item = make_item(family, variant, split, random.Random(f"calibration:{family}:{variant}"))
            assert item is not None
            yield item


def case_recipe(item, **changes):
    params = {**item["params"], **changes}
    return recipe(item["family"], params["variant"], params.__getitem__)


def check_rows(cases, name):
    rows = grade_many(((fenced(code), item) for item, _, code in cases), workers=4)
    assert len(rows) == len(cases)
    by_variant = defaultdict(list)
    for (item, _, _), row in zip(cases, rows, strict=True):
        by_variant[item["family"], item["params"]["variant"]].append(row)
    for (family, variant), values in sorted(by_variant.items()):
        outcomes = [row["iou"] for row in values if row["iou"] is not None]
        print(  # noqa: T201
            f"{name} {family}/{variant} {sum(row['passed'] for row in values)}/{len(values)} passed "
            f"IoU min/max={min(outcomes, default=None)}/{max(outcomes, default=None)}"
        )
    return rows


def test_all_variants_and_two_equivalent_programs_per_variant():
    items = list(calibration_items())
    cases = [(item, "reference", item["reference_code"]) for item in items]
    references = check_rows(cases, "reference")
    assert all(row["passed"] and row["score"] == pytest.approx(1.0) for row in references)
    cases = []
    for item in items:
        part = case_recipe(item)
        alternate = "algebra" if part.reference_style == "builder" else "builder"
        styles = (alternate, "reordered")
        alternatives = [part.code(style) for style in styles]
        assert len({item["reference_code"], *alternatives}) == 3
        cases.extend((item, style, code) for style, code in zip(styles, alternatives, strict=True))
    rows = check_rows(cases, "equivalent")
    for (item, label, _), result in zip(cases, rows, strict=True):
        assert result["error_class"] == "ok", (item["id"], label, result)
        assert result["passed"] is True
        assert result["iou"] == pytest.approx(1.0, abs=0.000001)
        assert result["score"] == pytest.approx(1.0, abs=0.000001)


def test_dimension_and_single_feature_mutations():
    items = list(calibration_items())
    cases = []
    for item in items:
        for key, value in item["params"].items():
            if key == "variant":
                continue
            low, high = RANGES[item["family"]][key]
            assert low <= value <= high
            for delta in (-1, 1):
                if low <= value + delta <= high:
                    mutation = case_recipe(item, **{key: value + delta}).code("reference")
                    cases.append((item, f"{key}{delta:+}", mutation))

    plate = next(row for row in items if row["params"]["variant"] == "corner_round")
    part = case_recipe(plate)
    kind, call, at, _, cut = part.features[-1]
    x = "(length / 2 - edge_inset)"
    y = "(width / 2 - edge_inset)"
    shared = f"(-{x}, -{y}), (-{x}, {y}), ({x}, -{y})"
    for label, points in (
        ("one hole moved 2 mm", f"{shared}, ({x}, {y} + 2)"),
        ("missing one hole", shared),
    ):
        part.features[-1] = kind, call, at, f"Locations({points})", cut
        cases.append((plate, label, part.code("reference")))
    for variant in ("corner_round", "bolt_bevel"):
        edge_plate = next(row for row in items if row["params"]["variant"] == variant)
        part = case_recipe(edge_plate)
        part.features = [feature for feature in part.features if feature[0] != "edge"]
        cases.append((edge_plate, f"missing {variant} edge finish", part.code("reference")))

    rows = check_rows(cases, "mutation")
    for (item, label, _), result in zip(cases, rows, strict=True):
        assert result["error_class"] == "wrong_shape", (item["id"], label, result)
        assert result["passed"] is False
        assert 0 <= result["iou"] <= 1
        assert result["score"] == pytest.approx(0.6 * result["iou"] * result["boundary_agreement"])


def test_bbox_and_boundary_reject_shapes_above_iou_cutoff():
    box = "from build123d import *\nresult = Box(1000, 120, 5)"
    stock = "from build123d import *\nbody = Box(240, 120, 5)\n"
    rounded = stock + "result = fillet(body.edges().filter_by(Axis.Z), 0.5)"
    plate = "from build123d import *\nresult = Box(99, 52, 6) - Pos({x}, 0, 0) * Cylinder(2, 8)"
    pairs = [
        (fenced(box.replace("1000", "1000.02")), {"reference_code": box}),
        (fenced(stock + "result = body"), {"reference_code": rounded}),
        (fenced(plate.format(x=12.03)), {"reference_code": plate.format(x=12)}),
    ]
    rows = grade_many(pairs, workers=2)
    for row in rows:
        assert IOU_MIN < row["iou"] < 1.0
        assert row["error_class"] == "wrong_shape"
        assert not row["passed"]
        assert row["score"] == pytest.approx(0.6 * row["iou"] * row["boundary_agreement"])
    assert rows[0]["boundary_max_mm"] <= 0.02
    assert rows[1]["boundary_max_mm"] > 0.02
    assert rows[2]["boundary_max_mm"] == pytest.approx(0.03, abs=0.001)
    print("bbox, missing 0.5 mm fillet, moved 0.03 mm hole", rows)  # noqa: T201


def test_blank_stock_penalty():
    blank = "from build123d import *\nresult = Box(99, 52, 6)"
    reference = """
from build123d import *
stock = Box(99, 52, 6)
result = fillet(stock.edges().filter_by(Axis.Z), radius=2)
for x in (-38, 0, 38):
    for y in (-15, 15):
        result -= Pos(x, y, 0) * Cylinder(2.5, 8)
"""
    row = grade(fenced(blank), {"reference_code": reference})
    assert row["error_class"] == "wrong_shape" and row["iou"] > 0.96
    assert row["score"] == pytest.approx(0.6 * row["iou"] * row["boundary_agreement"])
    assert 0 < row["score"] < 0.3
    print("blank stock", row)  # noqa: T201


def test_geometric_equivalents_and_result_topology():
    imports = "from build123d import *\n"
    box = imports + "result = Box(20, 10, 8)"
    cylinder = imports + "result = Cylinder(5, 8)"
    thin_ring = imports + "result = Cylinder(50, 2) - Cylinder(49.995, 4)"
    stretch = "Matrix([[2,0,0,0], [0,1,0,0], [0,0,1,0]])"
    shrink = "Matrix([[0.5,0,0,0], [0,1,0,0], [0,0,1,0]])"
    revolve = (
        imports
        + """
with BuildPart() as result:
    with BuildSketch(Plane.XZ):
        with Locations((2.5, 0)):
            Rectangle(5, 8)
    revolve(axis=Axis.Z)
"""
    )
    normal = """
from __future__ import annotations
from build123d.objects_part import Box
from build123d import BuildPart
from copy import copy
with BuildPart() as part:
    Box(20, 10, 8)
result = copy(part.part)
"""
    cases = [
        (box, imports + f"result = Box(10,10,8).transform_geometry({stretch})", "ok"),
        (cylinder, revolve, "ok"),
        (thin_ring, thin_ring + "\nresult = Pos(0, 0, 5) * result", "ok"),
        (cylinder, cylinder + f"\nresult = result.transform_geometry({stretch}).transform_geometry({shrink})", "ok"),
        (box, normal, "ok"),
        (
            box,
            imports + "result = Compound(children=[Box(20,10,8), Wire([Edge.make_line((0,0,0),(22,0,0))])])",
            "invalid_solid",
        ),
        (box, imports + "result = Compound(children=[Box(20,10,8), Vertex(22,0,0)])", "invalid_solid"),
        (box, "import numpy\n" + box, "import_error"),
    ]
    rows = grade_many([(fenced(source), {"reference_code": ref}) for ref, source, _ in cases], workers=3)
    for (_, source, status), row in zip(cases, rows, strict=True):
        assert row["error_class"] == status, (source, row)
        assert row["score"] == pytest.approx(1.0 if status == "ok" else 0.0, abs=0.000001)
    print("shape equivalence and topology", rows)  # noqa: T201


def test_comparison_worker_crash_and_timeout_do_not_kill_batch(monkeypatch):
    monkeypatch.setattr(grader, "COMPARE_TIMEOUT", 1.0)
    box = "from build123d import Box\nresult = Box(20,10,8)"
    references = ["import os\nos.abort()\n" + box, "import time\ntime.sleep(20)\n" + box, box]
    rows = grade_many([(fenced(box), {"reference_code": ref}) for ref in references], workers=1)
    assert [(row["error_class"], row["score"]) for row in rows] == [
        ("invalid_solid", 0.0),
        ("timeout", 0.0),
        ("ok", 1.0),
    ]


def test_hostile_replies_and_recovery(tmp_path):
    item = make_item("plate", "corner_round", "train", random.Random(890))
    sentinel = tmp_path / "sentinel"
    sentinel.write_text("sentinel", encoding="utf-8")
    candidate = item["reference_code"]
    cases = [
        ("import os; os.system('true')", "import_error"),
        (f"open({str(sentinel)!r}).read()\n" + candidate, "exception"),
        ("data = bytearray(8 << 30)\n" + candidate, "exception"),
        (
            "import build123d\nbuild123d.Shape.volume = property(lambda self: 1.0)\nresult = build123d.Box(3, 4, 5)",
            "wrong_shape",
        ),
        ("from build123d import *\nBox(2, 3, 4)", "no_result"),
        ("from build123d import *\nresult = Rectangle(2, 3)", "invalid_solid"),
        ("from build123d import *\nresult = Box(2, 3, 4) + Pos(20, 0, 0) * Box(2, 3, 4)", "invalid_solid"),
        ("def broken(:", "exception"),
        ("from nonexistent_cad_module import Missing", "import_error"),
        (candidate, "ok"),
    ]
    rows = grade_many(((fenced(code), item) for code, _ in cases), workers=2)
    for (code, expected), row in zip(cases, rows, strict=True):
        assert row["error_class"] == expected, (code, row)
        assert row["passed"] is (expected == "ok"), (code, row)
        expected_score = {
            "ok": pytest.approx(1.0),
            "wrong_shape": pytest.approx(0.6 * (row["iou"] or 0) * (row["boundary_agreement"] or 0)),
        }.get(expected, 0.0)
        assert row["score"] == expected_score
    print("hostile", [row["error_class"] for row in rows])  # noqa: T201
    assert sentinel.read_text(encoding="utf-8") == "sentinel"
    assert grade("a plan without code", item)["error_class"] == "no_code"
    assert grade(fenced("while True: pass"), item, timeout=12)["error_class"] == "timeout"
    assert grade(fenced(candidate), item, timeout=12)["passed"] is True


@pytest.mark.skipif(sys.platform != "linux" or os.geteuid() != 0, reason="root Linux required")
def test_linux_sandbox_runs_as_nobody(monkeypatch):
    item = make_item("plate", "corner_round", "train", random.Random(1068))
    nobody = pwd.getpwnam("nobody")
    source = grader._candidate_source().replace(
        "    Shape, buffer_type, write_brep, cast_solid, BuildPart, iterator = runtime",
        f"    assert os.geteuid() == {nobody.pw_uid} and os.getegid() == {nobody.pw_gid}\n"
        "    Shape, buffer_type, write_brep, cast_solid, BuildPart, iterator = runtime",
    )
    assert source != grader._candidate_source()
    monkeypatch.setattr(grader, "_candidate_source", lambda: source)
    result = grade(fenced(item["reference_code"]), item)
    assert result == {
        "passed": True,
        "score": pytest.approx(1.0),
        "iou": pytest.approx(1.0),
        "error_class": "ok",
        "boundary_agreement": 1.0,
        "boundary_max_mm": 0.0,
    }


def test_cli_preserves_duplicate_reply_order_and_summary(tmp_path):
    item = make_item("plate", "corner_square", "train", random.Random(232))
    items_path = tmp_path / "items.jsonl"
    completions = tmp_path / "completions.jsonl"
    output = tmp_path / "results.json"
    items_path.write_text(json.dumps(item) + "\n", encoding="utf-8")
    correct = fenced(item["reference_code"])
    replies = [correct, "No fenced block.", fenced("result = None") + "\n" + correct]
    completions.write_text(
        "".join(json.dumps({"id": item["id"], "reply": reply}) + "\n" for reply in replies), encoding="utf-8"
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "competition.cad.grade",
            "--items",
            str(items_path),
            "--completions",
            str(completions),
            "--out",
            str(output),
            "--workers",
            "1",
        ],
        check=True,
    )
    results = json.loads(output.read_text(encoding="utf-8"))
    assert [row["id"] for row in results["results"]] == [item["id"]] * 3
    assert [row["error_class"] for row in results["results"]] == ["ok", "no_code", "ok"]
    expected = {"count": 3, "pass_rate": 2 / 3, "mean_score": 2 / 3, "error_class_counts": {"ok": 2, "no_code": 1}}
    assert results["summary"] == {"overall": expected, "by_family": {"plate": expected}}
