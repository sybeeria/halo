import json

import pytest

from competition.cad import grade
from competition.cad._candidate import preload
from competition.cad.generate import variants_for
from competition.cad.prompt import fenced
from competition.eval.editability import _archive, edit, probe, reference, sample, summarize


def test_sample_uses_id_order_and_all_variants():
    variants = sorted(variants_for("final") + variants_for("final_unseen"))
    rows = [
        {"id": f"{variant}-{i}", "family": family, "params": {"variant": variant}}
        for family, variant in reversed(variants)
        for i in (2, 3, 1, 0)
    ]
    assert [row["id"] for row in sample(rows)] == [f"{variant}-{i}" for _, variant in variants for i in (0, 1, 2)]
    with pytest.raises(ValueError, match="variant roster"):
        sample(rows[4:])


def test_one_named_literal_only():
    code = "début, h = 3, 7.0  # keep 7.0\nresult = Box(7.0, début, h)"
    assert edit(code, {"t": 7, "x": 3}, "t") == (
        "ok",
        "h",
        "début, h = 3, 9.0  # keep 7.0\nresult = Box(7.0, début, h)",
    )
    assert edit(code, {"t": 7, "x": 7}, "t") == ("ambiguous_spec", None, None)


@pytest.mark.parametrize(
    ("code", "reason", "name"),
    [
        ("result = Box(1, 2, 7)", "absent", None),
        ("h = 3 + 4\nresult = Box(1, 2, h)", "absent", None),
        ("a, b = 7, 7\nresult = Box(1, a, b)", "ambiguous_binding", None),
        ("a = 7\na = 9\nresult = Box(1, 2, a)", "ambiguous_binding", None),
        ("a = 7\nresult = Box(1, 2, 7)", "unused", "a"),
        ("a = (", "syntax", None),
    ],
)
def test_uneditable(code, reason, name):
    assert edit(code, {"t": 7}, "t") == (reason, name, None)


def test_sandbox_rebuild_round_trip_and_failure_denominators():
    preload()
    item = {"family": "washer", "params": {"variant": "flat", "d": 30, "bore": 10, "t": 7}}
    target = reference(item, 2)
    assert item["params"]["t"] == 7
    good = "from build123d import *\nh = 7\nresult = Cylinder(15, h) - Cylinder(5, h + 2)"
    frozen = "from build123d import *\nh = 7\ncopy_h = h\nresult = Cylinder(15, 7) - Cylinder(5, 9)"
    invalid = good + "\nif h > 8: result = None"
    with grade._comparisons() as compare:
        passed, unchanged, rebuild_failed = [
            probe(item, fenced(code), "ok", target, compare) for code in (good, frozen, invalid)
        ]
        original_failed = probe(item, fenced(good), "wrong_shape", target, compare)
    assert passed["name"] == "h"
    assert passed["edited"]["iou"] == pytest.approx(1)
    assert passed["step"]["iou"] == pytest.approx(1)
    assert unchanged["edited"]["iou"] == pytest.approx(7 / 9)
    assert summarize([passed, unchanged, rebuild_failed, original_failed]) == {
        "sampled": 4,
        "original_pass": 3,
        "edit_pass": 1,
        "step_pass": 1,
        "outcomes": {"ok": 1, "edit_wrong_shape": 1, "edit_invalid_solid": 1, "original_wrong_shape": 1},
    }


def test_archive_rejects_wrong_seed_or_mismatched_reply_ids(tmp_path):
    report = {"seed": 1, "samples_per_item": 1, "items_sha256": "hash"}
    archive = {
        "report": report,
        "completions": json.dumps({"id": "a", "reply": "reply"}),
        "grades": {"results": [{"id": "a", "error_class": "wrong_shape", "passed": False}]},
    }
    path = tmp_path / "eval.json"
    path.write_text(json.dumps({"evaluation": archive}))
    assert _archive(path, "hash", ["a"]) == {"a": ("reply", "wrong_shape")}
    with pytest.raises(ValueError, match="misaligned"):
        _archive(path, "hash", ["b"])
    report["seed"] = 2
    path.write_text(json.dumps({"evaluation": archive}))
    with pytest.raises(ValueError, match="seed"):
        _archive(path, "hash", ["a"])
