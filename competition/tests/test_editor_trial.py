import json

import pytest

from competition.cad.prompt import fenced
from competition.eval import editor_trial as trial

ITEM = {"family": "washer", "params": {"variant": "flat", "d": 30, "bore": 10, "t": 7}}
CODE = "début, h = 3, 7.0  # keep 9.0\nresult = Box(9.0, début, h)"
CHANGED = "début, h = 3, 9  # keep 9.0\nresult = Box(9.0, début, h)"


def test_only_selected_float_can_be_serialized_as_integer(monkeypatch):
    revise = trial.revise

    def check(code, values):
        assert values == {"début": 3, "h": 9}
        return revise(code, values)

    monkeypatch.setattr(trial, "revise", check)
    assert trial._prepare(ITEM, fenced(CODE), "ok") == ("ready", "h", (CODE, CHANGED))
    monkeypatch.setattr(trial, "revise", lambda *args: CHANGED.replace("9.0", "9"))
    assert trial._prepare(ITEM, fenced(CODE), "ok") == ("edit_mismatch", "h", None)


@pytest.mark.parametrize(
    ("code", "original", "reason", "name"),
    [
        (CODE, "wrong_shape", "original_wrong_shape", None),
        ("", "ok", "no_code", None),
        ("h, w = 7, 7\nresult = h + w", "ok", "ambiguous_binding", None),
        ("h = 7\nresult = Box(1,2,7)", "ok", "unused", "h"),
        ("h = 7\ndef f(h): return h\nresult = f(h)", "ok", "control_missing", "h"),
    ],
)
def test_unavailable_edits_have_no_runnable_pair(code, original, reason, name):
    assert trial._prepare(ITEM, fenced(code), original) == (reason, name, None)


def test_grade_editor_output_and_export_both_versions_even_on_failure():
    initial = trial.reference(ITEM, 0)
    target = {"reference_code": trial.reference(ITEM, 2)}
    rows = [{"original": "ok", "seed": 1} for _ in range(4)]
    jobs = [(row, (CODE, CHANGED), initial, target) for row in rows]
    ok = {"passed": True, "error_class": "ok", "iou": 1.0}
    wrong = {"passed": False, "error_class": "wrong_shape", "iou": 0.8}
    step = {"metrics": {"step_roundtrip": True}, "step_sha256": "e" * 64, "grade": ok}

    def grade(pairs):
        assert pairs == [(fenced(CHANGED), target)] * 4
        return [ok, wrong, ok, ok]

    def export(codes):
        assert codes == [(CODE, initial), (CHANGED, target["reference_code"])] * 4
        return [step, step, step, step, {"error": "mesh_limit"}, step, step, {"metrics": {"step_roundtrip": False}}]

    trial._evaluate(jobs, grade, export)
    assert rows[1]["edited"] == wrong
    assert rows[1]["after_export"] == {"step_sha256": "e" * 64, "iou": 1.0}
    assert trial._export({**step, "grade": wrong}) == {
        "step_sha256": "e" * 64,
        "error": "step_wrong_shape",
        "iou": 0.8,
    }
    rows.append({"original": "exception", "outcome": "original_exception", "seed": 1})
    summary = trial._summary([{"models": dict.fromkeys(trial.ARCHIVES, rows)}], (1,))
    assert summary["shipped/b1"] == {
        "sampled": 5,
        "original_pass": 4,
        "attempted": 4,
        "edit_pass": 3,
        "export_pass": 1,
        "outcomes": {
            "ok": 1,
            "edit_wrong_shape": 1,
            "before_mesh_limit": 1,
            "after_step_roundtrip_failed": 1,
            "original_exception": 1,
        },
    }
    with pytest.raises(ValueError, match="zip"):
        trial._evaluate(jobs, grade, lambda codes: export(codes)[:-1])


def test_archive_checks_input_seed_and_order(tmp_path):
    item = {**ITEM, "id": "a"}
    archive = {
        "report": {"seed": 2, "samples_per_item": 1, "items_sha256": "digest"},
        "completions": json.dumps({"id": "a", "reply": "text"}),
        "grades": {"results": [{"id": "a", "family": "washer", "error_class": "ok", "passed": True}]},
    }
    path = tmp_path / "archive.json"
    path.write_text(json.dumps({"evaluation": archive}))
    assert list(trial._archive(path, [item], "digest", 2)) == [("text", "ok")]
    with pytest.raises(ValueError, match="misaligned"):
        list(trial._archive(path, [{**item, "id": "b"}], "digest", 2))
    with pytest.raises(ValueError, match="seed"):
        list(trial._archive(path, [item], "digest", 3))
    with pytest.raises(ValueError, match="descriptions"):
        list(trial._archive(path, [item], "different", 2))
