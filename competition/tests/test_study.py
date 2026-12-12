"""Check strict tie handling, request isolation, failed builds, and matched budgets."""

import json
from pathlib import Path

import pytest

from competition.cad.prompt import fenced
from competition.demo.revision import needs_repair, rank, repair_messages, review
from competition.eval import study
from competition.eval.study import assess, corrections, flatten, initial, select, write_once

SPEC = "Plate 80 x 35 x 7 mm."
CODE = "from build123d import *\nresult = Box(80, 35, 7)"


def _record(width=80, prefix=""):
    program = prefix + CODE
    metrics = {"closed": True, "solid_count": 1, "bbox": [width, 35, 7]}
    return {"reply": fenced(program), "code": program, "build": {"metrics": metrics}}


def _inputs():
    item = {"id": "a", "spec": SPEC, "split": "shop", "reference_code": "SECRET", "ref_stats": {"test": 123}}
    ask = {**item, "id": "b", "split": "shop_underspecified", "spec": "A plate"}
    return {"a": item, "b": ask}


def test_pinned_portable_audit_accepts_only_the_same_source(tmp_path, monkeypatch):
    audit = tmp_path / "audit.jsonl"
    original = {"id": "p", "spec": SPEC, "reference_code": CODE, "ref_stats": {"volume": 0.123}}
    portable = {k: v for k, v in original.items() if k != "ref_stats"}
    forms = [json.dumps(row).encode() for row in (original, portable)]
    hashes = {"sha256": study.digest(forms[0]), "portable_sha256": study.digest(forms[1]), "n": 1}
    (tmp_path / "inputs.json").write_text(json.dumps({"files": {audit.name: hashes}}))
    monkeypatch.setattr(study, "RESULTS", tmp_path)
    for form in forms:
        audit.write_bytes(form)
        assert study.load_rows(tmp_path, "audit") == [json.loads(form)]
    audit.write_text(json.dumps({**portable, "reference_code": CODE + " "}))
    with pytest.raises(ValueError, match="Changed audit"):
        study.load_rows(tmp_path, "audit")


def test_blind_requests_and_response_alignment(tmp_path: Path):
    tasks = initial(_inputs())
    assert flatten(tasks) == [("a", i) for i in range(5)] + [("b", 0)]
    assert "SECRET" not in json.dumps(tasks)
    responses = [{"id": key, "reply": fenced(CODE)} for key, _ in flatten(tasks)]
    outputs = assess(tasks, responses, lambda codes: [{"metrics": line} for line in codes])
    assert outputs["a"][2] == {"reply": fenced(CODE), "code": CODE, "build": {"metrics": CODE}}
    with pytest.raises(ValueError, match="IDs"):
        assess(tasks, list(reversed(responses)), lambda _: [])
    with pytest.raises(ValueError, match="strict|shorter"):
        assess(tasks, responses, lambda _: [])
    write_once(tmp_path / "decisions.json", outputs)
    write_once(tmp_path / "decisions.json", outputs)
    with pytest.raises(ValueError, match="Different"):
        write_once(tmp_path / "decisions.json", {})


def test_repair_and_equal_budget_controls():
    invalid = {"code": None, "reply": "x", "build": {"error": "no_code"}}
    samples = {"a": [invalid, _record(70), _record(70), invalid, _record()], "b": [invalid]}
    tasks = corrections(_inputs(), samples)
    assert [row["id"] for row in tasks] == ["a:repair:0", "a:repair:1"]
    assert "SECRET" not in json.dumps(tasks)
    assert "Envelope X" in tasks[1]["messages"][-1]["content"]
    assert "measured 70 mm" in tasks[1]["messages"][-1]["content"]
    decisions = select(_inputs(), samples, {"a:repair:0": [_record()], "a:repair:1": [_record(70)]})
    assert decisions == {
        "a": {
            "choices": {"first": 0, "rank2": 1, "rank4": 1, "rank5": 4, "repair1": "a:repair:0", "repair4": 1},
            "attempted": {"repair1": "a:repair:0", "repair4": "a:repair:1"},
        },
        "b": {"choices": {"first": 0}, "attempted": {}},
    }


def test_duplicate_repairs_reused_and_failed_repair_rejected():
    warned = _record(prefix="offset=12\n")
    samples = {"a": [warned] * 5, "b": [_record()]}
    tasks = corrections(_inputs(), samples)
    assert len(tasks) == 1
    assert "offset" in tasks[0]["messages"][-1]["content"]
    decisions = select(_inputs(), samples, {"a:repair:0": [{"code": "", "build": {"error": "no_code"}}]})
    assert set(decisions["a"]["choices"].values()) == {0}
    assert decisions["a"]["attempted"] == {"repair1": "a:repair:0", "repair4": "a:repair:0"}


def test_unknown_is_neither_a_match_nor_a_reason_to_resample():
    report = review("A thing.", CODE, _record()["build"])
    assert rank(report) == (1, 0, 0, 0)
    assert not needs_repair(report)
    with pytest.raises(ValueError, match="No correction"):
        repair_messages("A thing.", CODE, report)
    failure = review(SPEC, "x" * 10000, {"error": "exception"})
    messages = repair_messages(SPEC, "x" * 10000, failure)
    assert len(messages) == 2 and SPEC in messages[-1]["content"] and "xxx" not in messages[-1]["content"]
