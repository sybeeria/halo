"""Replay the frozen dimension change through the editor on all archived replies."""

import ast
import json
import re
from collections import Counter
from pathlib import Path

from competition.cad.prompt import extract_code, fenced
from competition.demo.parameters import parameters, revise
from competition.eval.editability import ARCHIVES, DELTA_MM, DIMENSIONS, _bindings, edit, reference, sample
from competition.eval.study import SEEDS, digest

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _archive(path, items, checksum, seed):
    archive = json.loads(path.read_bytes())["evaluation"]
    report = archive["report"]
    if (report["items_sha256"], report["seed"], report["samples_per_item"]) != (checksum, seed, 1):
        raise ValueError(f"{path.name} has different descriptions, seed or sample count")
    replies = map(json.loads, archive["completions"].splitlines())
    for item, reply, grade in zip(items, replies, archive["grades"]["results"], strict=True):
        if not (item["id"] == reply["id"] == grade["id"] and grade["family"] == item["family"]):
            raise ValueError(f"{path.name} misaligned at {item['id']}")
        if grade["passed"] is not (grade["error_class"] == "ok"):
            raise ValueError(f"{path.name} contradictory grade for {item['id']}")
        yield reply["reply"], grade["error_class"]


def _integer_edit(expected, name, after):
    # The browser serializes whole millimetres as integers. Normalize only the selected literal.
    for target, node in _bindings(ast.parse(expected)):
        if (
            isinstance(target, ast.Name)
            and target.id == name
            and isinstance(node, ast.Constant)
            and type(node.value) is float
            and node.value == after
        ):
            lines = expected.encode().split(b"\n")
            line = lines[node.lineno - 1]
            lines[node.lineno - 1] = line[: node.col_offset] + str(after).encode() + line[node.end_col_offset :]
            return b"\n".join(lines).decode()
    return expected


def _prepare(item, reply, original):
    if original != "ok":
        return "original_" + original, None, None
    code = extract_code(reply)
    if not code:
        return "no_code", None, None
    key = DIMENSIONS[item["family"]]
    status, name, expected = edit(code, item["params"], key)
    if status != "ok":
        return status, name, None
    values = {control["name"]: control["value"] for control in parameters(code)}
    if name not in values:
        return "control_missing", name, None
    values[name] = item["params"][key] + DELTA_MM
    try:
        changed = revise(code, values)
    except ValueError:
        return "control_rejected", name, None
    if changed != expected and changed != _integer_edit(expected, name, values[name]):
        return "edit_mismatch", name, None
    return "ready", name, (code, changed)


def _export(result):
    if result.get("error"):
        return {"error": result["error"]}
    if result.get("metrics", {}).get("step_roundtrip") is not True:
        return {"error": "step_roundtrip_failed"}
    if not re.fullmatch("[0-9a-f]{64}", result.get("step_sha256", "")):
        return {"error": "missing_step_digest"}
    grade = result["grade"]
    if grade["passed"] is not (grade["error_class"] == "ok"):
        raise ValueError("Contradictory STEP grade")
    record = {"step_sha256": result["step_sha256"], "iou": grade["iou"]}
    if not grade["passed"]:
        record["error"] = "step_" + grade["error_class"]
    return record


def _evaluate(jobs, grade_pairs, export_codes):
    if not jobs:
        return
    grades = grade_pairs([(fenced(changed), target) for _, (_, changed), _, target in jobs])
    exports = iter(
        export_codes(
            [pair for _, (code, changed), old, new in jobs for pair in ((code, old), (changed, new["reference_code"]))]
        )
    )
    for (row, _, _, _), grade, before, after in zip(jobs, grades, exports, exports, strict=True):
        if grade["passed"] is not (grade["error_class"] == "ok"):
            raise ValueError("Contradictory edited grade")
        row["edited"] = {key: grade[key] for key in ("passed", "error_class", "iou")}
        row["before_export"], row["after_export"] = _export(before), _export(after)
        if not grade["passed"]:
            row["outcome"] = "edit_" + grade["error_class"]
        elif "error" in row["before_export"]:
            row["outcome"] = "before_" + row["before_export"]["error"]
        elif "error" in row["after_export"]:
            row["outcome"] = "after_" + row["after_export"]["error"]
        else:
            row["outcome"] = "ok"


def _summary(cases, seeds):
    summary = {}
    for label in ARCHIVES:
        rows = [row for case in cases for row in case["models"][label] if row["seed"] in seeds]
        summary[label] = {
            "sampled": len(rows),
            "original_pass": sum(row["original"] == "ok" for row in rows),
            "attempted": sum("edited" in row for row in rows),
            "edit_pass": sum(row["edited"]["passed"] for row in rows if "edited" in row),
            "export_pass": sum(row["outcome"] == "ok" for row in rows),
            "outcomes": dict(Counter(row["outcome"] for row in rows)),
        }
    return summary


def run(data: Path, grade_pairs, export_codes, results: Path = RESULTS) -> dict:
    """Return per-reply evidence using ordered sandbox grade and interactive export batches."""
    payload = b"".join((data / f"{split}.jsonl").read_bytes() for split in ("final", "final_unseen"))
    checksum = digest(payload)
    items = [json.loads(line) for line in payload.splitlines()]
    if len(items) != 600 or len({item["id"] for item in items}) != len(items):
        raise ValueError("Expected 600 unique descriptions")
    pilot = {item["id"] for item in sample(items)}
    cases, controls, jobs = [], [], []
    for item in items:
        original = reference(item, 0)
        if original != item["reference_code"]:
            raise ValueError(f"{item['id']} reference drift")
        key = DIMENSIONS[item["family"]]
        before = item["params"][key]
        controls.append((fenced(original), {"reference_code": reference(item, DELTA_MM)}))
        cases.append(
            {
                "id": item["id"],
                "split": item["split"],
                "family": item["family"],
                "variant": item["params"]["variant"],
                "dimension": key,
                "before": before,
                "after": before + DELTA_MM,
                "models": {label: [] for label in ARCHIVES},
            }
        )

    for label in ARCHIVES:
        for seed in SEEDS:
            path = results / f"{label}-eval_final_600-seed{seed}.json"
            archive = _archive(path, items, checksum, seed)
            for item, case, (_, target), (reply, original) in zip(items, cases, controls, archive, strict=True):
                status, name, pair = _prepare(item, reply, original)
                row = {"seed": seed, "original": original, "name": name, "outcome": status}
                case["models"][label].append(row)
                if pair:
                    jobs.append((row, pair, item["reference_code"], target))

    for case, control in zip(cases, grade_pairs(controls), strict=True):
        if control["passed"] is not False or control["error_class"] != "wrong_shape":
            raise ValueError(f"{case['id']} failed unchanged control: {control['error_class']}")
        case["unchanged_iou"] = control["iou"]
    _evaluate(jobs, grade_pairs, export_codes)
    return {
        "items_sha256": checksum,
        "summary": _summary(cases, SEEDS),
        "by_seed": {str(seed): _summary(cases, (seed,)) for seed in SEEDS},
        "pilot": _summary([case for case in cases if case["id"] in pilot], (1,)),
        "cases": cases,
    }
