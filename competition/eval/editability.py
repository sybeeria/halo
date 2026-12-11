"""Probe single-dimension edits on paired archived CAD replies."""

import argparse
import ast
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

from build123d import export_brep, export_step, import_step

from competition.cad import grade
from competition.cad._candidate import limits, preload, wait_for
from competition.cad.families import recipe
from competition.cad.generate import read_jsonl, variants_for
from competition.cad.geometry import build_reference, read_brep, single_solid
from competition.cad.prompt import extract_code

DIMENSIONS = {
    "boss_plate": "height",
    "channel": "y",
    "enclosure": "x",
    "flange": "pcd",
    "gusset": "run",
    "heat_sink": "height",
    "hole_plate": "pitch",
    "l_bracket": "t",
    "plate": "t",
    "pocket_block": "depth",
    "shaft": "h1",
    "slotted_plate": "pitch",
    "spacer": "height",
    "washer": "t",
}
ARCHIVES = ("base/base", "shipped/b1", "retrain/rerun")
PER_VARIANT = 3
DELTA_MM = 2


def sample(items):
    groups = defaultdict(list)
    for item in items:
        groups[item["family"], item["params"]["variant"]].append(item)
    expected = set(variants_for("final") + variants_for("final_unseen"))
    if groups.keys() != expected or any(len(group) < PER_VARIANT for group in groups.values()):
        raise ValueError("Expected the full final and final_unseen variant roster")
    return [row for key in sorted(groups) for row in sorted(groups[key], key=lambda row: row["id"])[:PER_VARIANT]]


def _bindings(tree):
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target, value = statement.targets[0], statement.value
        elif isinstance(statement, ast.AnnAssign):
            target, value = statement.target, statement.value
        else:
            continue
        if isinstance(target, ast.Name):
            yield target, value
        elif isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple) and len(target.elts) == len(value.elts):
            yield from zip(target.elts, value.elts, strict=True)


def edit(code, params, key):
    """Replace one named literal by byte offsets so every other token stays unchanged."""
    original = params[key]
    if list(params.values()).count(original) != 1:
        return "ambiguous_spec", None, None
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return "syntax", None, None
    matches = [
        (name.id, value)
        for name, value in _bindings(tree)
        if isinstance(name, ast.Name)
        and isinstance(value, ast.Constant)
        and type(value.value) in (int, float)
        and value.value == original
    ]
    if not matches:
        return "absent", None, None
    if len(matches) != 1:
        return "ambiguous_binding", None, None
    [(name, value)] = matches
    uses = [node.ctx for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id == name]
    if sum(not isinstance(ctx, ast.Load) for ctx in uses) != 1:
        return "ambiguous_binding", None, None
    if len(uses) == 1:
        return "unused", name, None
    lines = code.encode().split(b"\n")
    line = lines[value.lineno - 1]
    lines[value.lineno - 1] = (
        line[: value.col_offset] + str(value.value + DELTA_MM).encode() + line[value.end_col_offset :]
    )
    return "ok", name, b"\n".join(lines).decode()


def reference(item, delta):
    params = item["params"].copy()
    params[DIMENSIONS[item["family"]]] += delta
    return recipe(item["family"], params["variant"], params.__getitem__).code("reference")


def _archive(path, digest, ids):
    archive = json.loads(path.read_bytes())["evaluation"]
    report = archive["report"]
    if (report["items_sha256"], report["seed"], report["samples_per_item"]) != (digest, 1, 1):
        raise ValueError(f"{path.name} does not match the items, seed or sample count")
    completions = [json.loads(line) for line in archive["completions"].splitlines()]
    grades = archive["grades"]["results"]
    if any([row["id"] for row in rows] != ids for rows in (completions, grades)):
        raise ValueError(f"{path.name} has missing or misaligned IDs")
    return {row["id"]: (row["reply"], result["error_class"]) for row, result in zip(completions, grades, strict=True)}


def probe(item, reply, original, target, compare):
    row = {"original": original}
    if original != "ok":
        return {**row, "outcome": "original_" + original}
    code = extract_code(reply)
    if not code:
        return {**row, "outcome": "no_code"}
    status, name, changed = edit(code, item["params"], DIMENSIONS[item["family"]])
    row["name"] = name
    if status != "ok":
        return {**row, "outcome": status}
    status, data = grade._execute(changed, 60)
    if status != "ok":
        return {**row, "outcome": "edit_" + status}
    result = compare(data, target, 60)
    row.update(edited=result, outcome="ok" if result["passed"] else "edit_" + result["error_class"])
    if result["passed"]:
        row["step"] = step_grade(data, target, compare)
    return row


def summarize(rows):
    return {
        "sampled": len(rows),
        "original_pass": sum(row["original"] == "ok" for row in rows),
        "edit_pass": sum(row["outcome"] == "ok" for row in rows),
        "step_pass": sum(row.get("step", {}).get("passed", False) for row in rows),
        "outcomes": dict(Counter(row["outcome"] for row in rows)),
    }


def _brep(shape):
    data = BytesIO()
    export_brep(shape, data)
    return data.getvalue()


def _step_round_trip(directory):
    preload()
    limits(30)
    work = Path(directory)
    path = work / "edited.step"
    if not export_step(read_brep((work / "input.brep").read_bytes()), path):
        raise ValueError("STEP export failed")
    solid = single_solid(import_step(path))
    (work / "output.brep").write_bytes(_brep(solid))


def step_grade(data, target, compare):
    # A fresh interpreter avoids forking the parent after OCCT has started threads.
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        (work / "input.brep").write_bytes(data)
        script = "import sys; from competition.eval.editability import _step_round_trip; _step_round_trip(sys.argv[1])"
        args = [sys.executable, "-B", "-c", script, directory]
        pid = os.posix_spawn(sys.executable, args, os.environ)
        if wait_for(pid, 30, monitor_memory=sys.platform == "darwin"):
            return {"passed": False, "error_class": "step_roundtrip_failed"}
        return compare((work / "output.brep").read_bytes(), target, 60)


def run(items_path, results):
    items = list(read_jsonl(items_path))
    ids = [row["id"] for row in items]
    if len(ids) != 600 or len(set(ids)) != len(ids):
        raise ValueError("Expected 600 unique IDs")
    digest = hashlib.sha256(items_path.read_bytes()).hexdigest()
    selected = sample(items)
    archives = {label: _archive(results / f"{label}-eval_final_600-seed1.json", digest, ids) for label in ARCHIVES}
    preload()
    cases = []
    with grade._comparisons() as compare:
        for item in selected:
            uid, params = item["id"], item["params"]
            key = DIMENSIONS[item["family"]]
            original = reference(item, 0)
            target = reference(item, DELTA_MM)
            if original != item["reference_code"]:
                raise ValueError(f"{uid} reference drift")
            control = compare(_brep(build_reference(original)), target, 60)
            if control["error_class"] != "wrong_shape":
                raise ValueError(f"{uid} failed unchanged control: {control}")
            rows = {label: probe(item, *archive[uid], target, compare) for label, archive in archives.items()}
            cases.append(
                {
                    "id": uid,
                    "variant": params["variant"],
                    "split": item["split"],
                    "dimension": key,
                    "before": params[key],
                    "after": params[key] + DELTA_MM,
                    "unchanged_iou": control["iou"],
                    "models": rows,
                }
            )
            print(uid, *(row["outcome"] for row in rows.values()), flush=True)  # noqa: T201
    summary = {label: summarize([row["models"][label] for row in cases]) for label in archives}
    return {"items_sha256": digest, "seed": 1, "summary": summary, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True, type=Path)
    parser.add_argument("--results", type=Path, default=Path("competition/results"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = run(args.items, args.results)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
