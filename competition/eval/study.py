"""Inputs and reference-free selection for the supplementary, paired CAD study."""

import hashlib
import json
from pathlib import Path

from competition.cad.prompt import build_messages, extract_code
from competition.demo.revision import needs_repair, rank, repair_messages, review

RESULTS = Path(__file__).resolve().parents[1] / "results/study"
BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16@fb3313d27dd71163eb24636a1845883489b542f2"
ADAPTER = "sybeeria/halo-cad-ministral3-8b-lora@1f0f0c54ced318eb021be5c35f878bbd27689a1f"
MODELS = {"b1": ADAPTER, "base": BASE}
SEEDS = (1, 2, 3)
POLICIES = ("first", "rank2", "repair1", "rank4", "rank5", "repair4")
FILES = ("shop", "changes", "cadbench", "text2cad_bench", "underspecified")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def write_once(path, value):
    payload = canonical(value) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Different content in {path}. Use a new output directory.")
        return
    with path.open("xb") as stream:
        stream.write(payload)


def load_rows(directory, name):
    expected = json.loads((RESULTS / "inputs.json").read_text())["files"][f"{name}.jsonl"]
    data = (directory / f"{name}.jsonl").read_bytes()
    if digest(data) not in (expected["sha256"], expected.get("portable_sha256")):
        raise ValueError(f"Changed {name} data")
    rows = [json.loads(line) for line in data.splitlines()]
    if len(rows) != expected["n"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Unexpected {name} count or duplicate IDs")
    return rows


def prompts(directory):
    items = [row for name in FILES for row in load_rows(directory, name)]
    if len({item["id"] for item in items}) != len(items):
        raise ValueError("Duplicate prompt ID")
    return {item["id"]: {k: item[k] for k in ("id", "spec", "split", "family")} for item in items}


def references(directory, items):
    rows = [row for name in ("shop", "changes", "audit") for row in load_rows(directory, name)]
    if any(items[row["id"]]["spec"] != row["spec"] for row in rows):
        raise ValueError("Reference description mismatch")
    return {row["id"]: {"reference_code": row["reference_code"]} for row in rows}


def initial(items):
    return [
        {"id": item["id"], "messages": build_messages(item), "n": 1 if item["split"] == "shop_underspecified" else 5}
        for item in items.values()
    ]


def flatten(requests):
    return [(request["id"], index) for request in requests for index in range(request["n"])]


def assess(requests, responses, inspect):
    targets = flatten(requests)
    if [row["id"] for row in responses] != [ident for ident, _ in targets]:
        raise ValueError("Response IDs or sample counts changed")
    codes = [extract_code(row["reply"]) for row in responses]
    outputs = inspect(codes)
    records = {}
    for (ident, _), code, build, row in zip(targets, codes, outputs, responses, strict=True):
        records.setdefault(ident, []).append({"reply": row["reply"], "code": code, "build": build})
    return records


def reviewed(spec, candidate):
    return review(spec, candidate["code"], candidate["build"])


def best(candidates, spec, n):
    if not 1 <= n <= len(candidates):
        raise ValueError("Incomplete sample group")
    return max(range(n), key=lambda i: rank(reviewed(spec, candidates[i])))


def repair_id(ident, index):
    return f"{ident}:repair:{index}"


def corrections(items, originals):
    requests = []
    for ident, item in items.items():
        if item["split"] == "shop_underspecified":
            continue
        candidates = originals[ident]
        for index in dict.fromkeys((0, best(candidates, item["spec"], 4))):
            candidate = candidates[index]
            report = reviewed(item["spec"], candidate)
            if needs_repair(report):
                requests.append(
                    {
                        "id": repair_id(ident, index),
                        "messages": repair_messages(item["spec"], candidate["code"], report),
                        "n": 1,
                    }
                )
    return requests


def select(items, originals, repairs):
    """Return index choices before any trusted comparisons are loaded."""
    decisions = {}
    for ident, item in items.items():
        candidates = originals[ident]
        spec = item["spec"]
        choices = {"first": 0}
        attempted = {}
        if item["split"] != "shop_underspecified":
            for count in (2, 4, 5):
                choices[f"rank{count}"] = best(candidates, spec, count)
            for prefix, parent in (("repair1", 0), ("repair4", choices["rank4"])):
                choices[prefix] = parent
                original = reviewed(spec, candidates[parent])
                if needs_repair(original):
                    name = repair_id(ident, parent)
                    proposal = reviewed(spec, repairs[name][0])
                    attempted[prefix] = name
                    if rank(proposal) > rank(original):
                        choices[prefix] = name
        decisions[ident] = {"choices": choices, "attempted": attempted}
    if {name for row in decisions.values() for name in row["attempted"].values()} != set(repairs):
        raise ValueError("Unexpected repairs")
    return decisions


def check_training_overlap(directory, training_file):
    from competition.cad.generate import _nearest_specs, mask_spec  # noqa: PLC0415

    manifest = json.loads((RESULTS / "inputs.json").read_text())
    raw = training_file.read_bytes()
    train = [json.loads(line) for line in raw.splitlines()]
    if len(train) != manifest["train_count"] or digest(raw) != manifest["train_sha256"]:
        raise ValueError("Expected the frozen training descriptions")
    exact = {item["spec"] for item in train}
    masked = {mask_spec(value) for value in exact}
    results = {}
    for name in (*FILES, "audit"):
        rows = load_rows(directory, name)
        specs = {row["spec"] for row in rows}
        stats = {
            "exact": len(specs & exact),
            "masked": len({mask_spec(value) for value in specs} & masked),
            "max_fivegram_jaccard": max(m["jaccard"] for m in _nearest_specs(train, rows)),
        }
        if any(manifest["files"][f"{name}.jsonl"][k] != v for k, v in stats.items()):
            raise ValueError(f"Unexpected training overlap in {name}")
        results[name] = stats
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate frozen inputs and their training overlap.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("training", type=Path)
    args = parser.parse_args()
    print(json.dumps(check_training_overlap(args.directory, args.training), indent=2))  # noqa: T201
