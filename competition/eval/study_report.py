"""Reconcile all supplementary trials. Reject changed inputs, outputs, selection, or denominators."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from io import StringIO
from pathlib import Path

from competition.cad.prompt import extract_code
from competition.demo.revision import rank
from competition.eval.cad_eval import DECODING
from competition.eval.study import (
    BASE,
    MODELS,
    POLICIES,
    SEEDS,
    canonical,
    corrections,
    digest,
    flatten,
    initial,
    load_rows,
    prompts,
    references,
    reviewed,
    select,
)

SPLITS = ("shop", "shop_change", "cadbench", "text2cad_bench", "audit", "paired_change")


def paired_interval(left, right):
    """Exact percentile bootstrap of the paired difference, resampling whole prompts, in percentage points."""
    if set(left) != set(right) or not left:
        raise ValueError("Different pairs")
    if any(type(value) is not bool for arm in (left, right) for value in arm.values()):
        raise ValueError("Expected pass/fail pairs")
    differences = defaultdict(list)
    for (ident, seed), value in left.items():
        differences[ident].append((seed, int(right[ident, seed]) - int(value)))
    if any(sorted(seed for seed, _ in block) != list(SEEDS) for block in differences.values()):
        raise ValueError("Incomplete seed blocks")
    mass = Counter(sum(delta for _, delta in block) for block in differences.values())
    terms = {0: 1}
    for _ in differences:
        result = Counter()
        for count, probability in terms.items():
            for value, weight in mass.items():
                result[count + value] += probability * weight
        terms = result
    total = sum(terms.values())

    def percentile(numerator):
        running = 0
        for count in sorted(terms):
            running += terms[count]
            if 40 * running >= numerator * total:
                return round(100 * count / len(left), 2)
        raise ValueError("Empty distribution")

    return {
        "prompts": len(differences),
        "trials": len(left),
        "gain_pp": round(100 * (sum(right.values()) - sum(left.values())) / len(left), 2),
        "paired_prompt_95_pp": [percentile(1), percentile(39)],
        "wins": sum(right[key] and not left[key] for key in left),
        "losses": sum(left[key] and not right[key] for key in left),
    }


def _read(path):
    return json.loads(path.read_bytes())


def _checked(model, root, seed, tasks, *, repaired):
    stage, label = ("repairs", "repair") if repaired else ("first", "original")
    folder = root / stage
    requested = _read(folder / f"{seed}-input.json")
    if requested != {"model": MODELS[model], "requests_sha256": digest(canonical(tasks))}:
        raise ValueError("Model or generation requests changed")
    chunks = _read(folder / f"{seed}.json") if tasks else []
    completions, stops = [], Counter()
    if len({r["template_sha256"] for r in chunks}) > 1:
        raise ValueError("Chat template changed within a batch")
    for chunk in chunks:
        actual = chunk["model"]
        base = chunk["base"]
        if (
            f"{actual['source']}@{actual['revision_sha']}" != MODELS[model]
            or f"{base['source']}@{base['revision_sha']}" != BASE
            or "H200" not in chunk["gpu"]
            or chunk["seed"] != seed
            or chunk["decoding"] != DECODING
            or set(chunk["finish"]) - {"stop", "length"}
            or sum(chunk["finish"].values()) != len(chunk["replies"])
        ):
            raise ValueError("Unexpected inference receipt")
        completions.extend(chunk["replies"])
        stops.update(chunk["finish"])
    records = _read(root / f"{label}-{seed}.json")
    if digest(canonical([tasks, completions])) != records["input"]:
        raise ValueError("Changed inference input or response")
    candidates = records["records"]
    flat = flatten(tasks)
    if {k: len(v) for k, v in candidates.items()} != {r["id"]: r["n"] for r in tasks}:
        raise ValueError("Unexpected candidate counts")
    for (ident, index), response in zip(flat, completions, strict=True):
        row = candidates[ident][index]
        if response != {"id": ident, "reply": row["reply"]} or extract_code(row["reply"]) != row["code"]:
            raise ValueError("Completion order, contents or extraction changed")
    return candidates, {
        **requested,
        "base": BASE,
        "decoding": DECODING,
        "count": len(completions),
        "responses_sha256": digest(canonical(completions)),
        "inspection_sha256": digest(canonical(candidates)),
        "finish": dict(stops),
        "decode_s": round(sum(r["decode_s"] for r in chunks), 2),
        "gpu": sorted({r["gpu"] for r in chunks}),
        "template_sha256": sorted({r["template_sha256"] for r in chunks}),
    }


def _seed(model, root, seed, items, reference_ids, parents):
    original, first = _checked(model, root, seed, initial(items), repaired=False)
    fixes, redo = _checked(model, root, seed, corrections(items, original), repaired=True)
    decisions = select(items, original, fixes)
    grades = _read(root / f"grades-{seed}.json")
    if decisions != _read(root / f"selection-{seed}.json") or grades["selection"] != digest(canonical(decisions)):
        raise ValueError("Selection does not reproduce")
    if set(grades["scores"]) != reference_ids:
        raise ValueError("Missing or extra scored items")
    trials, flags, evidence = [], [], []
    for ident, item in items.items():
        candidates = {str(i): r for i, r in enumerate(original[ident])}
        candidates.update({name: fixes[name][0] for name in decisions[ident]["attempted"].values()})
        scores = grades["scores"].get(ident, {})
        if ident in reference_ids and set(scores) != set(candidates):
            raise ValueError("Mismatch between candidates and graded geometry")
        for label, candidate in candidates.items():
            outcome = scores.get(label)
            report = reviewed(item["spec"], candidate)
            if outcome and outcome["passed"] != (outcome["error_class"] == "ok"):
                raise ValueError("Inconsistent strict outcome")
            evidence.append(
                {
                    "id": ident,
                    "model": model,
                    "seed": seed,
                    "candidate": label,
                    "rank": list(rank(report)),
                    "reply_sha256": digest(candidate["reply"].encode()),
                    "build": report.get("error", "ok"),
                    "grade": outcome,
                }
            )
            if (
                label == "0"
                and outcome
                and not report.get("error")
                and outcome["error_class"] in ("ok", "wrong_shape")
            ):
                flags.append(
                    {
                        "split": item["split"],
                        "wrong": not outcome["passed"],
                        "unused": bool(report["unused_dimensions"]),
                        "mismatch": any(c["status"] == "mismatch" for c in report["checks"]),
                    }
                )
        for policy, choice in decisions[ident]["choices"].items():
            candidate = candidates[str(choice)]
            outcome = scores.get(str(choice), {})
            trials.append(
                {
                    "model": model,
                    "id": ident,
                    "seed": seed,
                    "family": item["family"],
                    "split": item["split"],
                    "parent": parents.get(ident, ""),
                    "policy": policy,
                    "selected": choice,
                    "repair_attempted": int(policy in decisions[ident]["attempted"]),
                    "repair_used": int(isinstance(choice, str)),
                    "code": int(candidate["code"] is not None),
                    "build": candidate["build"].get("error", "ok"),
                    "strict": outcome.get("error_class", ""),
                }
            )
    receipt = {
        "seed": seed,
        "generation": first,
        "repairs": redo,
        "selection_sha256": grades["selection"],
        "grades_sha256": digest(canonical(grades)),
    }
    return trials, evidence, receipt, flags


def endpoint(rows, split):
    strict = {(r["id"], r["seed"]): r["strict"] == "ok" for r in rows if r["strict"]}
    out = {}
    for row in rows:
        target = (row["id"], row["seed"])
        if split == "paired_change" and row["parent"]:
            out[target] = strict[target] and strict[row["parent"], row["seed"]]
        elif split == "audit" and row["split"] == "text2cad_bench" and row["strict"]:
            out[target] = strict[target]
        elif row["split"] == split:
            out[target] = strict[target] if split.startswith("shop") else row["build"] == "ok"
    return out


def counts(values):
    return {
        "passed": sum(values.values()),
        "n": len(values),
        "per_seed": [sum(ok for (_, key), ok in values.items() if key == seed) for seed in SEEDS],
        "ever": len({ident for (ident, _), ok in values.items() if ok}),
    }


def summarize(records, flags):
    table = {}
    for policy in POLICIES:
        selected = [r for r in records if r["policy"] == policy and r["split"] != "shop_underspecified"]
        if len(selected) != 360:
            raise ValueError("Incomplete policy")
        table[policy] = {s: counts(endpoint(selected, s)) for s in SPLITS}
        table[policy]["attempted"] = sum(r["repair_attempted"] for r in selected)
        table[policy]["accepted"] = sum(r["repair_used"] for r in selected)
        table[policy]["usage"] = {}
        for name in sorted({r["split"] for r in selected}):
            split = [r for r in selected if r["split"] == name]
            attempts = sum(r["repair_attempted"] for r in split)
            draws = 1 if policy == "first" else int(policy[-1])
            table[policy]["usage"][name] = {
                "programs": draws * len(split) + attempts,
                "attempted": attempts,
                "accepted": sum(r["repair_used"] for r in split),
            }
        workshop = [r for r in selected if r["split"] == "shop"]
        table[policy]["groups"] = {
            f: counts(endpoint([r for r in workshop if r["family"] == f], "shop"))
            for f in sorted({r["family"] for r in workshop})
        }
        table[policy]["shop_closed"] = sum(r["build"] == "ok" for r in workshop)
    missing = [r for r in records if r["split"] == "shop_underspecified"]
    if len(missing) != 15:
        raise ValueError("Missing clarification probes")
    table["unscored"] = {"programs": sum(r["code"] for r in missing), "trials": len(missing)}
    table["inspection"] = {
        ("wrong" if wrong else "correct"): {
            "count": len(group),
            "mismatch": sum(r["mismatch"] for r in group),
            "unused": sum(r["unused"] for r in group),
            "either": sum(r["mismatch"] or r["unused"] for r in group),
        }
        for wrong in (False, True)
        for group in [[f for f in flags if f["wrong"] == wrong]]
    }
    return table


def report(data, output):
    items = prompts(data)
    refs = set(references(data, items))
    parents = {r["id"]: r["parent_id"] for r in load_rows(data, "changes")}
    tables, proof, observations, programs = {}, {}, [], []
    for model in MODELS:
        receipts, rows, flags = [], [], []
        for seed in SEEDS:
            trials, evidence, receipt, reviews = _seed(model, data / "run" / model, seed, items, refs, parents)
            receipts.append(receipt)
            rows.extend(trials)
            flags.extend(reviews)
            programs.extend(evidence)
        observations.extend(rows)
        proof[model] = receipts
        tables[model] = summarize(rows, flags)
    templates = {
        sha
        for model in proof.values()
        for batch in model
        for phase in ("generation", "repairs")
        for sha in batch[phase]["template_sha256"]
    }
    if len(templates) != 1:
        raise ValueError("Chat templates differed")

    def arm(model, policy):
        return [r for r in observations if r["model"] == model and r["policy"] == policy]

    tables["comparison"] = {}
    for label, left, right in [
        ("first", arm("base", "first"), arm("b1", "first")),
        ("repair4", arm("base", "repair4"), arm("b1", "repair4")),
        ("repair1_vs_first", arm("b1", "first"), arm("b1", "repair1")),
        ("repair1_vs_rank2", arm("b1", "rank2"), arm("b1", "repair1")),
        ("repair4_vs_rank4", arm("b1", "rank4"), arm("b1", "repair4")),
        ("repair4_vs_rank5", arm("b1", "rank5"), arm("b1", "repair4")),
    ]:
        tables["comparison"][label] = {s: paired_interval(endpoint(left, s), endpoint(right, s)) for s in SPLITS}
    output.mkdir(parents=True, exist_ok=True)
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(observations[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(observations)
    (output / "trials.csv").write_bytes(stream.getvalue().encode())
    (output / "candidates.jsonl").write_bytes(b"".join(canonical(row) + b"\n" for row in programs))
    for name, content in (("receipts", proof), ("summary", tables)):
        (output / f"{name}.json").write_text(json.dumps(content, sort_keys=True, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.data, args.output)
