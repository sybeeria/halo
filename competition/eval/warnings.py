"""Retrospective coverage of drawing checks on the shipped B1 programs."""

import json
from collections import Counter
from pathlib import Path

from competition.cad.drawing import extend_report
from competition.cad.prompt import extract_code
from competition.demo.revision import review
from competition.eval.study import RESULTS, SEEDS, digest, write_once


def archive(data):
    specs = {}
    for split in ("final", "final_unseen"):
        for line in (data / f"{split}.jsonl").read_text().splitlines():
            item = json.loads(line)
            specs[item["id"]] = item["spec"]
    if len(specs) != 600:
        raise ValueError("Expected 600 descriptions")
    for seed in SEEDS:
        run = json.loads((RESULTS.parent / f"shipped/b1-eval_final_600-seed{seed}.json").read_bytes())["evaluation"]
        outcomes = {r["id"]: r["error_class"] for r in run["grades"]["results"]}
        if set(outcomes) != set(specs) or run["report"]["seed"] != seed:
            raise ValueError("Description and archive IDs differ")
        for sample in map(json.loads, run["completions"].splitlines()):
            ident = sample["id"]
            yield seed, ident, specs[ident], extract_code(sample["reply"]), outcomes.pop(ident)
        if outcomes:
            raise ValueError("Incomplete archive")


def diagnostic(data, inspect, *, extended=False):
    examples = list(archive(data))
    builds = inspect([code for _, _, _, code, _ in examples])
    evidence = []
    for (seed, ident, spec, code, outcome), build in zip(examples, builds, strict=True):
        report = review(spec, code, build)
        if extended:
            report = extend_report(spec, build.get("metrics"), report)
        evidence.append(
            {
                "seed": seed,
                "id": ident,
                "spec_sha256": digest(spec.encode()),
                "archived": outcome,
                "build": report.get("error", "ok"),
                "measured": [c["feature"] for c in report["checks"] if c["status"] != "unknown"],
                "warnings": [c["feature"] for c in report["checks"] if c["status"] == "mismatch"],
                "unused": report["unused_dimensions"],
            }
        )
    return evidence


def summarize(evidence):
    valid = [r for r in evidence if r["build"] == "ok" and r["archived"] in ("ok", "wrong_shape")]
    return {
        "total": len(evidence),
        "archive": dict(Counter(r["archived"] for r in evidence)),
        "rebuilt": dict(Counter(r["build"] for r in evidence)),
        "validity_disagreements": sum(
            (r["build"] == "ok") != (r["archived"] in ("ok", "wrong_shape")) for r in evidence
        ),
        "paired_valid": len(valid),
        "by_grade": {
            grade: {
                "total": len(rows),
                "any_measurement": sum(bool(r["measured"]) for r in rows),
                "mismatch": sum(bool(r["warnings"]) for r in rows),
                "unused": sum(bool(r["unused"]) for r in rows),
                "either": sum(bool(r["warnings"] or r["unused"]) for r in rows),
            }
            for grade in ("wrong_shape", "ok")
            for rows in [[r for r in valid if r["archived"] == grade]]
        },
    }


def main():
    import argparse  # noqa: PLC0415

    from competition.venue.study import app, inspect_distinct  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    examples = list(archive(args.data))
    codes = [entry[3] for entry in examples]
    with app.run():
        builds = inspect_distinct(codes)

    def inspected(sources):
        if sources != codes:
            raise ValueError("Archived program order changed")
        return builds

    for suffix in ("", "-editor"):
        rows = diagnostic(args.data, inspected, extended=bool(suffix))
        write_once(args.output / f"warnings{suffix}.json", rows)
        write_once(args.output / f"coverage{suffix}.json", summarize(rows))


if __name__ == "__main__":
    main()
