"""Independent known-good / known-wrong CAD controls. Every input runs in the normal sandbox."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from competition.cad.drawing import extend_report
from competition.demo.revision import review

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/inspection-pairs.jsonl"
SHA256 = "f039fd87558295eb1219c7aba5d7b8e42eabd76f52d2819f3840905bcbb3094b"


def collect(inspect):
    payload = FIXTURE.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Changed fixture")
    pairs = [json.loads(line) for line in payload.splitlines()]
    if len({p["id"] for p in pairs}) != 30 or list(Counter(p["error_type"] for p in pairs).values()) != [5] * 6:
        raise ValueError("Expected six groups of five")
    jobs = [(p, field) for p in pairs for field in ("correct", "wrong")]
    results = inspect([p[field] for p, field in jobs])
    rows = []
    for (p, field), output in zip(jobs, results, strict=True):
        if output.get("error"):
            raise ValueError(f"Failed control build {p['id']} {field} {output['error']}")
        basic = review(p["spec"], p[field], output)
        complete = extend_report(p["spec"], output["metrics"], basic)
        row = {"id": p["id"], "truth": field, "error_type": p["error_type"]}
        for name, report in (("frozen", basic), ("editor", complete)):
            row[name] = [c["feature"] for c in report["checks"] if c["status"] == "mismatch"]
        rows.append(row)
    return {"sha256": SHA256, "programs": rows}


def main():
    from competition.venue.study import app, inspect_distinct  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with app.run():
        result = collect(inspect_distinct)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
