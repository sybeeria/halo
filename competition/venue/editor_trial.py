"""Run the all-seed editor replay in the private Linux sandbox, without any model calls."""

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

from competition.venue.study import CODE, app, compare_codes, cpu, mapped


@app.function(**cpu, timeout=1800, max_containers=20)
def exports(pairs):
    sys.path.insert(0, str(CODE))
    from competition.cad.grade import _comparisons  # noqa: PLC0415
    from competition.demo.build import runtime  # noqa: PLC0415

    records = []
    with runtime() as build, _comparisons() as compare:
        for source, reference in pairs:
            result = build(source, artifacts=True, readback=True)
            if result.get("error"):
                records.append({"error": result["error"]})
                continue
            step = base64.b64decode(result["step"], validate=True)
            if not step.startswith(b"ISO-10303-21;") or not result["mesh"]["faces"]:
                raise ValueError("Missing export artifacts")
            records.append(
                {
                    "step_sha256": hashlib.sha256(step).hexdigest(),
                    "metrics": {"step_roundtrip": result["metrics"]["step_roundtrip"]},
                    "grade": compare(base64.b64decode(result["readback"], validate=True), reference, 60),
                }
            )
    return records


def distinct(worker, jobs):
    from competition.eval.study import canonical, digest  # noqa: PLC0415

    keys = [digest(canonical(item)) for item in jobs]
    unique = dict(zip(keys, jobs, strict=True))
    print(f"Checking {len(jobs)} records ({len(unique)} distinct requests)", flush=True)  # noqa: T201
    results = dict(zip(unique, mapped(worker, list(unique.values()), 25), strict=True))
    return [results[key] for key in keys]


def main():
    from competition.eval.editor_trial import run  # noqa: PLC0415
    from competition.eval.study import write_once  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a fresh output file. STEP headers can vary by export time.")
    with app.run():
        report = run(args.data, lambda pairs: distinct(compare_codes, pairs), lambda codes: distinct(exports, codes))
    print(json.dumps(report["summary"], indent=2))  # noqa: T201
    write_once(args.output, report)


if __name__ == "__main__":
    main()
