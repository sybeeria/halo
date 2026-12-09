"""Exercise a fresh GPU container and two warm requests through the Space client."""

# ruff: noqa: T201

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from competition.demo.space.app import EXAMPLE_SEED, EXAMPLES, format_result, request_part  # noqa: E402

FAILURE = (
    "For a CAD validation dry run, make a rectangular solid 20 mm on each axis, "
    "then completely remove its material with a concentric 40 mm cube. "
    "Return the empty difference as result."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = [
        ("cold", EXAMPLES["Counterbored washer"], True, True),
        ("warm", EXAMPLES["Slotted plate"], False, True),
        ("warm_failure", FAILURE, False, False),
    ]
    rows = []
    for case, spec, cold, success in cases:
        started = time.perf_counter()
        result = request_part(spec, EXAMPLE_SEED)
        code, image, step, measurements, status = format_result(result)
        elapsed = time.perf_counter() - started
        summary = {
            "case": case,
            "client_s": round(elapsed, 3),
            "server": result.get("timing"),
            "error": result.get("error"),
            "metrics": result.get("metrics"),
            "status": status,
        }
        rows.append(summary)
        args.out.write_text(json.dumps(rows, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
        assert result["timing"]["cold"] is cold, summary
        assert bool(code), summary
        if success:
            bounds = (62, 62, 7) if cold else (108, 69, 5)
            assert all(abs(a - b) < 0.01 for a, b in zip(result["metrics"]["bbox"], bounds, strict=True)), summary
            assert result["metrics"]["solid_count"] == 1 and result["metrics"]["volume"] > 0, summary
            assert image.size == (720, 540) and image.getcolors(maxcolors=1) is None, summary
            assert Path(step).read_bytes().startswith(b"ISO-10303-21;"), summary
            assert measurements and "Solid count  1" in measurements, summary
        else:
            assert result.get("error") in {"invalid_solid", "exception", "no_result"}, summary
            assert image is step is measurements is None, summary


if __name__ == "__main__":
    main()
