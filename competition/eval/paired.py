"""Recount the paired checkpoint comparison and general regression screens."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

RESULTS = Path(__file__).resolve().parents[1] / "results"


def compare(base, candidate):
    if len(base) < 2 or any(type(x) is not bool for x in [*base, *candidate]):
        raise ValueError("Expected paired boolean decisions")
    differences = [b - a for a, b in zip(base, candidate, strict=True)]
    wins, losses = differences.count(1), differences.count(-1)
    discordant = wins + losses
    probability = sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / 2**discordant
    return {
        "items": len(base),
        "base": sum(base),
        "candidate": sum(candidate),
        "wins": wins,
        "losses": losses,
        "delta_pp": 100 * mean(differences),
        "paired_se_pp": 100 * stdev(differences) / math.sqrt(len(base)),
        "sign_p": min(1.0, 2 * probability),
    }


def dev(candidate):
    frozen = json.loads((RESULTS / "challenger/protocol.json").read_text())
    ids, scores, settings = [], [], []
    for path in (RESULTS / "checkpoint-choice/cad-b1-dev.json", candidate):
        evaluation = json.loads(path.read_text())["evaluation"]
        report = evaluation["report"]
        rows = evaluation["grades"]["results"]
        ids.append([row["id"] for row in rows])
        if (
            report["items_sha256"] != frozen["dev_sha256"]
            or report["seed"] != frozen["dev_seed"]
            or report["samples_per_item"] != 1
            or len(set(ids[-1])) != len(rows)
            or len(rows) != frozen["dev_items"]
        ):
            raise ValueError("Unexpected development cohort")
        settings.append((report["base_model"], report["decoding"]))
        scores.append([row["passed"] for row in rows])
    if ids[0] != ids[1] or settings[0] != settings[1] or sum(scores[0]) != frozen["b1_passes"]:
        raise ValueError("Development runs disagree on IDs, decoding or baseline")
    paired = compare(*scores)
    paired["requires_general_screen"] = paired["delta_pp"] >= 5 and paired["sign_p"] < 0.05
    return paired


def general(base, candidate):
    report = json.loads(candidate.read_text())["evaluation"]["report"]
    if base.suffix == ".tsv":
        reference = {}
        for line in base.read_text().splitlines():
            name, digest, bits = line.split("\t")
            if set(bits) - {"1", "0"}:
                raise ValueError("Malformed correctness vector")
            reference[name] = digest, None, [bit == "1" for bit in bits]
        if report.get("no_system_prompt", False):
            raise ValueError("Historical vectors require the system prompt")
    else:
        original = json.loads(base.read_text())["evaluation"]["report"]
        if any(original.get(k, False) != report.get(k, False) for k in ("no_system_prompt", "seed", "sample_seed")):
            raise ValueError("Prompt mode or seed mismatch")
        reference = {
            name: (data["sample_sha256"], [r["id"] for r in data["results"]], [r["correct"] for r in data["results"]])
            for name, data in original["categories"].items()
        }
    if reference.keys() != report["categories"].keys() or len(reference) != 4:
        raise ValueError("Expected four matching screens")
    result = {}
    for name, (digest, ids, bits) in reference.items():
        category = report["categories"][name]
        if digest != category["sample_sha256"] or (ids is not None and ids != [r["id"] for r in category["results"]]):
            raise ValueError(f"Sample mismatch for {name}")
        row = compare(bits, [r["correct"] for r in category["results"]])
        row["allowed_drop_pp"] = max(5, 2 * row["paired_se_pp"])
        row["passed"] = row["delta_pp"] >= -row["allowed_drop_pp"]
        result[name] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, help="Development evaluation to compare against B1")
    parser.add_argument("--general", type=Path, nargs=2, metavar=("BASE", "CANDIDATE"))
    args = parser.parse_args()
    result = {}
    if args.dev:
        result["dev"] = dev(args.dev)
    if args.general:
        result["general"] = general(*args.general)
    if not result:
        for name in ("mix-base-correctness.tsv", "general-base-seed1.json"):
            result[name] = general(RESULTS / "base" / name, RESULTS / "shipped/general-b1-seed1.json")
    print(json.dumps(result, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
