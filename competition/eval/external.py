"""Materialize fixed, reference-free CAD prompt subsets. See external.md for eligibility and attribution."""

import argparse
import csv
import hashlib
import io
import json
import urllib.request
from pathlib import Path

SOURCES = {
    "cadbench": (
        "FreedomIntelligence/CADBench",
        "62ab9da214eb305d41229a69c91df75b9d4f543e",
        "CADBench.jsonl",
        "1660ff5d8b9131c14d589cc0bb2be856ce7a105719dd89d14af90853e223a02c",
    ),
    "text2cad_bench": (
        "AICAD/Text2CAD-Bench",
        "76428d5fe6efc3daa4ed93d4e8a3e5b8e32939c0",
        "release.csv",
        "e5e1d5102417e5902bd79bfd6e86af5c210b52d82fca7752b877104dcaad4875",
    ),
}
QUOTAS = {"cadbench": {"Simulative": 25, "Wild": 10}, "text2cad_bench": {"L1": 14, "L2": 14, "L3": 7}}

# Prompt-only annotations for the ranked prefixes. UUID prefixes are unique in the pinned CADBench file.
EXCLUSIONS = {
    "cadbench": {
        "sets or scenes": "02713087 9255ae50 66ae2fb5 e1bea9d5 b40c7f15 9826f7ba a85806fe 3ce33aae 78938b97 6d1f6e92 013551f8",
        "comparisons": "abc1c82e ee42b768 27af0061 fd7358c4 0a0d8900 93f8c424 225cfe4e 01532409 b3f89d54 ddf06d34",
        "description or surface graphic": "cc9ebe9d 031021c0 3fe8ca69 a413fce4 813fdc7c",
        "moving or removable pieces": (
            "cbb1c73c 361508a0 42a566ad 6d657dff 91d0ee8e c37ede1a 034492db "
            "d8455bf3 8d9339eb 8ab2c642 17f1ff24 901638db 244a6e69"
        ),
        "animation or Blender-specific": "8bfbf7f7 0679be9f",
    },
    "text2cad_bench": {
        "disjoint bodies": "L1_19 L2_49 L3_26",
        "line contact only": "L1_23 L2_43",
        "surface only": "L3_1",
    },
}


def load_source(family):
    repo, revision, filename, digest = SOURCES[family]
    with urllib.request.urlopen(
        f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}", timeout=60
    ) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {repo}@{revision}/{filename}")
    if family == "cadbench":
        return [json.loads(line) for line in data.splitlines()]
    return list(csv.DictReader(io.StringIO(data.decode("gbk"), newline="")))


def select_prompts(family, rows):
    """Rank source IDs within strata and retain one verbatim instruction per selected part."""
    excluded = {key for keys in EXCLUSIONS[family].values() for key in keys.split()}
    by_id = {}
    for row in rows:
        key = row["id"]
        if key.split("-")[0] in excluded:
            continue
        if family == "cadbench":
            stratum, spec = row["type"], row["instruction"]
        else:
            stratum, spec = key.split("_")[0], row["geo_prompt_en"]
        if not spec.strip() or stratum not in QUOTAS[family]:
            raise ValueError(f"Unexpected prompt or stratum for {family} {key}")
        # L2_40 occurs twice with different wording. Tie-break independently of file order.
        if key not in by_id or spec < by_id[key]["spec"]:
            by_id[key] = {
                "id": f"{family}-{key}",
                "family": family,
                "split": family,
                "source_id": key,
                "stratum": stratum,
                "spec": spec,
            }

    def priority(key):
        return hashlib.sha256(f"halo-cad-v1:{family}:{key}".encode()).digest(), key

    output = []
    for stratum, count in QUOTAS[family].items():
        keys = sorted((key for key, item in by_id.items() if item["stratum"] == stratum), key=priority)
        if len(keys) < count:
            raise ValueError(f"Need {count} {family} {stratum} prompts, found {len(keys)}")
        output.extend(by_id[key] for key in keys[:count])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Destination directory outside the checkout")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for family in SOURCES:
        items = select_prompts(family, load_source(family))
        output = args.out / f"{family}.jsonl"
        output.write_bytes("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items).encode())


if __name__ == "__main__":
    main()
