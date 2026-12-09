"""Generate deterministic mechanical parts and audit split overlap."""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from .families import RANGES, VARIANTS, recipe
from .geometry import build_reference, stats

FROZEN_EVAL = ("dev", "final", "final_unseen")
SPLITS = ("train", *FROZEN_EVAL, "final_blind", "fresh")
V2_TRAIN_COUNT = 6000
TRAIN_ADDITIONS = {
    ("plate", "trapezoid_pair"),
    ("flange", "clocked_flat_six"),
    ("l_bracket", "upright_slots"),
    ("enclosure", "one_drilled"),
    ("slotted_plate", "single_y"),
    ("boss_plate", "tapered_through"),
}
# This parameter is exactly one bounding-box extent in every variant of its family.
EVAL_EXTENT = {
    "plate": "x",
    "flange": "d",
    "l_bracket": "x",
    "spacer": "height",
    "washer": "d",
    "enclosure": "x",
    "shaft": "d1",
    "pocket_block": "x",
    "slotted_plate": "x",
    "hole_plate": "x",
    "boss_plate": "x",
}
FINISH_PARAMS = {"edge", "bevel"}


def variants_for(split):
    if split == "fresh":
        return tuple((family, variant) for name in FROZEN_EVAL for family, variant in variants_for(name))
    i = SPLITS.index(split)
    return tuple((family, variant) for family, groups in VARIANTS.items() if i < len(groups) for variant in groups[i])


def mask_spec(spec):
    return re.sub(r"[+-]?\d+(?:\.\d+)?", "#", " ".join(spec.lower().split()))


def _identity(item):
    return item["family"], item["params"]["variant"]


def base_signature(item):
    return item["family"], tuple(
        sorted((key, value) for key, value in item["params"].items() if key not in FINISH_PARAMS | {"variant"})
    )


def _signature_distance(family, a, b):
    keys = sorted(a.keys() | b.keys())
    return sum(
        min(1, abs(a[key] - b[key]) / max(1, RANGES[family][key][1] - RANGES[family][key][0]))
        if key in a and key in b
        else 1
        for key in keys
    ) / max(1, len(keys))


def _nearest_specs(train, evaluation):
    import numpy as np  # noqa: PLC0415
    from scipy.sparse import csr_matrix  # noqa: PLC0415

    def grams(row):
        spec = " ".join(row["spec"].lower().split())
        return {spec[i : i + 5] for i in range(len(spec) - 4)}

    vocabulary = {}

    def matrix(rows, extend=False):
        indices, offsets, sizes = [], [0], []
        for row in rows:
            terms = grams(row)
            if extend:
                indices.extend(vocabulary.setdefault(term, len(vocabulary)) for term in sorted(terms))
            else:
                indices.extend(vocabulary[term] for term in terms if term in vocabulary)
            offsets.append(len(indices))
            sizes.append(len(terms))
        shape = (len(rows), len(vocabulary))
        return csr_matrix((np.ones(len(indices), dtype=np.int32), indices, offsets), shape=shape), np.array(sizes)

    train_matrix, train_sizes = matrix(train, extend=True)
    train_transpose = train_matrix.T.tocsr()
    for start in range(0, len(evaluation), 64):
        query, query_sizes = matrix(evaluation[start : start + 64])
        intersections = (query @ train_transpose).toarray()
        unions = query_sizes[:, None] + train_sizes - intersections
        scores = np.divide(intersections, unions, out=np.ones_like(unions, dtype=float), where=unions > 0)
        for row in scores:
            index = int(row.argmax())
            yield {"train_id": train[index]["id"], "jaccard": float(row[index])}


def _distribution(values):
    values = sorted(values)
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        **{
            label: values[round((len(values) - 1) * q)]
            for label, q in (("min", 0), ("p50", 0.5), ("p90", 0.9), ("p99", 0.99), ("max", 1))
        },
    }


def dedupe_report(train, evaluation):
    train = sorted(train, key=lambda row: row["id"])
    evaluation = list(evaluation)
    groups = {}
    for row in train:
        family, signature = base_signature(row)
        groups.setdefault(family, []).append((row["id"], dict(signature)))
    nearest = []
    specs = _nearest_specs(train, evaluation) if train else [None] * len(evaluation)
    for row, spec in zip(evaluation, specs, strict=True):
        family, signature = base_signature(row)
        signature = dict(signature)
        match = min(
            ((_signature_distance(family, signature, other), uid) for uid, other in groups.get(family, ())),
            default=None,
        )
        nearest.append(
            {
                "eval_id": row["id"],
                "spec_5gram": spec,
                "signature": (
                    {"train_id": match[1], "distance": match[0], "same_family": True}
                    if match is not None
                    else {"train_id": train[0]["id"], "distance": 1.0, "same_family": False}
                    if train
                    else None
                ),
            }
        )
    return {
        "masked_spec_overlap": len(
            {mask_spec(row["spec"]) for row in train} & {mask_spec(row["spec"]) for row in evaluation}
        ),
        "geometry_id_overlap": len({row["id"] for row in train} & {row["id"] for row in evaluation}),
        "feature_variant_overlap": len({_identity(row) for row in train} & {_identity(row) for row in evaluation}),
        "base_signature_overlap": len(
            {base_signature(row) for row in train} & {base_signature(row) for row in evaluation}
        ),
        "nearest_distributions": {
            "spec_5gram_jaccard": _distribution(row["spec_5gram"]["jaccard"] for row in nearest if row["spec_5gram"]),
            "signature_distance": _distribution(row["signature"]["distance"] for row in nearest if row["signature"]),
        },
        "nearest": nearest,
    }


def _spec(details, style):
    if style == 0:
        return " ".join(details)
    if style == 1:
        return "Model this part from the following drawing notes.\n" + "\n".join(f"- {line}" for line in details)
    return (
        " ".join([details[0], "Include all of the following machining and construction details:", *details[1:]])
        if len(details) > 1
        else f"Use this mechanical drawing description. {details[0]}"
    )


def make_item(family, variant, split, rng, *, partition_fresh=False):
    params = {"variant": variant}

    def draw(key):
        if key not in params:
            lo, hi = RANGES[family][key]
            value = rng.randint(lo, hi)
            if partition_fresh and split != "train" and key == EVAL_EXTENT.get(family):
                value = hi + 2 + (value - lo) // 3
            params[key] = value
        return params[key]

    part = recipe(family, variant, draw)
    if variant == "c_channel" and 2 * (params["t"] + params["lip"]) >= params["y"]:
        return None
    geometry = json.dumps(params, sort_keys=True).encode()
    digest = hashlib.blake2b(geometry, digest_size=10).digest()
    # Keep the same integer dimensions and feature variants across eval sets
    # while giving fresh generation its own parameter combinations.
    if partition_fresh and split != "train" and (digest[0] < 64) != (split == "fresh"):
        return None
    code = part.code("reference")
    result = build_reference(code)
    if result is None:
        return None
    uid = f"{family}-{digest.hex()}"
    # Consume the legacy style draw so the parameter stream stays replayable.
    legacy_style = rng.randrange(3)
    if split == "train":
        wording_rng = random.Random(f"cad-v3:wording:{uid}")
        spec = _spec([wording_rng.choice(options) for options in part.phrasings], wording_rng.randrange(3))
    else:
        spec = _spec(part.details, legacy_style)
    return {
        "id": uid,
        "family": family,
        "split": split,
        "spec": spec,
        "reference_code": code,
        "params": params,
        "ref_stats": stats(result),
    }


def generate(seed, split, n):
    if n < 0:
        raise ValueError("Item count must be non-negative")
    choices = variants_for(split)
    ids = set()
    if split == "train":
        original = tuple(choice for choice in choices if choice not in TRAIN_ADDITIONS)
        added = tuple(choice for choice in choices if choice in TRAIN_ADDITIONS)
        yield from _generate(f"cad-v1:{split}:{seed}", split, original, min(n, V2_TRAIN_COUNT), ids)
        yield from _generate(f"cad-v3:train-additions:{seed}", split, added, max(0, n - V2_TRAIN_COUNT), ids)
    else:
        version = "cad-v3" if split == "final_blind" else "cad-v1"
        yield from _generate(f"{version}:{split}:{seed}", split, choices, n, ids)


def _generate(seed, split, choices, n, ids):
    rng = random.Random(seed)
    choices = list(choices)
    for i in range(n):
        if i % len(choices) == 0:
            rng.shuffle(choices)
        family, variant = choices[i % len(choices)]
        for _ in range(1000):
            row = make_item(family, variant, split, rng, partition_fresh=True)
            if row is not None and row["id"] not in ids:
                ids.add(row["id"])
                yield row
                break
        else:
            raise ValueError(f"Could not draw a new valid {family}/{variant} after 1000 tries")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dedupe-against", type=Path, help="Training JSONL to compare against eval output")
    args = parser.parse_args()
    if args.n < 0:
        parser.error("--n must be non-negative")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as stream:
        for row in generate(args.seed, args.split, args.n):
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    if args.dedupe_against:
        overlap = dedupe_report(read_jsonl(args.dedupe_against), read_jsonl(args.out))
        print(json.dumps(overlap, sort_keys=True))  # noqa: T201
        if any(value for key, value in overlap.items() if key.endswith("_overlap")):
            parser.exit(1, "Train/eval overlap detected\n")


if __name__ == "__main__":
    main()
