"""Mix two independent feature arrays into a fixed-size CAD training set.

Run python -m competition.cad.compose --train train.jsonl --out composed.jsonl
and add --validate to build every new solid. Output is for SFT, without ref_stats.
"""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

from competition.cad.families import recipe
from competition.cad.generate import read_jsonl, variants_for
from competition.cad.geometry import build_reference

STOCK = ("boss_plate", "slotted_plate", "pocket_block", "l_bracket")
FEATURES = ("hole", "slot_x", "slot_y", "pocket", "pad")
TRAIN_ROWS = 7500


def _feature(part, params, side, bracket, rng):
    upright = bracket and rng.choice((False, True))
    vertical = "Z" if upright else "Y"
    face = "upright +Y" if upright else "foot +Z" if bracket else "base +Z"
    kind = rng.choice(FEATURES)
    count = rng.randint(1, 3)
    prefix = "left" if side == "-X" else "right"

    def dimension(name, value):
        key = f"{prefix}_{name}"
        params[key] = part.dimensions[key] = value
        return key

    params[f"{prefix}_feature"] = f"{face} {kind}"
    # Central features end by |X|=15. Arrays reach 14 mm inward from each end
    # of stock >=64 mm long, and 2 + 10 + 4 mm from midspan in >=34 mm clear.
    inset = rng.randint(6, 10)
    shift = rng.randint(-2, 2)
    x = f"{side[0]}(length / 2 - {dimension('inset', inset)})"
    if upright:
        middle, datum = "(height + thickness) / 2", "midway between foot top and upright top"
    elif bracket:
        middle, datum = "(foot_length + thickness) / 2", "midway between upright and toe"
    else:
        middle, datum = "0", "base centre"
    offset = f"{middle} + {dimension('shift', shift)}"
    origin = f"({x}, thickness, {offset})" if upright else f"({x}, {offset}, thickness)"
    normal = ", x_dir=(1, 0, 0), z_dir=(0, 1, 0)" if upright else ""
    plane = f"Plane(origin={origin}{normal})"
    pattern = None
    spacing = ""
    if count > 1:
        pitch = rng.randint(9, 10)
        pattern = f"GridLocations(1, {dimension('pitch', pitch)}, 1, {dimension('count', count)})"
        spacing = f", pitch {pitch} mm along {vertical}"

    width = rng.randint(3, 5)
    size = dimension("size", width)
    amount = "-(thickness + 1)"
    signed_depth = -params["t"]
    if kind == "hole":
        area = math.pi * width**2 / 4
        profile = f"Circle({size} / 2)"
        shape = f"through hole Ø{width} mm"
    elif kind.startswith("slot"):
        length = rng.randint(6, 8)
        area = math.pi * width**2 / 4 + width * (length - width)
        axis, rotation = ("X", "") if kind == "slot_x" else (vertical, ", rotation=90")
        profile = f"SlotOverall({dimension('length', length)}, {size}{rotation})"
        shape = f"through obround slot {length} mm overall along {axis}, {width} mm wide"
    else:
        area = width**2
        depth = rng.randint(1, 3)
        value = dimension("depth", depth)
        amount = value if kind == "pad" else f"-{value}"
        signed_depth = depth if kind == "pad" else -depth
        profile = f"Rectangle({size}, {size})"
        action = f"pad projecting {depth} mm" if kind == "pad" else f"pocket {depth} mm deep"
        shape = f"{width} mm square {action}, sides parallel to X and {vertical}"
    part.prism(profile, plane, amount, pattern=pattern, cut=kind != "pad")
    note = (
        f"On the {face} face, {count} × {shape}{spacing}. "
        f"Group centre {inset} mm in from the {side} edge, {vertical} shift {shift:+} mm from {datum}."
    )
    return note, count * area * signed_depth


def _compose(row, rng, validate):
    family = row["family"]
    params = row["params"].copy()
    part = recipe(family, params["variant"], params.__getitem__)
    params["variant"] = "composed_" + params["variant"]
    sides = rng.sample(("-X", "+X"), 2)
    features = [_feature(part, params, side, family == "l_bracket", rng) for side in sides]
    details, changes = zip(*features, strict=True)
    code = part.code("reference")
    if validate:
        solid = build_reference(code)
        expected = row["ref_stats"]["volume"] + sum(changes)
        if solid is None or not math.isclose(expected, solid.volume, abs_tol=1e-5):
            raise ValueError(f"Invalid solid or unexpected feature volume from {row['id']}")
    digest = hashlib.blake2b(json.dumps(params, sort_keys=True).encode(), digest_size=10)
    return {
        "id": f"{family}-{digest.hexdigest()}",
        "family": family,
        "split": "train",
        "spec": "\n".join([row["spec"], *details]),
        "reference_code": code,
        "params": params,
    }


def compose(rows, *, seed=42, validate=False):
    """Replace a fifth of training rows in place in the sequence, preserving family counts."""
    rows = list(rows)
    allowed = set(variants_for("train"))
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct CAD training rows")
    if any(r["split"] != "train" or (r["family"], r["params"]["variant"]) not in allowed for r in rows):
        raise ValueError("Only original training variants are eligible")
    rng = random.Random(seed)
    indices = [i for i, row in enumerate(rows) if row["family"] in STOCK]
    for i in rng.sample(indices, len(rows) // 5):
        rows[i] = _compose(rows[i], rng, validate)
    return [{k: v for k, v in row.items() if k != "ref_stats"} for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    if args.train.resolve() == args.out.resolve():
        parser.error("Use a separate output for compositions")
    source = list(read_jsonl(args.train))
    if len(source) != TRAIN_ROWS:
        parser.error(f"Expected {TRAIN_ROWS} CAD training rows")
    rows = compose(source, seed=args.seed, validate=args.validate)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
