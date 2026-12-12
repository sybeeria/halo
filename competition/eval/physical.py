"""Supplementary reconstructions from AICAD/Text2CAD-Bench prompts (CC BY 4.0).

https://huggingface.co/datasets/AICAD/Text2CAD-Bench
The reference solids are independently authored. No official STEP data or scores.
"""

import argparse
import hashlib
import json
from pathlib import Path

from competition.cad.geometry import build_reference, stats

L1_SHA256 = "a0bcc1a128fbdc28ece0beda067441f2de16958facfe91394f93e7cd09f5fc0f"

excluded = {
    "L1_33": "The half-channel opening has no specified orientation around its axis.",
    "L1_57": "Three concave notch edges meet and the R4 fillet edge selection is ambiguous.",
    "L1_20": "The front-to-rear slope could span 80 mm along X or 40 mm along Y.",
}

# Only these trusted literals enter build_reference. Prompt text stays data.
profiles = {
    "L1_14": """
result = Pos(Z=10) * Cylinder(25, 20) + Pos(Z=40) * Cone(25, 0, 40)
""",
    "L1_52": """
profile = RectangleRounded(120, 50, 4) - SlotOverall(80, 18)
result = extrude(profile, amount=6)
""",
    # The flat step specified in the text implies a counterbore.
    "L1_25": """
result = Pos(Z=20) * Cylinder(20, 40) - Cylinder(5, 100) - Pos(Z=35) * Cylinder(10, 10)
""",
    "L1_54": """
result = Sphere(25) - Cylinder(7, 60)
""",
    "L1_16": """
result = Pos(Z=5) * Box(120, 40, 10)
for x in (-40, 40):
    result -= Pos(X=x) * Cylinder(5, 30)
""",
    "L1_53": """
body = extrude(Ellipse(40, 25), amount=25)
body = chamfer(body.faces().sort_by(Axis.Z)[-1].edges(), length=0.8)
result = body - Pos(X=10) * Cylinder(8, 60)
""",
    "L1_30": """
result = Pos(Z=30) * (Cylinder(15, 60) - Rot(X=90) * Cylinder(5, 40))
""",
    "L1_28": """
result = Box(60, 60, 60) - Sphere(30.5)
""",
    "L1_36": """
result = Pos(Z=10) * (Cylinder(40, 20) - Pos(X=10) * Cylinder(20, 30))
""",
    "L1_60": """
result = Pos(Z=6) * Cylinder(50, 12)
hole = Cylinder(5, 30) + Pos(Z=11.6) * Cone(5, 5.8, 0.8)
for x, y in ((35, 0), (0, 35), (-35, 0), (0, -35)):
    result -= Pos(x, y) * hole
""",
    "L1_29": """
result = Pos(Z=5) * Cylinder(30, 10) + Pos(Z=15) * Cylinder(20, 10) + Pos(Z=25) * Cylinder(10, 10)
""",
}


def build_row(prompt):
    source_id = prompt["source_id"]
    code = "from build123d import *\n" + profiles[source_id]
    solid = build_reference(code)
    if solid is None:
        raise ValueError(f"Invalid reference solid for {source_id}")
    return {
        **prompt,
        "reference_code": code,
        "ref_stats": stats(solid),
        "params": {"source_id": source_id, "stratum": "L1"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.prompts.resolve() == args.out.resolve():
        parser.error("Choose a separate output file")
    rows = map(json.loads, args.prompts.read_text(encoding="utf-8").splitlines())
    level = [row for row in rows if row["stratum"] == "L1"]
    if hashlib.sha256(json.dumps(level, sort_keys=True).encode()).hexdigest() != L1_SHA256:
        parser.error("L1 prompts or order changed. Supply the frozen Text2CAD-Bench sample")
    audit = [build_row(row) for row in level if row["source_id"] not in excluded]
    # Kernel integrations can differ in the last decimal across platforms. The scorer uses the program.
    for row in audit:
        del row["ref_stats"]
    args.out.write_text("".join(json.dumps(row) + "\n" for row in audit), encoding="utf-8")
    for key, reason in excluded.items():
        print(key, reason)  # noqa: T201


if __name__ == "__main__":
    main()
