"""Rebuild one shipped answer and every slider height with the competition CAD environment.

From the checkout root, run python -m competition.demo.bracket --out /tmp/gallery
"""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from competition.cad.generate import generate
from competition.cad.geometry import read_brep, single_solid, stats
from competition.cad.prompt import extract_code

ARCHIVE = Path("competition/results/shipped/b1-eval_final_600-seed1.json")
ITEM_ID = "l_bracket-ffe57362807b321b061d"
SOURCE_SHA256 = "6ebe211b1e70fc64fcad7c2520454b72d98a738bc3afe7b35225c896d632508c"
HEIGHTS = range(40, 81)

# Cut the angle from stock and locate each bore explicitly, independent of the generated grid.
REFERENCE = """from build123d import Align, Box, Cylinder, Pos
corner = (Align.CENTER, Align.MIN, Align.MIN)
result = Box(99, 44, {height}, align=corner)
result -= Pos(0, 6, 6) * Box(101, 44, {height}, align=corner)
for x in (-16, 0, 16):
    result -= Pos(x, 20, 3) * Cylinder(2, 10)
    result -= Pos(x, 3, 24) * Cylinder(2, 10, rotation=(-90, 0, 0))
"""


def load_answer():
    archive = ARCHIVE.read_bytes()
    evaluation = json.loads(archive)["evaluation"]
    report = evaluation["report"]
    answers = map(json.loads, evaluation["completions"].splitlines())
    (reply,) = (row["reply"] for row in answers if row["id"] == ITEM_ID)
    source = extract_code(reply) + "\n"
    if sha256(source.encode()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Archived bracket source changed. Review the new answer before exporting.")
    item = next(row for row in generate(2026120903, "final", 300) if row["id"] == ITEM_ID)
    proof = {
        "id": ITEM_ID,
        "spec": item["spec"],
        "params": item["params"],
        "archive": str(ARCHIVE),
        "archive_sha256": sha256(archive).hexdigest(),
        "source_sha256": SOURCE_SHA256,
        "matches_dataset_code": source == item["reference_code"],
        "base_model": report["base_model"],
        "checkpoint": Path(report["model"]).name,
        "local_checkpoint_sha256": report["served"]["model"]["local_sha256"],
        "seed": report["seed"],
        "eval_data": report["eval_data"],
        "items_sha256": report["items_sha256"],
        "archived_grade": next(row for row in evaluation["grades"]["results"] if row["id"] == ITEM_ID),
    }
    return source, proof


def at_height(source, height):
    if height not in HEIGHTS or source.count("99, 44, 48, 6") != 1:
        raise ValueError("Expected the original bracket and a supported upright height")
    return source.replace("99, 44, 48, 6", f"99, 44, {height}, 6")


def round_trip(source, height, step, *, expected="ok"):
    # Keep the static site builder independent of the CAD environment.
    from build123d import import_step  # noqa: PLC0415
    from OCP.BRepTools import BRepTools  # noqa: PLC0415
    from OCP.IFSelect import IFSelect_RetDone  # noqa: PLC0415
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer  # noqa: PLC0415

    from competition.cad import _compare, grade  # noqa: PLC0415

    error, data = grade._execute(source, timeout=60)
    if error != "ok":
        raise RuntimeError(f"Sandbox failed with {error}")
    solid = read_brep(data)
    writer = STEPControl_Writer()
    if writer.Transfer(solid.wrapped, STEPControl_AsIs) != IFSelect_RetDone:
        raise RuntimeError("STEP transfer failed")
    if writer.Write(str(step)) != IFSelect_RetDone:
        raise RuntimeError("STEP write failed")
    imported = single_solid(import_step(step), clean=False)
    if imported is None:
        raise ValueError("Expected a single valid solid after STEP import")
    brep = BytesIO()
    BRepTools.Write_s(imported.wrapped, brep)
    metrics = _compare.compare(brep.getvalue(), REFERENCE.format(height=height))
    result = grade._comparison_outcome(0, json.dumps(metrics))
    if result["error_class"] != expected:
        raise ValueError(f"Unexpected STEP comparison at {height} mm: {result}")
    return imported, {"height_mm": height, "bbox_delta_mm": metrics[1], **stats(imported), **result}


def export_example(source, height, out, original=None):
    stem = out / f"bracket-{height}"
    step = stem.with_suffix(".step")
    solid, result = round_trip(source, height, step)
    result["step_sha256"] = sha256(step.read_bytes()).hexdigest()
    vertices, faces = solid.tessellate(0.02, 0.15)
    points = [[round(v, 6) for v in point] for point in vertices]
    if original:
        # STEP may triangulate a plane differently. Preserve connectivity for interpolation.
        lifted = [[x, y, height if z == 48 else z] for x, y, z in original["vertices"]]
        if sorted(points) != sorted(lifted):
            raise ValueError("Edited mesh changed outside the top edge")
        points, faces = lifted, original["faces"]
    mesh = {"vertices": points, "faces": faces}
    stem.with_suffix(".json").write_text(json.dumps(mesh, separators=(",", ":"), allow_nan=False))
    stem.with_suffix(".py").write_text(source)
    return mesh, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    source, proof = load_answer()
    out.mkdir(parents=True, exist_ok=True)
    mesh, proof["original"] = export_example(source, 48, out)
    edited = at_height(source, 62)
    _, proof["edited"] = export_example(edited, 62, out, mesh)
    proof["other_heights"] = [
        export_example(at_height(source, height), height, out, mesh)[1] for height in HEIGHTS if height not in (48, 62)
    ]
    control = edited.replace("4, 20, 24, 16", "4, 20, 24, 15")
    with TemporaryDirectory() as temp:
        _, rejected = round_trip(control, 62, Path(temp) / "pitch-15.step", expected="wrong_shape")
    proof["negative_control"] = {"pitch_mm": 15, **rejected}
    (out / "bracket-proof.json").write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
