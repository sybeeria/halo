"""Read a candidate BREP and export a bounded mesh and STEP in a fresh sandbox."""

import base64
import json
import os
import sys
from io import BytesIO

MAX_STEP_BYTES = 2 << 20
MAX_TRIANGLES = 20_000
MAX_VERTICES = 20_000


def main():
    uid, gid, *paths = sys.argv[1:]
    if int(uid) != -1:
        os.setgroups([])
        os.setgid(int(gid))
        os.setuid(int(uid))
    sys.path[:0] = paths

    from OCP.IFSelect import IFSelect_RetDone  # noqa: PLC0415
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer  # noqa: PLC0415

    from competition.cad._candidate import BREP_LIMIT, audit, limits, linux_lockdown, preload  # noqa: PLC0415
    from competition.cad.geometry import read_brep, stats  # noqa: PLC0415

    limits(16)
    preload()
    data = sys.stdin.buffer.read(BREP_LIMIT + 1)
    if len(data) > BREP_LIMIT:
        return 1
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as output:
        os.dup2(2, 1)
        linux_lockdown()
        sys.addaudithook(audit)
        solid = read_brep(data)
        if solid is None:
            return 1
        metrics = stats(solid)
        metrics.pop("face_types")
        metrics["solid_count"] = 1
        vertices, faces = solid.tessellate(max(0.05, max(metrics["bbox"]) / 1000), 0.15)
        if not vertices or not faces or len(vertices) > MAX_VERTICES or len(faces) > MAX_TRIANGLES:
            return 1
        writer = STEPControl_Writer()
        step = BytesIO()
        if writer.Transfer(solid.wrapped, STEPControl_AsIs) != IFSelect_RetDone:
            return 1
        if writer.WriteStream(step) != IFSelect_RetDone or not 0 < step.tell() <= MAX_STEP_BYTES:
            return 1
        json.dump(
            {
                "metrics": metrics,
                "step": base64.b64encode(step.getbuffer()).decode("ascii"),
                "mesh": {
                    "vertices": [[round(value, 6) for value in vertex] for vertex in vertices],
                    "faces": faces,
                },
            },
            output,
            allow_nan=False,
            separators=(",", ":"),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
