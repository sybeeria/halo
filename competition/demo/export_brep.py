"""Inspect an isolated model program, exporting only bounded artifacts on request."""

import base64
import contextlib
import json
import os
import sys
import tempfile
from io import BytesIO
from math import isclose

MAX_STEP_BYTES = 2 << 20
MAX_TRIANGLES = 20_000
MAX_VERTICES = 20_000


def _closed(solid):
    from OCP.BRep import BRep_Tool  # noqa: PLC0415

    shells = solid.shells() if solid is not None else []
    return bool(shells) and all(BRep_Tool.IsClosed_s(shell.wrapped) for shell in shells)


def _step(solid, original):
    from build123d import Compound  # noqa: PLC0415
    from OCP.IFSelect import IFSelect_RetDone  # noqa: PLC0415
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer  # noqa: PLC0415

    from competition.cad.geometry import single_solid, stats  # noqa: PLC0415

    writer = STEPControl_Writer()
    stream = BytesIO()
    if writer.Transfer(solid.wrapped, STEPControl_AsIs) != IFSelect_RetDone:
        return None
    if writer.WriteStream(stream) != IFSelect_RetDone or not 0 < stream.tell() <= MAX_STEP_BYTES:
        return None
    reader = STEPControl_Reader()
    stream.seek(0)
    if reader.ReadStream("part.step", stream) != IFSelect_RetDone or reader.TransferRoots() != 1:
        return None
    imported = single_solid(Compound.cast(reader.OneShape()))
    if not _closed(imported):
        return None
    result = stats(imported)
    if not isclose(original["volume"], result["volume"], rel_tol=1e-5, abs_tol=1e-5):
        return None
    if any(abs(a - b) > 0.001 for a, b in zip(original["bbox"], result["bbox"], strict=True)):
        return None
    return base64.b64encode(stream.getbuffer()).decode("ascii"), imported


def inspect_brep(data, artifacts, readback=False):
    from OCP.BRepTools import BRepTools  # noqa: PLC0415

    from competition.cad.geometry import read_brep, stats  # noqa: PLC0415
    from competition.cad.metrology import measure, recesses  # noqa: PLC0415

    solid = read_brep(data)
    if not _closed(solid):
        return {"error": "invalid_solid"}
    metrics = stats(solid)
    metrics.pop("face_types")
    metrics.update(solid_count=1, closed=True)
    for name, detect in (("bores", measure), ("recesses", recesses)):
        try:
            metrics[name] = detect(solid)
        except (ValueError, RuntimeError, ArithmeticError):
            # Too complex to measure is different from an observed count of zero.
            metrics[name] = None
    if not artifacts:
        return {"metrics": metrics}
    vertices, faces = solid.tessellate(max(0.05, max(metrics["bbox"]) / 1000), 0.15)
    if not vertices or not faces or len(vertices) > MAX_VERTICES or len(faces) > MAX_TRIANGLES:
        return {"error": "mesh_limit"}
    result = _step(solid, metrics)
    if not result:
        return {"error": "step_failed"}
    step, imported = result
    metrics["step_roundtrip"] = True
    output = {
        "metrics": metrics,
        "step": step,
        "mesh": {"vertices": [[round(value, 6) for value in vertex] for vertex in vertices], "faces": faces},
    }
    if readback:
        # Only the offline trial sends the re-imported geometry to a separate comparison worker.
        buffer = BytesIO()
        BRepTools.Write_s(imported.wrapped, buffer)
        output["readback"] = base64.b64encode(buffer.getbuffer()).decode("ascii")
    return output


def _inspect_child(data, artifacts, readback):
    from competition.cad._candidate import BREP_LIMIT, audit, limits, linux_lockdown, wait_for  # noqa: PLC0415

    # The candidate cannot write into this process. Treat its BREP as untrusted too.
    with tempfile.TemporaryFile() as result:
        pid = os.fork()
        if pid == 0:
            try:
                with open("/dev/null", "r+b") as discard:
                    for fd in (0, 1, 2):
                        os.dup2(discard.fileno(), fd)
                for fd in map(int, os.listdir("/proc/self/fd")):
                    if fd > 2 and fd != result.fileno():
                        with contextlib.suppress(OSError):
                            os.close(fd)
                limits(16)
                linux_lockdown()
                sys.addaudithook(audit)
                output = inspect_brep(data, artifacts, readback)
                encoded = json.dumps(output, allow_nan=False, separators=(",", ":")).encode()
                if len(encoded) > BREP_LIMIT:
                    os._exit(1)
                result.write(encoded)
                result.flush()
            except BaseException:
                os._exit(1)
            os._exit(0)
        status = wait_for(pid, 16)
        if status:
            return {"error": "inspection_failed"}
        result.seek(0)
        return json.loads(result.read(BREP_LIMIT))


def main():
    uid, gid, *paths = sys.argv[1:]
    if int(uid) != -1:
        os.setgroups([])
        os.setgid(int(gid))
        os.setuid(int(uid))
    sys.path[:0] = paths
    from OCP import IFSelect, STEPControl  # noqa: F401, PLC0415

    from competition.cad import geometry, metrology  # noqa: F401, PLC0415
    from competition.cad._candidate import preload, run_batch_job  # noqa: PLC0415
    from competition.cad.grade import EXIT_ERRORS, SOURCE_LIMIT, _checked_brep  # noqa: PLC0415

    with os.fdopen(os.dup(1), "w", encoding="utf-8") as output:
        os.dup2(2, 1)
        runtime = preload()
        print("ready", file=output, flush=True)  # noqa: T201
        for line in sys.stdin:
            source, artifacts, readback = json.loads(line)
            if not source or len(source.encode()) > SOURCE_LIMIT:
                record = {"error": "no_code"}
            else:
                status, data = run_batch_job(source, 60, runtime)
                if status:
                    record = {"error": EXIT_ERRORS.get(status, "exception")}
                elif _checked_brep(data)[0] != "ok":
                    record = {"error": "invalid_solid"}
                else:
                    record = _inspect_child(data, artifacts, readback)
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=output, flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
