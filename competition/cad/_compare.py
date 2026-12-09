"""Trusted comparison supervisor. Each BREP is parsed only in its forked child."""

import base64
import json
import math
import os
import resource
import sys
import tempfile
from io import BytesIO

from ._candidate import preload, wait_for
from .geometry import build_reference, read_brep

BBOX_TOL_MM = 0.01
BOUNDARY_TOL_MM = 0.02
IOU_MIN = 0.9999


def _samples(solid):
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface  # noqa: PLC0415
    from OCP.BRepClass import BRepClass_FaceClassifier  # noqa: PLC0415
    from OCP.gp import gp_Pnt2d  # noqa: PLC0415
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON  # noqa: PLC0415

    for face in solid.faces():
        surface = BRepAdaptor_Surface(face.wrapped)
        u_min, u_max = surface.FirstUParameter(), surface.LastUParameter()
        v_min, v_max = surface.FirstVParameter(), surface.LastVParameter()
        found = False
        for i in range(10):
            u = u_min + (u_max - u_min) * (i + 0.5) / 10
            for j in range(10):
                v = v_min + (v_max - v_min) * (j + 0.5) / 10
                if BRepClass_FaceClassifier(face.wrapped, gp_Pnt2d(u, v), 1e-9).State() in (TopAbs_IN, TopAbs_ON):
                    found = True
                    yield surface.Value(u, v)
        if not found:
            yield face.interior_point().to_pnt()

    for edge in solid.edges():
        curve = BRepAdaptor_Curve(edge.wrapped)
        low, high = curve.FirstParameter(), curve.LastParameter()
        for i in range(9):
            yield curve.Value(low + (high - low) * i / 8)


def _direction(source, target):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex  # noqa: PLC0415
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape  # noqa: PLC0415

    distance = BRepExtrema_DistShapeShape()
    distance.LoadS2(_boundary(target))
    maximum = 0.0
    hits = total = 0
    for point in _samples(source):
        distance.LoadS1(BRepBuilderAPI_MakeVertex(point).Vertex())
        if not distance.Perform() or not distance.IsDone():
            raise ValueError("CAD boundary distance failed")
        delta = distance.Value()
        if not math.isfinite(delta):
            raise ValueError("Non-finite CAD boundary distance")
        maximum = max(maximum, delta)
        hits += delta <= BOUNDARY_TOL_MM
        total += 1
    return maximum, hits / total


def _boundary(solid):
    from build123d import Compound  # noqa: PLC0415

    shells = solid.shells()
    return shells[0].wrapped if len(shells) == 1 else Compound(children=shells).wrapped


def _volume(solid):
    from OCP.BRepGProp import BRepGProp  # noqa: PLC0415
    from OCP.GProp import GProp_GProps  # noqa: PLC0415

    properties = GProp_GProps()
    # The default non-adaptive integration can mismeasure curved B-spline faces.
    BRepGProp.VolumeProperties_s(solid.wrapped, properties, 1e-9)
    return properties.Mass()


def compare(data, source):
    from OCP.BRepTools import BRepTools  # noqa: PLC0415

    reference = build_reference(source, clean=False)
    if reference is None:
        raise ValueError("Invalid trusted CAD reference")
    serialized = BytesIO()
    BRepTools.Write_s(reference.wrapped, serialized)
    if data == serialized.getbuffer():
        return [1.0, 0.0, 0.0, 1.0]

    candidate = read_brep(data)
    if candidate is None:
        return None
    reference = reference.clean()
    ref_box, candidate_box = reference.bounding_box(), candidate.bounding_box()
    candidate = candidate.translate(ref_box.center() - candidate_box.center())
    bbox_delta = max(abs(a - b) for a, b in zip(ref_box.size, candidate_box.size, strict=True))
    common = reference & candidate
    intersection = _volume(common) if common is not None else 0.0
    ref_volume, cand_volume = _volume(reference), _volume(candidate)
    if not all(math.isfinite(value) for value in (intersection, ref_volume, cand_volume)):
        return None
    if min(ref_volume, cand_volume) <= 0:
        return None
    intersection = max(0.0, min(intersection, ref_volume, cand_volume))
    union = ref_volume + cand_volume - intersection
    if not math.isfinite(union):
        return None
    iou = intersection / union
    ref_max, ref_agreement = _direction(reference, candidate)
    cand_max, cand_agreement = _direction(candidate, reference)
    return [iou, bbox_delta, max(ref_max, cand_max), ref_agreement * cand_agreement]


def _job(data, source, timeout, writer):
    with tempfile.TemporaryFile() as output:
        pid = os.fork()
        if pid == 0:
            try:
                writer.close()
                sys.stdin.close()
                cpu = math.ceil(timeout)
                resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
                if sys.platform == "linux":
                    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
                result = compare(data, source)
                output.write(json.dumps(result, allow_nan=False).encode())
                output.flush()
            except BaseException:
                os._exit(1)
            os._exit(0)
        status = wait_for(pid, timeout, monitor_memory=sys.platform == "darwin")
        output.seek(0)
        return status, output.read(4096).decode(errors="replace")


def main():
    writer = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    preload()
    print("ready", file=writer, flush=True)  # noqa: T201
    for line in sys.stdin:
        encoded, source, timeout = json.loads(line)
        result = _job(base64.b64decode(encoded, validate=True), source, timeout, writer)
        print(json.dumps(result), file=writer, flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
