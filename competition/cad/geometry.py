"""Trusted geometry primitives shared by data generation and evaluation."""

from collections import Counter
from io import BytesIO
from math import isfinite

from ._candidate import sole_solid


def build_reference(source, *, clean=True):
    namespace = {"__name__": "__cad_reference__"}
    exec(compile(source, "<reference>", "exec"), namespace)
    return single_solid(namespace.get("result"), clean=clean)


def single_solid(shape, *, clean=True):
    from build123d import BuildPart, Shape, Solid  # noqa: PLC0415
    from OCP.TopoDS import TopoDS, TopoDS_Iterator  # noqa: PLC0415

    if isinstance(shape, BuildPart):
        shape = shape.part
    if not isinstance(shape, Shape) or shape.wrapped is None:
        return None
    wrapped = sole_solid(shape.wrapped, TopoDS_Iterator)
    if wrapped is None:
        return None
    solid = Solid(TopoDS.Solid(wrapped))
    if not solid.is_valid or not isfinite(solid.volume) or solid.volume <= 0:
        return None
    return solid.clean() if clean else solid


def face_types(solid):
    return dict(sorted(Counter(face.geom_type.name for face in solid.faces()).items()))


def stats(solid):
    size = tuple(solid.bounding_box().size)
    if any(not isfinite(dimension) or dimension <= 0 for dimension in size):
        raise ValueError("Reference bounding box is not finite and positive")
    return {"volume": round(solid.volume, 9), "bbox": [round(dim, 9) for dim in size], "face_types": face_types(solid)}


def read_brep(data):
    from build123d import Solid  # noqa: PLC0415
    from OCP.BRep import BRep_Builder  # noqa: PLC0415
    from OCP.BRepTools import BRepTools  # noqa: PLC0415
    from OCP.TopoDS import TopoDS, TopoDS_Shape  # noqa: PLC0415

    if not data.startswith(b"\nCASCADE Topology V"):
        return None
    shape = TopoDS_Shape()
    BRepTools.Read_s(shape, BytesIO(data), BRep_Builder())
    if shape.IsNull() or shape.ShapeType().name != "TopAbs_SOLID":
        return None
    return single_solid(Solid(TopoDS.Solid(shape)))
