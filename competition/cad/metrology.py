"""Axis-aligned features of a validated CAD solid, in mm relative to its bounding-box centre."""

from math import isfinite

from build123d import GeomType, Shell, Solid
from OCP.BRepClass3d import BRepClass3d

MAX_FEATURES = 64
MAX_FACES = 512
MAX_EDGES = 2048


def _faces(solid):
    if not isinstance(solid, Solid) or solid.is_empty:
        raise ValueError("Metrology requires one validated Solid")
    # Sealed voids are separate inner shells and have no accessible opening.
    shell = Shell(BRepClass3d.OuterShell_s(solid.wrapped))
    faces = shell.faces()
    if len(faces) > MAX_FACES or len(shell.edges()) > MAX_EDGES:
        raise ValueError("Solid exceeds the metrology topology limit")
    return faces


def _axis(direction):
    for i, component in enumerate(direction):
        if abs(component) >= 1 - 1e-12:
            return i
    return None


def _mm(values):
    if not all(map(isfinite, values)):
        raise ValueError("Non-finite feature measurement")
    return [round(v, 6) or 0.0 for v in values]


def _bores(faces):
    for face in faces:
        if face.geom_type != GeomType.CYLINDER:
            continue
        axis = _axis(face.axis_of_rotation.direction)
        edges = face.edges()
        rings = [e for e in edges if e.geom_type == GeomType.CIRCLE and e.is_closed]
        # A complete cylindrical wall has two circular rims and one seam.
        if axis is None or len(edges) != 3 or len(rings) != 2:
            continue
        a, b = (ring.arc_center for ring in rings)
        center = (a + b) / 2
        if face.normal_at().dot(center - face.position_at(0.5, 0.5)) > 0:
            yield rings, axis, center, (b - a).length, face.radius * 2


def measure(solid: Solid) -> list[dict]:
    """Return each full concave cylindrical section. Stepped or nonplanar ends give through=None."""
    faces = _faces(solid)
    bores = list(_bores(faces))
    if len(bores) > MAX_FEATURES:
        raise ValueError("Too many cylindrical sections")
    rims = {ring for rings, *_ in bores for ring in rings}
    ends = {}
    for face in faces:
        if face.geom_type != GeomType.PLANE:
            continue
        outer = face.outer_wire().edges()
        inner = {edge for wire in face.inner_wires() for edge in wire.edges()}
        # A shoulder joins two sections. Neither section alone describes the entire cut.
        shoulder = len(outer) == 1 and outer[0] in rims
        if shoulder:
            # A projecting island on the floor leaves an annular groove, not a clear bore.
            ends[outer[0]] = "obstructed" if inner - rims else "step" if inner else "floor"
        for edge in inner & rims:
            ends[edge] = "step" if shoulder else "mouth"

    origin = solid.bounding_box().center()
    results = []
    for rings, axis, center, depth, diameter in bores:
        roles = {ends.get(ring) for ring in rings}
        through = None
        if roles == {"mouth"}:
            through = True
        elif roles == {"mouth", "floor"}:
            through = False
        elif "obstructed" in roles or solid.is_inside(center):
            continue
        diameter, depth = _mm([diameter, depth])
        results.append(
            {
                "axis": "XYZ"[axis],
                "center": _mm(center - origin),
                "diameter": diameter,
                "depth": depth,
                "through": through,
            }
        )
    return sorted(results, key=lambda row: (row["axis"], row["center"], row["diameter"]))


def _rectangle(wire):
    edges = wire.edges()
    if len(edges) == 4 and all(e.geom_type == GeomType.LINE and _axis(e.tangent_at()) is not None for e in edges):
        return frozenset(edges)
    return None


def recesses(solid: Solid) -> list[dict]:
    """Return sharp rectangular pockets and windows with a closed planar rim and four intact walls."""
    walls, rims, floors = {}, {}, set()
    for face in _faces(solid):
        if face.geom_type != GeomType.PLANE:
            continue
        normal = face.normal_at()
        axis = _axis(normal)
        if axis is None:
            continue
        holes = face.inner_wires()
        for wire in holes:
            if rim := _rectangle(wire):
                rims[rim] = (axis, wire.bounding_box())
        if not holes and (rect := _rectangle(face.outer_wire())):
            floors.add(rect)
            for edge in rect:
                # At a closed rim only the wall, never the perforated end face, is a rectangle.
                walls[edge] = (normal, rect)

    origin = solid.bounding_box().center()
    results = []
    seen = set()
    for rim, (axis, box) in rims.items():
        if rim in seen or not rim <= walls.keys():
            continue
        back = set()
        for edge in rim:
            normal, rect = walls[edge]
            if normal.dot(box.center() - edge.center()) <= 0:
                break
            for other in rect - {edge}:
                if _axis(other.tangent_at()) != axis:
                    back.add(other)
        opposite = frozenset(back)
        if opposite not in floors and opposite not in rims:
            continue
        seen.add(opposite)
        bounds = box.add(next(iter(opposite)).bounding_box())
        results.append({"axis": "XYZ"[axis], "center": _mm(bounds.center() - origin), "size": _mm(bounds.size)})
        if len(results) > MAX_FEATURES:
            raise ValueError("Too many rectangular recesses")
    return sorted(results, key=lambda row: (row["axis"], row["center"], row["size"]))
