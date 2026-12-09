"""Shared inference and supervised-training prompt."""

import re

SYSTEM = """Write build123d Python code for the specified mechanical part.
Use millimetres, with Z up and the feature axes and positions as stated.
The grader aligns bounding-box centres by translation, so absolute placement is free.
Assign the finished single solid to result. Reply with one ```python fenced block.

build123d quick reference:
from build123d import *
with BuildPart() as part:
    Box(length, width, height)   # X, Y, Z; centred by default
    with Locations((x, y, z)):
        Cylinder(radius, height, mode=Mode.SUBTRACT)
result = part.part

Cylinder and Cone default to a Z axis. Cone(bottom_radius, top_radius, height)
measures bottom-to-top along local +Z. rotation=(90, 0, 0) turns +Z toward -Y.
align=(Align.CENTER, Align.CENTER, Align.MIN) places the bottom at local z=0.
Mode.ADD is the default. Mode.SUBTRACT cuts the current solid.
Locations accepts several coordinate tuples. GridLocations(dx, dy, nx, ny)
centres a rectangular array. PolarLocations(radius, n) starts at +X.
For a through cut, use a cutter that extends beyond both surfaces.
A blind cut starts at its entry face and ends at its specified floor.

with BuildSketch(Plane.XY.offset(z)):
    SlotOverall(overall_length, width)  # along X, length includes rounded ends
extrude(amount=height, mode=Mode.SUBTRACT)
Other profiles include Circle(radius), Rectangle(x, y), RegularPolygon(radius, 6)
(circumradius by default), and Polygon((x1, y1), ..., align=None).
Plane(origin=..., x_dir=..., z_dir=...) sets a sketch's local axes.
fillet(part.edges().filter_by(Axis.Z), radius=r) rounds vertical straight edges.
chamfer(part.edges().group_by(Axis.Z)[-1], length=d) bevels the highest edges.
Use position, axis, or geometry filters to select only the edges requested.
Algebra mode also works: result = Box(x, y, z) - Pos(dx, dy, dz) * Cylinder(r, h).
"""


def build_messages(item):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": item["spec"]}]


def fenced(code):
    return f"```python\n{code.rstrip()}\n```"


def extract_code(reply: str) -> str | None:
    """Extract the last Python or unlabelled fence."""
    blocks = re.findall(r"^```[ \t]*([^\n`]*?)[ \t]*\r?\n(.*?)^```[ \t]*\r?$", reply, re.MULTILINE | re.DOTALL)
    for language, code in reversed(blocks):
        if language.strip().lower() in {"", "py", "python"}:
            return code.strip() or None
    return None


def sft_messages(item):
    return [*build_messages(item), {"role": "assistant", "content": fenced(item["reference_code"])}]
