"""Fixed independent CAD assessment. Regenerate with python -m competition.cad.holdout OUTPUT."""

import argparse
import hashlib
import json
from collections.abc import Callable
from inspect import signature
from math import isclose, pi
from pathlib import Path

from competition.cad.geometry import build_reference, stats
from competition.eval.cad_eval import write_jsonl


def v_support(x, y, z, mouth, depth):
    section = [(-x / 2, 0), (x / 2, 0), (x / 2, z), (mouth / 2, z), (0, z - depth), (-mouth / 2, z), (-x / 2, z)]
    code = f"""with BuildPart() as p:
    with BuildSketch(Plane.XZ):
        Polygon(*{section}, align=None)
    extrude(amount={y})
result = p.part"""
    return code, (x, y, z), y * (x * z - mouth * depth / 2)


def tee_rail(length, width, height, web, cap):
    code = (
        f"""result = Box({length}, {web}, {height - cap}) + Pos(0, 0, {height / 2}) * Box({length}, {width}, {cap})"""
    )
    return code, (length, width, height), length * (width * cap + web * (height - cap))


def eye_link(pitch, width, z, left, right):
    code = f"""with BuildPart() as p:
    with BuildSketch():
        SlotOverall({pitch + width}, {width})
        with Locations(({-pitch / 2}, 0)):
            Circle({left / 2}, mode=Mode.SUBTRACT)
        with Locations(({pitch / 2}, 0)):
            Circle({right / 2}, mode=Mode.SUBTRACT)
    extrude(amount={z})
result = p.part"""
    area = pitch * width + pi * (width**2 - left**2 - right**2) / 4
    return code, (pitch + width, width, z), area * z


def toroidal_seal(outer, cord):
    code = f"result = Torus({(outer - cord) / 2}, {cord / 2})"
    return code, (outer, outer, cord), pi**2 * (outer - cord) * cord**2 / 4


def arched_lug(width, thickness, rise, bore):
    code = f"""with BuildPart() as p:
    Box({width}, {thickness}, {rise})
    with Locations((0, 0, {rise / 2})):
        Cylinder({width / 2}, {thickness}, rotation=(90, 0, 0))
        Cylinder({bore / 2}, {thickness + 2}, rotation=(90, 0, 0), mode=Mode.SUBTRACT)
result = p.part"""
    area = width * rise + pi * (width**2 / 8 - bore**2 / 4)
    return code, (width, thickness, rise + width / 2), thickness * area


def conical_shell(bottom, top, height, wall):
    a, b = bottom / 2, top / 2
    code = f"result = Cone({a}, {b}, {height}) - Cone({a - wall}, {b - wall}, {height})"
    span = max(bottom, top)
    return code, (span, span, height), pi * height * wall * (a + b - wall)


CASES = (
    (
        v_support,
        (48, 62, 24, 28, 14),
        "Cut a straight V along Y in the top of a 48 X by 62 Y by 24 Z mm block. Centre the 28 mm mouth across X. The sides meet 14 mm down on the centreline. Run the groove out both ends.",
    ),
    (
        v_support,
        (66, 43, 36, 40, 24),
        "I need a V seat for round stock. In the XZ end view the blank is 66 wide and 36 high. Leave a 13 wide flat on each side of the top and slope both inner edges straight down to a common point 12 above the base at midwidth. Keep this section for 43 along Y. All sizes in mm.",
    ),
    (
        v_support,
        (82, 55, 29, 52, 17),
        "Support block, mm. Overall X/Y/Z 82/55/29. Remove a triangular prism running the entire Y length. In XZ its vertices are (-26,29), (26,29) and (0,12), taking the middle of the bottom edge as (0,0).",
    ),
    (
        v_support,
        (39, 75, 32, 21, 18),
        "Machine the top of a rectangular 39 × 75 × 32 mm billet (X, Y, Z) with a symmetric V groove parallel to Y. It opens 21 mm wide at the surface, is centred on the billet, and ends in a sharp line 18 mm below the top. Carry it end to end.",
    ),
    (
        v_support,
        (60, 92, 38, 42, 21),
        "The cradle has a flat 60 mm wide base across X, vertical sides 38 mm tall and a 92 mm length along Y. From each side the top runs level for 9 mm then drops inward at 45 degrees until the two planes meet. Keep this profile constant from end to end.",
    ),
    (
        v_support,
        (74, 36, 41, 54, 29),
        "Use mm. A rectangular block is 36 long on Y, 74 across X and 41 high. A full-length centred notch in the top has two flat sloping faces, no bottom flat. Its top corners are 54 apart and its valley lies 12 above the bottom.",
    ),
    (
        tee_rail,
        (120, 46, 33, 8, 6),
        "Give me 120 mm of solid T rail running along X. The top flange spans 46 mm in Y and is 6 mm thick. A centred 8 mm thick web runs down to the foot. Total height including flange is 33 mm.",
    ),
    (
        tee_rail,
        (86, 30, 48, 6, 9),
        "Make a capital T in the YZ plane and extend it uniformly for 86 mm on X. Its horizontal head is 30 wide by 9 high. Below the head is a vertical stem 39 tall and 6 wide, flush on the centreline. Dimensions in mm.",
    ),
    (
        tee_rail,
        (175, 64, 51, 12, 8),
        "From a 175 X by 64 Y by 51 Z rectangular bar, mill both lower long edges away for the whole length. Each rectangular cut takes 26 from its Y side and rises 43 from the underside. Leave the top intact. Units are mm.",
    ),
    (
        tee_rail,
        (94, 42, 28, 10, 5),
        "In mm, join a flat strip 94 × 42 × 5 (XYZ) to the top of an upright rib 94 × 10 × 23 (XYZ). Centre them on each other in plan and put the mating faces in contact for a solid tee.",
    ),
    (
        tee_rail,
        (210, 52, 60, 7, 11),
        "I want a straight symmetrical T extrusion with square corners. It is 210 mm long in X and 60 mm high. The top 11 mm has a width of 52 mm across Y. Everywhere below that it is just 7 mm wide, centred.",
    ),
    (
        tee_rail,
        (67, 35, 40, 9, 7),
        "Rail section in millimetres, constant along X for 67. Above a vertical web 9 thick in Y and 33 high, add a cap 7 thick vertically. Have it overhang the web by 13 on each side in Y. Both portions span the full length.",
    ),
    (
        eye_link,
        (55, 22, 7, 8, 12),
        "Connect two eyes in a flat link 7 mm thick in Z. In plan the outline is a capsule with semicircular ends of radius 11 joined by straight tangents along X. The end centres are 55 mm apart. At those centres drill vertically through, diameter 8 mm at negative X and 12 mm at positive X.",
    ),
    (
        eye_link,
        (72, 30, 9, 16, 10),
        "Make a 102 mm tip-to-tip obround along X, 30 mm wide along Y, with half circles for ends. Give it a 9 mm Z thickness. Pierce each arc centre all the way in Z, using a 16 mm diameter hole on the low-X side and a 10 mm diameter hole on the high-X side.",
    ),
    (
        eye_link,
        (41, 18, 4, 7, 7),
        "I need a short connecting strap in the XY plane. Take the convex hull of two 18 mm diameter circles whose centres lie 41 mm apart along X. Leave a 7 mm diameter through hole concentric with each circle. The whole link is 4 mm thick vertically.",
    ),
    (
        eye_link,
        (90, 26, 12, 14, 18),
        "Link drawing in mm. End centres (X,Y) = (-45,0) and (45,0). Make the outer perimeter from the two outward half circles R13 and their common horizontal tangents. Extrude 12 high with a vertical through bore of radius 7 in the left end and radius 9 in the right, both on centre.",
    ),
    (
        eye_link,
        (64, 25, 6, 12, 6),
        "Start with a rectangular strip 64 on X, 25 on Y and 6 on Z. Add a half disk outside each short end to round it off, using the full 25 edge as the diameter and matching the thickness. Drill through Z at the two diameter midpoints, 12 diameter at -X and 6 at +X. All in mm.",
    ),
    (
        eye_link,
        (38, 32, 11, 9, 20),
        "Use millimetres for a horizontal link with straight parallel sides and fully semicircular ends. Overall size is 70 along X, 32 across Y, 11 high. Put vertical through holes at the two end arc centres, diameter 9 toward smaller X and diameter 20 toward larger X.",
    ),
    (
        toroidal_seal,
        (52, 4),
        "Model an O-ring lying flat in XY, with a circular 4 mm diameter cord and an outside diameter of 52 mm. Keep the cross section round all the way around.",
    ),
    (
        toroidal_seal,
        (33, 3),
        "The seal is a complete solid torus about Z. Its central opening measures 27 mm across and the circular rubber section has diameter 3 mm.",
    ),
    (
        toroidal_seal,
        (85, 5),
        "Sweep a solid round wire of diameter 5 mm around a closed circular path in XY. The path of the wire centre is 80 mm in diameter and the section stays normal to it.",
    ),
    (
        toroidal_seal,
        (64, 8),
        "I need an uncompressed circular O-ring with ID 48 mm and OD 64 mm. The cord is perfectly round. Orient the ring's hole along Z.",
    ),
    (
        toroidal_seal,
        (46, 6),
        "In the XZ plane draw a filled circle of radius 3 mm centred at X=20 mm, Z=0. Revolve it through one full turn around the Z axis to form a solid seal.",
    ),
    (
        toroidal_seal,
        (120, 10),
        "Use a solid torus for the gasket. Set the axis vertical and put the centre of the circular section 55 mm from that axis. The full vertical thickness of the ring is 10 mm.",
    ),
    (
        arched_lug,
        (40, 14, 32, 16),
        "Make an upright lifting tab 14 mm thick along Y. Its XZ outline is a 40 mm wide, 32 mm tall rectangle topped by a semicircle spanning the width. Bore a 16 mm diameter through hole parallel to Y at the semicircle centre.",
    ),
    (
        arched_lug,
        (54, 18, 46, 28),
        "The eye of a lug is 46 mm above the flat bottom. Viewed along Y the lower sides run straight up at X=±27 mm to eye level. Join them with the upper half of a circle centred at the eye. Drill through the eye along Y at diameter 28 mm. Use a constant Y thickness of 18 mm.",
    ),
    (
        arched_lug,
        (28, 9, 25, 12),
        "In millimetres, give me a flat-bottom ear that spans 28 along X and 9 along Y, rising to 39 total in Z. The sides in the XZ view are vertical and merge tangentially into a semicircular crown. Cut a concentric radius 6 hole right through along Y.",
    ),
    (
        arched_lug,
        (62, 26, 55, 32),
        "Use a 62 × 26 × 55 mm rectangular block (X,Y,Z). Add an upper half cylinder R31 mm on its top, with the axis along Y at the centre of the top face and the ends flush. Remove a coaxial cylinder of diameter 32 mm through the entire depth.",
    ),
    (
        arched_lug,
        (36, 12, 39, 22),
        "Form the XZ profile of a hinge ear. The base runs from (-18,0) to (18,0), with straight sides up to Z=39. Close the top with a circular arc through (0,57). Include a round hole centred at (0,39) of radius 11. Carry this section 12 along Y. All coordinates and sizes in mm.",
    ),
    (
        arched_lug,
        (48, 20, 36, 18),
        "An upright lug has a rectangular foot 48 wide on X, 20 deep on Y and 36 tall. Its entire upper edge in front view is the diameter of an added semicircular top of the same depth. For the pin, centre an 18 diameter through bore on that arc's centre, axis along Y. Use mm.",
    ),
    (
        conical_shell,
        (50, 84, 42, 3),
        "I need an open tapered sleeve around Z, 42 mm high. The outside diameter increases linearly from 50 mm at the bottom to 84 mm at the top. At every elevation the radial wall is 3 mm thick. Both ends are cut square to Z.",
    ),
    (
        conical_shell,
        (92, 48, 56, 5),
        "Turn a hollow straight-sided frustum with vertical axis. At its lower end OD/ID are 92/82 mm. At the top, 56 mm higher, they are 48/38 mm. Leave both circular ends open with flat annular rims.",
    ),
    (
        conical_shell,
        (36, 70, 63, 4),
        "Revolve a quadrilateral through 360 degrees about Z to make a reducer. The consecutive vertices in (radius, height), in mm, are (18,0), (35,63), (31,63), (14,0).",
    ),
    (
        conical_shell,
        (110, 76, 35, 6),
        "Use mm. Start with a solid cone frustum, bottom radius 55, top radius 38 and vertical height 35. Cut a concentric tapered bore from radius 49 on the bottom plane to radius 32 on the top plane, open through both ends.",
    ),
    (
        conical_shell,
        (58, 96, 80, 4),
        "A flared pipe has a vertical centreline and level open ends 80 mm apart. Its inside diameter grows uniformly from 50 mm below to 88 mm above. Outer radius exceeds inner radius by 4 mm at every horizontal section. No lips or end caps.",
    ),
    (
        conical_shell,
        (80, 42, 49, 2),
        "Model a hollow reducer standing on its wide end. It is 49 mm tall. The circular outside tapers in a straight line from diameter 80 mm at the bottom to 42 mm at the top. The through passage shares the vertical axis and is always 4 mm smaller in diameter than the exterior. Rims are horizontal.",
    ),
)


def _item(builder: Callable, dimensions, spec):
    params = {"variant": builder.__name__, **signature(builder).bind(*dimensions).arguments}
    digest = hashlib.blake2b(json.dumps(params, sort_keys=True).encode(), digest_size=10).hexdigest()
    uid = f"{builder.__name__}-{digest}"
    body, bbox, volume = builder(*dimensions)
    code = "from build123d import *\n" + body + "\n"
    solid = build_reference(code)
    if solid is None:
        raise ValueError(f"{uid} does not produce one valid solid")
    measured = stats(solid)
    if not isclose(measured["volume"], volume, rel_tol=1e-9) or any(
        not isclose(actual, expected, abs_tol=1e-6) for actual, expected in zip(measured["bbox"], bbox, strict=True)
    ):
        raise ValueError(f"{uid} geometry mismatch against {bbox}, {volume}: {measured}")
    # Discard sub-nanometre kernel noise so platforms can reproduce the same JSONL.
    measured["bbox"] = [round(value, 6) for value in measured["bbox"]]
    measured["volume"] = round(measured["volume"], 6)
    return {
        "id": uid,
        "family": builder.__name__,
        "split": "independent",
        "spec": spec,
        "reference_code": code,
        "params": params,
        "ref_stats": measured,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_jsonl(args.output, [_item(*case) for case in CASES])


if __name__ == "__main__":
    main()
