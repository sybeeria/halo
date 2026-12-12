"""Independent workshop requests, reference solids and paired design changes."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent

from .geometry import build_reference, stats


@dataclass(frozen=True)
class Change:
    parameter: str
    value: float
    request: str


@dataclass(frozen=True)
class Job:
    variant: str
    spec: str
    dimensions: dict[str, float]
    body: str
    change: Change | None = None


def _enclosures():
    yield Job(
        "potting_tray",
        "Open rectangular potting tray. I need 66 by 40 clear inside (X by Y), 18 deep. "
        "Leave 2 on all four sides and 3 underneath. Square corners.",
        {"depth": 18},
        """
        result = Box(70, 44, depth + 3) - Pos(0, 0, 2) * Box(66, 40, depth + 1)
        """,
        Change("depth", 24, "Raise all four walls to give 24 clear depth. Keep the floor and footprint as drawn."),
    )
    yield Job(
        "beacon_cup",
        "Turn a round, open cup for the beacon receiver. Outside diameter 48, height 26 along Z. "
        "Extend the bottom 3 radially into a square-edged concentric flange of diameter 56. "
        "The flat-bottomed cavity opens at the top, diameter 42, stopping 3 above the base.",
        {"bore": 42},
        """
        cup = Cylinder(24, 26) + Pos(0, 0, -11.5) * Cylinder(28, 3)
        result = cup - Pos(0, 0, 2) * Cylinder(bore / 2, 24)
        """,
    )
    yield Job(
        "meter_lid",
        "Meter box lid, flat 90 X by 50 Y, 3 thick. R5 on the four outside plan corners. "
        "Cut a centred 42 X by 18 Y rectangular display opening and drill four 3.2 diameter through "
        "holes on a centred 76 by 36 pattern, long side along X.",
        {"pitch": 76},
        """
        lid = Box(90, 50, 3)
        result = fillet(lid.edges().filter_by(Axis.Z), radius=5) - Box(42, 18, 5)
        for x in (-pitch / 2, pitch / 2):
            for y in (-18, 18):
                result -= Pos(x, y, 0) * Cylinder(1.6, 5)
        """,
    )
    yield Job(
        "logger_jacks",
        "For the data logger, make an open-top box 80 along X, 54 along Y and 32 high outside. Flat "
        "3 floor, straight walls 2.5 thick. The front (-Y) wall alone needs two through openings, "
        "both centred 11 above the underside. Put the 14 wide by 7 high rectangular one 18 left "
        "of centre (-X) and the 8 diameter round one 18 to the right.",
        {"jack": 8},
        """
        box = Pos(0, 0, 16) * Box(80, 54, 32) - Pos(0, 0, 18) * Box(75, 49, 30)
        box -= Pos(-18, -26, 11) * Box(14, 5, 7)
        result = box - Pos(18, -26, 11) * Cylinder(jack / 2, 5, rotation=(90, 0, 0))
        """,
        Change("jack", 12, "The new jack needs a 12 diameter cutout. Leave its centre and all other features alone."),
    )
    yield Job(
        "vent_hood",
        "Inverted rectangular power supply cover. Outside 72 x 46 x 22 (XYZ), 2 roof, 2 sides all round, "
        "open below. Vent the roof with a centred row of five parallel slots spaced 8 along X, "
        "each 26 end to end along Y and 4 wide with full round ends. Cut right through the roof.",
        {"pitch": 8},
        """
        result = Box(72, 46, 22) - Pos(0, 0, -1.5) * Box(68, 42, 21)
        vent = extrude(SlotOverall(26, 4, rotation=90), amount=4)
        for i in range(-2, 3):
            result -= Pos(i * pitch, 0, 8) * vent
        """,
    )
    yield Job(
        "relay_divider",
        "Keep mains and logic in separate bays. One rectangular tray, no lid, outside 105 X by 60 Y "
        "by 20 high. Floor and perimeter walls 2 thick. Run a 3 thick partition across the full "
        "inside in Y, flush to the rim, centred 12 in +X from the middle of the case.",
        {"offset": 12},
        """
        tray = Box(105, 60, 20) - Pos(0, 0, 1.5) * Box(101, 56, 19)
        result = tray + Pos(offset, 0, 1) * Box(3, 56, 18)
        """,
    )
    yield Job(
        "board_posts",
        "PCB base shell, square corners. Open top, 100 x 70 x 24 external (XYZ), floor 4 and walls 3. "
        "Integrate four round standoffs of diameter 8 rising 6 from the inner floor. Lay these out on a "
        "centred rectangle 78 along X and 48 along Y. Drill a 3 diameter hole down each post and through the floor.",
        {"rise": 6},
        """
        result = Box(100, 70, 24) - Pos(0, 0, 2.5) * Box(94, 64, 21)
        for x in (-39, 39):
            for y in (-24, 24):
                result += Pos(x, y, -8 + rise / 2) * Cylinder(4, rise)
                result -= Pos(x, y, -10 + rise / 2) * Cylinder(1.5, rise + 6)
        """,
    )
    yield Job(
        "card_sleeve",
        "Slide-in card sleeve. Rectangular tube 84 long along X, outside 40 wide by 26 tall, wall 2 all round. "
        "Both ends open. At the +X end notch just the top wall through its thickness for a latch. "
        "Square cut, 12 across centred on Y, reaching 9 in from that end.",
        {"reach": 9},
        """
        tube = Box(84, 40, 26) - Box(86, 36, 22)
        result = tube - Pos(42 - reach / 2, 0, 12) * Box(reach, 12, 4)
        """,
    )


def _motor_plates():
    yield Job(
        "two_lug_disc",
        "Gearmotor adapter disc, diameter 60 in XY and 4 thick along Z. Bore 18 in the middle and drill "
        "two 4.5 fixing holes on the X diameter, 44 apart and symmetrical. All through.",
        {"pitch": 44},
        """
        result = Cylinder(30, 4) - Cylinder(9, 6)
        for x in (-pitch / 2, pitch / 2):
            result -= Pos(x, 0, 0) * Cylinder(2.25, 6)
        """,
    )
    yield Job(
        "stepper_square",
        "Cut a 52 square stepper plate from 5 sheet, sides parallel to X and Y. "
        "Punch a central 22.5 diameter pilot opening and four 3.5 diameter bolt clearances "
        "on a concentric 31 square, same orientation. Through cuts only.",
        {"pitch": 31},
        """
        result = Box(52, 52, 5) - Cylinder(11.25, 7)
        for x in (-pitch / 2, pitch / 2):
            for y in (-pitch / 2, pitch / 2):
                result -= Pos(x, y, 0) * Cylinder(1.75, 7)
        """,
        Change("pitch", 36, "Spread the bolts to a centred 36 square. Keep their diameters and the pilot unchanged."),
    )
    yield Job(
        "twin_drive",
        "Two motors side by side. Link them with a flat capsule-shaped plate, 90 overall along X, "
        "44 across with semicircular ends and 4 thick. At each end arc centre make a 22 diameter "
        "shaft opening flanked by two 3.4 diameter holes, 16 either side of that centre along Y. "
        "Everything goes through the plate.",
        {"shaft": 22},
        """
        result = extrude(SlotOverall(90, 44), amount=4)
        for x in (-23, 23):
            result -= Pos(x, 0, 2) * Cylinder(shaft / 2, 6)
            for y in (-16, 16):
                result -= Pos(x, y, 2) * Cylinder(1.7, 6)
        """,
    )
    yield Job(
        "pilot_seat",
        "Turn a motor faceplate 52 OD and 7 thick about Z. Drill 12 diameter through on axis, "
        "then open it up to 24 diameter for the first 2 from the top. Bolt circle diameter 36, "
        "three equally spaced through holes of diameter 4.2 starting on +X.",
        {"seat_depth": 2},
        """
        result = Cylinder(26, 7) - Cylinder(6, 9)
        result -= Pos(0, 0, 4 - seat_depth / 2) * Cylinder(12, seat_depth + 1)
        for angle in (0, 120, 240):
            result -= Rot(0, 0, angle) * Pos(18, 0, 0) * Cylinder(2.1, 9)
        """,
        Change("seat_depth", 3.5, "Sink the 24 diameter register 3.5 deep instead. No other changes."),
    )
    yield Job(
        "belt_tensioner",
        "Use 88 x 58 x 6 rectangular stock (XYZ) for the belt drive. Take XY from its centre. "
        "Motor shaft hole diameter 18 at (-20,0), two diameter 4 holes at (-20,17) and (-20,-17). "
        "The frame screws need X travel. Cut two horizontal obrounds centred at (19,19) and (19,-19), "
        "26 overall by 6 wide. All five openings go straight through.",
        {"length": 26},
        """
        result = Box(88, 58, 6) - Pos(-20, 0, 0) * Cylinder(9, 8)
        slot = extrude(SlotOverall(length, 6), amount=8)
        for sign in (-1, 1):
            result -= Pos(-20, sign * 17, 0) * Cylinder(2, 8)
            result -= Pos(19, sign * 19, -4) * slot
        """,
    )
    yield Job(
        "tapered_arm",
        "Motor carrier for a narrow arm. Waterjet 4 thick in XY. Use the motor axis as (0,0). "
        "Use a closed polygon through (-22,-22), (16,-22), "
        "(58,-10), (58,10), (16,22), (-22,22). Through holes are 16 diameter at the origin, "
        "3.2 diameter at X = +/-15 on Y zero, and 6 diameter at (48,0).",
        {"thickness": 4},
        """
        outline = Polygon((-22,-22), (16,-22), (58,-10), (58,10), (16,22), (-22,22), align=None)
        result = extrude(outline, amount=thickness)
        for x, diameter in ((0,16), (-15,3.2), (15,3.2), (48,6)):
            result -= Pos(x, 0, thickness / 2) * Cylinder(diameter / 2, thickness + 2)
        """,
    )
    yield Job(
        "register_boss",
        "I need the motor locating spigot on top of a rectangular plate 64 along X, 40 along Y, "
        "6 thick. Centre it, 28 outside diameter and 3 proud. Bore 20 diameter straight through both. "
        "Two more through holes diameter 5.5 on the X centreline, 7 in from each short end.",
        {"rise": 3},
        """
        result = Box(64, 40, 6) + Pos(0, 0, 3 + rise / 2) * Cylinder(14, rise)
        result -= Cylinder(10, 8 + 2 * rise)
        for x in (-25, 25):
            result -= Pos(x, 0, 0) * Cylinder(2.75, 8)
        """,
    )
    yield Job(
        "recessed_fasteners",
        "Mill a rectangular 82 X by 62 Y motor base 10 thick. Through bore diameter 30 on Y=0, "
        "shifted 8 towards +X from centre. Drill four 5.5 through holes on a 64 X by 46 Y rectangle "
        "centred on the stock. Counterbore those four from above, diameter 10 to depth 4.",
        {"offset": 8},
        """
        result = Box(82, 62, 10) - Pos(offset, 0, 0) * Cylinder(15, 12)
        for x in (-32, 32):
            for y in (-23, 23):
                result -= Pos(x, y, 0) * Cylinder(2.75, 12)
                result -= Pos(x, y, 3.5) * Cylinder(5, 5)
        """,
    )


def _sensor_brackets():
    yield Job(
        "probe_tab",
        "Rectangular probe tab 50 long on X, 24 wide, 3 thick. On its long centreline put a 12.5 "
        "diameter probe hole 12 from the +X end and one 5 diameter screw hole 8 from the opposite end. Through.",
        {"probe": 12.5},
        """
        result = Box(50, 24, 3) - Pos(13, 0, 0) * Cylinder(probe / 2, 5)
        result -= Pos(-17, 0, 0) * Cylinder(2.5, 5)
        """,
    )
    yield Job(
        "photoeye_angle",
        "Square-edged L bracket for a photoeye. Foot 42 wide (X), 32 deep (Y), 4 thick. "
        "A full-width 4 thick upright on the back (+Y), flush with that edge, reaches 38 above "
        "the underside. Put an 18.5 diameter hole straight through the upright along Y, on centre "
        "at height 24 from the underside. Foot takes two vertical through holes diameter 5 at "
        "X = +/-14 from centre, 9 in from the front.",
        {"height": 24},
        """
        result = Pos(0, 0, 2) * Box(42, 32, 4) + Pos(0, 14, 21) * Box(42, 4, 34)
        result -= Pos(0, 14, height) * Cylinder(9.25, 6, rotation=(90, 0, 0))
        for x in (-14, 14):
            result -= Pos(x, -7, 2) * Cylinder(2.5, 6)
        """,
        Change("height", 20, "Drop the optical axis to 20 above the underside. Retain every other dimension."),
    )
    yield Job(
        "pivot_fork",
        "Make a U yoke for the tilt sensor. Base 36 X by 24 Y by 5 thick. Full-depth ears "
        "5 thick flush with the two X ends, 30 overall height including base. Cross-drill both "
        "ears in one pass parallel to X, diameter 6 on the Y midline, 8 below their tops.",
        {"pin": 6},
        """
        result = Box(36, 24, 30) - Pos(0, 0, 3) * Box(26, 26, 26)
        result -= Pos(0, 0, 7) * Cylinder(pin / 2, 38, rotation=(0, 90, 0))
        """,
    )
    yield Job(
        "reflector_flag",
        "Flat 2 thick reflector bracket in XY. Start with a rectangle 38 long along X by 24 wide "
        "and add a centred semicircle of radius 12 to its +X end. Centre a 9 diameter through hole "
        "on that arc. At the square end punch two 3.5 diameter through holes 6 from that end and "
        "5 from their respective long edges.",
        {"edge": 5},
        """
        result = Box(38, 24, 2) + Pos(19, 0, 0) * Cylinder(12, 2)
        result -= Pos(19, 0, 0) * Cylinder(4.5, 4)
        for y in (edge - 12, 12 - edge):
            result -= Pos(-13, y, 0) * Cylinder(1.75, 4)
        """,
    )
    yield Job(
        "hall_riser",
        "Hall sensor riser. Rectangular 48 x 20 foot in XY, thickness 5. On the +X end put a "
        "16 long full-width pad rising 9 above the foot. Spot two flat-bottomed holes diameter "
        "2.5 in the top pad, 6 deep, centred as a pair on the pad and spaced 12 in Y. One "
        "vertical 6 diameter through hole centred across the foot, 10 from its -X end.",
        {"rise": 9},
        """
        result = Pos(0, 0, 2.5) * Box(48, 20, 5) + Pos(16, 0, 5 + rise / 2) * Box(16, 20, rise)
        result -= Pos(-14, 0, 2.5) * Cylinder(3, 7)
        for y in (-6, 6):
            result -= Pos(16, y, rise + 2.5) * Cylinder(1.25, 7)
        """,
    )
    yield Job(
        "range_slide",
        "Height adjuster for a range sensor, a plain vertical rectangular plate 38 wide along X, "
        "5 along Y, 64 high. Two through slots parallel to Z on 22 horizontal centres. "
        "Centre the pair on the face. Each slot measures 36 tip to tip by 5 with round ends.",
        {"length": 36},
        """
        result = Box(38, 5, 64)
        slot = extrude(Plane.XZ * SlotOverall(length, 5, rotation=90), amount=7)
        for x in (-11, 11):
            result -= Pos(x, 3.5, 0) * slot
        """,
        Change("length", 48, "Extend both slots equally at each end to 48 tip to tip. Keep width, centres and blank."),
    )
    yield Job(
        "beam_bridge",
        "Bridge over the timing belt. Inverted U, clear gap 46 along X by 28 high, 20 deep in Y "
        "throughout. Two straight legs 6 thick and a flat 5 thick roof spanning their full outside "
        "width. Drill a vertical 12 diameter hole through the roof, in the middle of the depth "
        "and 7 to the -X side of the span centre.",
        {"offset": -7},
        """
        result = Box(58, 20, 33) - Pos(0, 0, -3) * Box(46, 22, 29)
        result -= Pos(offset, 0, 14) * Cylinder(6, 7)
        """,
    )
    yield Job(
        "thermistor_cradle",
        "Cradle for a temperature probe. Mill a semicircular groove from one X end to the other in "
        "a 46 x 32 x 14 rectangular block (XYZ). Its axis is along the centre of the top face, "
        "radius 5. Fix it down with two vertical through holes, 4.5 diameter, at the block's "
        "mid-length and 11 each side of the groove centre.",
        {"radius": 5},
        """
        result = Box(46, 32, 14) - Pos(0, 0, 7) * Cylinder(radius, 48, rotation=(0, 90, 0))
        for y in (-11, 11):
            result -= Pos(0, y, 0) * Cylinder(2.25, 16)
        """,
    )


def _cable_management():
    yield Job(
        "wire_comb",
        "Wire comb from a straight 72 X by 6 Y strip standing 20 high. Saw six square-bottom "
        "notches down from the top, 6 wide along X by 13 deep through the whole strip thickness. "
        "Pitch 11, array centred on the length.",
        {"width": 6},
        """
        result = Box(72, 6, 20)
        for i in range(6):
            result -= Pos((i - 2.5) * 11, 0, 4) * Box(width, 8, 14)
        """,
        Change("width", 8, "Widen all six notches to 8. Preserve their centres, depth and the stock size."),
    )
    yield Job(
        "cable_saddle",
        "Screw-down saddle for a round loom. Stock 44 along X by 16 along Y and 12 high. "
        "Underside has a half-round arch radius 8 running all the way along Y, axis on the "
        "bottom face at X centre. Vertical through screws need 4.5 diameter clearance at X = +/-16 "
        "from centre on the mid-depth line.",
        {"radius": 8},
        """
        result = Box(44, 16, 12) - Pos(0, 0, -6) * Cylinder(radius, 18, rotation=(90, 0, 0))
        for x in (-16, 16):
            result -= Pos(x, 0, 0) * Cylinder(2.25, 14)
        """,
    )
    yield Job(
        "return_lips",
        "Run 120 of open-ended wiring duct along X. Outside width 30, height 18. Flat 2 base "
        "and 2 side walls. Fold the top of each wall inward with a square return projecting 4 "
        "past its inside face, 2 thick and flush to the top. Constant section with sharp corners.",
        {"lip": 4},
        """
        result = Box(120, 30, 18) - Pos(0, 0, 0) * Box(122, 26, 14)
        result -= Pos(0, 0, 8) * Box(122, 26 - 2 * lip, 4)
        """,
        Change("lip", 2, "Reduce each inward projection to 2. Keep the outer dimensions and material thickness."),
    )
    yield Job(
        "tie_anchor",
        "Zip tie anchor plate, 34 x 24 in XY, 4 thick. Central screw clearance diameter 4.5. "
        "Add one square-cornered slot on each side at X = +/-10 from centre, both centred on Y. "
        "Slots 3 across X, 14 along Y. Cut all the way through.",
        {"gap": 3},
        """
        result = Box(34, 24, 4) - Cylinder(2.25, 6)
        for x in (-10, 10):
            result -= Pos(x, 0, 0) * Box(gap, 14, 6)
        """,
    )
    yield Job(
        "half_pipe",
        "A plain half-pipe trough for the fibre run. Inside diameter 26, wall 3, length 95 "
        "along X. Keep the lower half of the tube so it opens upward. Flat rim at the axis "
        "height, both ends open.",
        {"length": 95},
        """
        result = Cylinder(16, length, rotation=(0, 90, 0))
        result -= Cylinder(13, length + 2, rotation=(0, 90, 0))
        result -= Pos(0, 0, 9) * Box(length + 2, 34, 18)
        """,
    )
    yield Job(
        "entry_funnel",
        "Panel feed-through bushing on Z. Straight body 20 OD, length 12, topped by a 30 OD "
        "flange 4 thick (16 total). Cable passage on centre, 10 diameter straight through the "
        "body, widening linearly from 10 to 18 through the flange, largest at the top.",
        {"mouth": 18},
        """
        result = Pos(0, 0, 6) * Cylinder(10, 12) + Pos(0, 0, 14) * Cylinder(15, 4)
        result -= Pos(0, 0, 8) * Cylinder(5, 18)
        result -= Pos(0, 0, 14) * Cone(5, mouth / 2, 4)
        """,
    )
    yield Job(
        "gland_panel",
        "Cable gland insert for the rear panel, rectangular 96 wide in X, 46 in Y and 3 thick. "
        "With XY zero at the plate centre, punch a 25 diameter hole at (-26,0) and a pair of "
        "16 diameter holes at (2,10) and (27,-10). All normal to the plate and through.",
        {"large": 25},
        """
        result = Box(96, 46, 3) - Pos(-26, 0, 0) * Cylinder(large / 2, 5)
        for x, y in ((2,10), (27,-10)):
            result -= Pos(x, y, 0) * Cylinder(8, 5)
        """,
    )
    yield Job(
        "slack_reel",
        "Slack take-up spool, turned in one piece about Z. Drum diameter 32 with 18 clear "
        "between two end discs, each 60 diameter by 3 thick. Run an 8 diameter axle bore "
        "right through the centre.",
        {"gap": 18},
        """
        result = Cylinder(16, gap)
        for sign in (-1, 1):
            result += Pos(0, 0, sign * (gap + 3) / 2) * Cylinder(30, 3)
        result -= Cylinder(4, gap + 8)
        """,
    )


def _spacers():
    yield Job(
        "roller_sleeve",
        "Plain roller spacer. Turn to 14 OD, ream 8.1 straight through on centre, part off "
        "at 23.5 long. Axis vertical.",
        {"length": 23.5},
        """
        result = Cylinder(7, length) - Cylinder(4.05, length + 2)
        """,
        Change("length", 19, "The roller is wider now. Shorten just the spacer length to 19."),
    )
    yield Job(
        "hex_standoff",
        "Unthreaded hex standoff 18 tall. Regular hex, 10 across flats, one flat facing +Y. "
        "Through clearance 4.3 diameter down the centre along Z.",
        {"flats": 10},
        """
        result = extrude(RegularPolygon(flats / 2, 6, major_radius=False), amount=18)
        result -= Pos(0, 0, 9) * Cylinder(2.15, 20)
        """,
    )
    yield Job(
        "rail_pack",
        "Packing strip under a rail, rectangular 68 along X by 18 across by 2.5 thick. "
        "Two vertical through holes diameter 6.6 on the long centreline, 11 in from each end.",
        {"inset": 11},
        """
        result = Box(68, 18, 2.5)
        for x in (inset - 34, 34 - inset):
            result -= Pos(x, 0, 0) * Cylinder(3.3, 5)
        """,
    )
    yield Job(
        "taper_bobbin",
        "Conical stand-off for the instrument panel. Bottom diameter 24 tapering straight "
        "to 14 at the top, 16 tall on Z. Drill 5.5 diameter axially all the way through.",
        {"top": 14},
        """
        result = Cone(12, top / 2, 16) - Cylinder(2.75, 18)
        """,
    )
    yield Job(
        "fork_shim",
        "Slip-in shim. Rectangular 32 X by 28 Y, thickness 1.5. Slit it from the +X end "
        "with a 10 wide through slot centred across Y. Parallel sides up to X=0 at the "
        "shim centre, then a semicircular end of radius 5 centred there extending toward -X.",
        {"width": 10},
        """
        result = Box(32, 28, 1.5) - Pos(9, 0, 0) * Box(18, width, 4)
        result -= Cylinder(width / 2, 4)
        """,
        Change("width", 12, "For the larger stud use a 12 wide slot ending in R6. Keep the arc centre and blank."),
    )
    yield Job(
        "double_pilot",
        "Turn a stepped spacer about Z from 26 stock. Leave a full 26 diameter middle "
        "section 8 tall. Above it a 16 diameter pilot projects 4, below it a 20 diameter "
        "pilot projects 3. Constant 10.2 diameter through bore on axis.",
        {"bore": 10.2},
        """
        result = Cylinder(13, 8) + Pos(0, 0, 6) * Cylinder(8, 4)
        result += Pos(0, 0, -5.5) * Cylinder(10, 3)
        result -= Cylinder(bore / 2, 18)
        """,
    )
    yield Job(
        "eccentric_liner",
        "Offset bush for the idler. Make the outside round, 22 diameter x 12 high along Z. "
        "Bore 8 diameter through parallel to Z with its centre shifted 3 in +X and 1 in -Y "
        "from the outside axis.",
        {"offset": 3},
        """
        result = Cylinder(11, 12) - Pos(offset, -1, 0) * Cylinder(4, 14)
        """,
    )
    yield Job(
        "level_wedge",
        "Levelling wedge for a foot. Rectangular footprint 60 on X by 24 on Y, flat bottom. "
        "Plane the top in one slope from 4 thick on the -X edge to 10 thick on the +X edge. "
        "One vertical 6.5 diameter through hole at the footprint centre.",
        {"high": 10},
        """
        section = Plane.XZ * Polygon((-30,0), (30,0), (30,high), (-30,4), align=None)
        result = extrude(section, amount=12, both=True)
        result -= Pos(0, 0, high / 2) * Cylinder(3.25, high + 2)
        """,
    )


def _groups():
    yield (
        "electronics_enclosures",
        _enclosures(),
        (
            "A lid to fit my 80 by 50 controller box, with a cable exit.",
            ["mating profile and clearance", "lid thickness", "cable size and location"],
        ),
    )
    yield (
        "motor_mounting_plates",
        _motor_plates(),
        (
            "Make a motor plate for my spare stepper on a 20 mm rail.",
            ["motor pilot and bolt pattern", "rail attachment", "plate envelope and thickness"],
        ),
    )
    yield (
        "sensor_brackets",
        _sensor_brackets(),
        (
            "Need a right-angle mount to hold the proximity switch above the belt.",
            ["switch geometry", "sensing height", "base fastener layout", "stock dimensions"],
        ),
    )
    yield (
        "cable_management",
        _cable_management(),
        (
            "A screw-down clip for the two leads under the desk, please.",
            ["lead diameters", "retention geometry", "screw size and spacing"],
        ),
    )
    yield (
        "parametric_spacers",
        _spacers(),
        (
            "Can I get a spacer for an M6 bolt to take up the gap at the hinge?",
            ["gap length", "outer clearance", "bore fit"],
        ),
    )


def _row(family, job, *, revised=False):
    uid = f"shop-{job.variant}"
    spec = job.spec
    dimensions = job.dimensions.copy()
    metadata = {}
    if revised:
        change = job.change
        old = dimensions[change.parameter]
        dimensions[change.parameter] = change.value
        metadata = {
            "parent_id": uid,
            "change": change.request,
            "delta": {"parameter": change.parameter, "before": old, "after": change.value},
        }
        uid += "-rev"
        spec += f"\n\nRevised request. {change.request}"
    bindings = "".join(f"{name} = {value}\n" for name, value in dimensions.items())
    source = "from build123d import *\n" + bindings + dedent(job.body).lstrip()
    solid = build_reference(source)
    if solid is None:
        raise ValueError(f"{uid} does not produce one valid reference solid")
    return {
        "id": uid,
        "family": family,
        "split": "shop_change" if revised else "shop",
        "spec": spec,
        "reference_code": source,
        "params": {"variant": job.variant, **dimensions},
        "ref_stats": stats(solid),
        **metadata,
    }


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Primary workshop requests")
    parser.add_argument("--changes", type=Path, help="Paired revisions, scored separately")
    parser.add_argument("--underspecified", type=Path, help="Clarification examples, never scored")
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.path, args.changes, args.underspecified) if p]
    if len(paths) != len(set(paths)):
        parser.error("Choose a distinct path for each set")
    primary, revisions, incomplete = [], [], []
    for family, jobs, (prompt, missing) in _groups():
        for job in jobs:
            primary.append(_row(family, job))
            if args.changes and job.change:
                revisions.append(_row(family, job, revised=True))
        incomplete.append(
            {
                "id": f"shop-ask-{family}",
                "family": family,
                "split": "shop_underspecified",
                "spec": prompt,
                "params": {"variant": "clarification"},
                "missing": missing,
                "reference_code": None,
                "ref_stats": None,
            }
        )
    _write(args.path, primary)
    if args.changes:
        _write(args.changes, revisions)
    if args.underspecified:
        _write(args.underspecified, incomplete)


if __name__ == "__main__":
    main()
