"""Dimension ranges, split assignments and constructive geometry for each family."""

from dataclasses import dataclass, field

# Each seen family holds out different feature combinations in dev and final.
# Fresh samples the union of all three evaluation partitions with a new seed.
VARIANTS = {
    "plate": (("corner_square", "corner_round", "grid_square", "trapezoid_pair"), ("grid_round",), ("bolt_bevel",)),
    "flange": (("flat_four", "hub_six", "clocked_flat_six"), ("clocked_hub_four",), ("double_hub_six",)),
    "l_bracket": (("one_each", "two_upright", "upright_slots"), ("two_each",), ("three_each",)),
    "spacer": (("round_straight", "hex_straight"), ("round_recess",), ("hex_recess",)),
    "washer": (("flat", "outer_bevel"), ("inner_bevel",), ("rebated",)),
    "enclosure": (("plain", "four_solid", "one_drilled"), ("two_drilled",), ("four_drilled",)),
    "shaft": (("two_steps", "three_steps"), ("two_beveled",), ("three_beveled",)),
    "pocket_block": (("center_pocket", "through_slot"), ("two_pockets",), ("pocket_and_slot",)),
    "slotted_plate": (("single_x", "double_x", "single_y"), ("parallel_y",), ("cross_pair",)),
    "hole_plate": (("bore_pair", "sink_pair"), ("bore_grid",), ("mixed_pair",)),
    "boss_plate": (("round_blind", "round_through", "tapered_through"), ("square_through",), ("paired_blind",)),
    "heat_sink": ((), (), (), ("open_fins", "crosscut_fins")),
    "channel": ((), (), (), ("u_channel", "c_channel")),
    "gusset": ((), (), (), ("one_rib", "two_ribs")),
    "bearing_housing": ((), (), (), (), ("cross_bore", "shouldered_bore")),
}

# Inclusive ranges. Only dimensions used by the variant are kept in the item.
RANGES = {
    "plate": {
        "x": (66, 101),
        "y": (44, 58),
        "t": (4, 8),
        "d": (4, 8),
        "inset": (8, 12),
        "edge": (1, 3),
        "pcd": (26, 34),
        "top_width": (34, 46),
        "pitch": (18, 25),
    },
    "flange": {
        "d": (58, 78),
        "t": (5, 10),
        "bore": (12, 18),
        "pcd": (42, 48),
        "hole": (4, 7),
        "hub": (24, 30),
        "height": (5, 14),
        "back": (22, 26),
        "rear_height": (3, 7),
    },
    "l_bracket": {
        "x": (66, 90),
        "y": (42, 56),
        "height": (42, 62),
        "t": (4, 8),
        "d": (4, 8),
        "base_y": (15, 23),
        "upright_z": (23, 32),
        "slot_length": (10, 13),
        "pitch": (16, 22),
    },
    "spacer": {"d": (20, 31), "height": (10, 32), "bore": (6, 10), "recess": (13, 15), "depth": (2, 5)},
    "washer": {"d": (28, 58), "bore": (9, 19), "t": (4, 9), "bevel": (1, 2), "rebate": (21, 23), "depth": (1, 3)},
    "enclosure": {
        "x": (58, 82),
        "y": (46, 66),
        "height": (22, 37),
        "wall": (2, 4),
        "floor": (3, 6),
        "boss": (8, 11),
        "boss_height": (8, 15),
        "pitch_x": (24, 35),
        "pitch_y": (18, 23),
        "d": (3, 5),
    },
    "shaft": {
        "d1": (26, 34),
        "d2": (18, 23),
        "d3": (10, 15),
        "h1": (12, 25),
        "h2": (10, 22),
        "h3": (8, 17),
        "bevel": (1, 2),
    },
    "pocket_block": {
        "x": (72, 102),
        "y": (42, 68),
        "t": (13, 24),
        "px": (10, 17),
        "py": (13, 22),
        "depth": (5, 10),
        "sx": (8, 14),
        "sy": (21, 28),
        "offset": (16, 23),
    },
    "slotted_plate": {
        "x": (78, 104),
        "y": (58, 70),
        "t": (4, 9),
        "length": (19, 24),
        "width": (5, 8),
        "pitch": (26, 32),
    },
    "hole_plate": {
        "x": (62, 92),
        "y": (43, 60),
        "t": (8, 13),
        "d": (4, 6),
        "top": (9, 13),
        "depth": (2, 4),
        "pitch": (25, 42),
        "pitch_y": (19, 27),
    },
    "boss_plate": {
        "x": (64, 93),
        "y": (40, 58),
        "t": (5, 10),
        "d": (16, 23),
        "tip": (11, 14),
        "height": (9, 19),
        "bore": (5, 9),
        "depth": (4, 7),
        "pitch": (27, 37),
    },
    "heat_sink": {
        "x": (62, 89),
        "y": (37, 63),
        "t": (4, 8),
        "height": (9, 20),
        "fin": (2, 4),
        "pitch": (8, 10),
        "count": (4, 6),
        "gap": (5, 11),
    },
    "channel": {"x": (48, 100), "y": (30, 47), "height": (22, 38), "t": (3, 6), "lip": (4, 9)},
    "bearing_housing": {
        "x": (65, 95),
        "y": (26, 40),
        "t": (5, 9),
        "housing": (28, 38),
        "height": (34, 44),
        "bore": (13, 19),
        "z": (15, 19),
        "pitch": (54, 58),
        "mount": (5, 6),
        "seat": (21, 24),
        "depth": (3, 7),
    },
    "gusset": {
        "x": (49, 80),
        "y": (31, 52),
        "height": (30, 53),
        "t": (4, 7),
        "run": (25, 39),
        "rise": (19, 23),
        "rib": (3, 6),
        "pitch": (15, 23),
    },
}


@dataclass
class Recipe:
    dimensions: dict[str, int] = field(default_factory=dict)
    details: list[str] = field(default_factory=list)
    phrasings: list[tuple[str, ...]] = field(default_factory=list)
    features: list[tuple] = field(default_factory=list)
    reference_style: str = "builder"

    def dims(self, param, **names):
        values = {name: param(key) for name, key in names.items()}
        self.dimensions.update(values)
        return tuple(values.values())

    def note(self, legacy, drawing, imperative, terse, machinist):
        self.details.append(legacy)
        self.phrasings.append((drawing, imperative, terse, machinist))

    def box(self, x, y, z, **placement):
        self.primitive(f"Box({x}, {y}, {z})", **placement)

    def cylinder(self, diameter, height, *, along_y=False, **placement):
        rotation = ", rotation=(90, 0, 0)" if along_y else ""
        self.primitive(f"Cylinder({diameter} / 2, {height}{rotation})", **placement)

    def cone(self, bottom, top, height, **placement):
        self.primitive(f"Cone({bottom} / 2, {top} / 2, {height})", **placement)

    def primitive(self, expression, *, at=None, pattern=None, cut=False):
        self.features.append(("primitive", expression, at, pattern, cut))

    def prism(self, sketch, plane, amount, *, pattern=None, repeat=None, cut=False):
        self.features.append(("prism", sketch, plane, amount, pattern, repeat, cut))

    def edge(self, operation, edges, length):
        self.features.append(("edge", operation, edges, length))

    def code(self, style):
        if style == "reference":
            style = self.reference_style
        lines = ["from build123d import *", ""]
        names, values = zip(*self.dimensions.items(), strict=True)
        for start in range(0, len(names), 4):
            lines.append(f"{', '.join(names[start : start + 4])} = {', '.join(map(str, values[start : start + 4]))}")
        lines.append("")
        builder = style == "builder"
        if builder:
            lines.append("with BuildPart() as part:")
        features = self.features
        if style == "reordered":
            # Reverse consecutive cuts without crossing an addition or edge operation.
            features = []
            pending = []
            for feature in self.features:
                if feature[0] != "edge" and feature[-1]:
                    pending.append(feature)
                else:
                    features.extend(reversed(pending))
                    pending.clear()
                    features.append(feature)
            features.extend(reversed(pending))
        for index, feature in enumerate(features):
            kind, *args = feature
            if kind == "edge":
                operation, edges, length = args
                target = "part" if builder else "result"
                prefix = "    " if builder else "result = "
                lines.append(f"{prefix}{operation}({target}.edges().{edges}, {length})")
                continue
            mode = ", mode=Mode.SUBTRACT" if args[-1] else ""
            indent = ""
            if kind == "primitive":
                expression, at, pattern, cut = args
                if builder:
                    contexts = ([f"Locations({at})"] if at else []) + ([pattern] if pattern else [])
                    indent = "    "
                    if contexts:
                        lines.append(f"    with {', '.join(contexts)}:")
                        indent += "    "
                    lines.append(f"{indent}{expression[:-1]}{mode})")
                    continue
                transforms = ([f"Pos{at}"] if at else []) + (["location"] if pattern else [])
                expression = " * ".join([*transforms, expression])
            else:
                sketch, plane, amount, pattern, repeat, cut = args
                indent = "    " if builder else ""
                if repeat:
                    lines.append(f"{indent}for {repeat}:")
                    indent += "    "
                if builder:
                    lines.append(f"{indent}with BuildSketch({plane}):")
                    if pattern:
                        lines.append(f"{indent}    with {pattern}:")
                    lines.append(f"{indent}{' ' * (8 if pattern else 4)}{sketch}")
                    lines.append(f"{indent}extrude(amount={amount}{mode})")
                    continue
                profile = f"(location * {sketch})" if pattern else sketch
                expression = f"extrude({plane} * {profile}, amount={amount})"
            prefix = "result = " if index == 0 else ("result -= " if cut else "result += ")
            if pattern:
                lines.append(f"{indent}for location in {pattern}.locations:")
                indent += "    "
            lines.append(indent + prefix + expression)
        if builder:
            lines.append("result = part.part")
        elif style == "reordered":
            lines.append("result = Pos(37, -23, 19) * result")
        return "\n".join(lines) + "\n"


def rectangular_stock(r, x, y, t, legacy="Make a plate"):
    r.box("length", "width", "thickness", at="(0, 0, thickness / 2)")
    r.note(
        f"{legacy} {x} mm along X, {y} mm along Y and {t} mm thick along Z.",
        f"Rectangular stock, X {x} mm × Y {y} mm × Z {t} mm.",
        f"Create a rectangular blank of thickness {t} mm with {x} mm along X and {y} mm along Y.",
        f"Blank: {x} X × {y} Y × {t} Z (mm).",
        f"Start from {t} mm plate stock, cut to {x} mm in X by {y} mm in Y.",
    )


def plate(r, variant, p):
    x, y, t, d = r.dims(p, length="x", width="y", thickness="t", hole_diameter="d")
    if variant == "trapezoid_pair":
        top, pitch = r.dims(p, short_edge="top_width", pitch="pitch")
        r.prism(
            "Polygon((-length / 2, -width / 2), (length / 2, -width / 2), "
            "(short_edge / 2, width / 2), (-short_edge / 2, width / 2), align=None)",
            "Plane.XY",
            "thickness",
        )
        r.note(
            f"Make an isosceles trapezoidal plate, {t} mm thick, with centred X-parallel edges "
            f"of length {x} mm at Y={-y / 2:g} mm and {top} mm at Y={y / 2:g} mm.",
            f"Trapezoid blank, {t} mm in Z. Centre the parallel edges on X=0, with "
            f"{x} mm at Y={-y / 2:g} mm and {top} mm at Y={y / 2:g} mm.",
            f"Extrude {t} mm in Z from a symmetric trapezoid with X chords {x} mm at Y={-y / 2:g} mm "
            f"and {top} mm at Y={y / 2:g} mm, both centred at X=0.",
            f"XY trapezoid, {t} mm thick. X spans {x} mm at Y={-y / 2:g} mm and {top} mm at Y={y / 2:g} mm, symmetric about X=0.",
            f"Use {t} mm stock and taper both sides equally from a {x} mm edge at Y={-y / 2:g} mm "
            f"to a {top} mm edge at Y={y / 2:g} mm, keeping both edges centred on X=0.",
        )
        r.cylinder(
            "hole_diameter",
            "thickness + 2",
            at="(0, 0, thickness / 2)",
            pattern="GridLocations(pitch, 1, 2, 1)",
            cut=True,
        )
        r.note(
            f"Drill a centred pair of {d} mm diameter Z-through holes on Y=0, {pitch} mm apart along X.",
            f"2 × Ø{d} mm through Z on Y=0, symmetric about X=0, X pitch {pitch} mm.",
            f"At Y=0, place two {d} mm diameter holes {pitch} mm apart and equally to either side of X=0. Drill through along Z.",
            f"Holes: Ø{d} mm through Z, Y=0, X=±{pitch / 2:g} mm.",
            f"Pick up the middle of the blank and drill two {d} mm holes through the thickness, one {pitch / 2:g} mm each way along X.",
        )
        return

    rectangular_stock(r, x, y, t, "Start with a rectangular plate")
    form, edge = variant.split("_")
    if edge == "round":
        (amount,) = r.dims(p, corner_radius="edge")
        r.edge("fillet", "filter_by(Axis.Z)", "corner_radius")
        r.note(
            f"Round the four vertical outside edges with a {amount} mm radius.",
            f"All four external Z edges R{amount} mm.",
            f"Fillet each of the four exterior edges parallel to Z to radius {amount} mm.",
            f"Corner radii {amount} mm on the four Z edges.",
            f"Run a {amount} mm radius down each of the four outside corners.",
        )
    elif edge == "bevel":
        (amount,) = r.dims(p, chamfer_size="edge")
        r.edge("chamfer", "filter_by(Axis.Z)", "chamfer_size")
        r.details.append(f"Apply an equal-leg {amount} mm chamfer to each of the four vertical outside edges.")
    if form == "bolt":
        (pcd,) = r.dims(p, bolt_circle="pcd")
        pattern = "PolarLocations(bolt_circle / 2, 6, start_angle=0)"
        r.details.append(
            f"Drill six {d} mm diameter through holes along Z on a centred {pcd} mm pitch circle, equally spaced from +X."
        )
    else:
        (inset,) = r.dims(p, edge_inset="inset")
        nx = 3 if form == "grid" else 2
        dx = "(length - 2 * edge_inset) / 2" if nx == 3 else "length - 2 * edge_inset"
        pattern = f"GridLocations({dx}, width - 2 * edge_inset, {nx}, 2)"
        legacy = "two outer rows of three, evenly spaced along X, with" if nx == 3 else "one at each corner with"
        layout = "two rows of three, evenly pitched in X" if nx == 3 else "a four-corner pattern"
        r.note(
            f"Drill {d} mm diameter Z-through holes, {legacy} the outer centres {inset} mm from their adjacent X and Y sides.",
            f"Ø{d} mm thru Z in {layout}. Outer centres are {inset} mm in from the adjacent X and Y edges.",
            f"Set the outer hole centres {inset} mm in from both adjacent edges. Use {layout}, drilling Ø{d} mm through along Z.",
            f"Z-through Ø{d} mm, {layout}, outer X and Y setbacks {inset} mm.",
            f"Pick up the corners {inset} mm in off both sides and drill {d} mm through the plate in {layout}.",
        )
    r.cylinder("hole_diameter", "thickness + 2", at="(0, 0, thickness / 2)", pattern=pattern, cut=True)


def flange(r, variant, p):
    d, t, bore, pcd, hole = r.dims(
        p, diameter="d", thickness="t", bore_diameter="bore", bolt_circle="pcd", hole_diameter="hole"
    )
    r.cylinder("diameter", "thickness", at="(0, 0, thickness / 2)")
    r.note(
        f"Make a round flange of diameter {d} mm with a {t} mm thick disk in XY.",
        f"Flange disk Ø{d} mm, thickness {t} mm in Z.",
        f"Create an XY disk {t} mm thick with diameter {d} mm for the flange.",
        f"Disk: XY, Ø{d} × {t} mm thick.",
        f"Turn the flange blank to {d} mm across and face it to {t} mm thick along Z.",
    )
    front = "thickness"
    back = "0"
    if "hub" in variant:
        hub, height = r.dims(p, hub_diameter="hub", hub_height="height")
        r.cylinder("hub_diameter", "hub_height", at="(0, 0, thickness + hub_height / 2)")
        front = "thickness + hub_height"
        r.note(
            f"Add a coaxial hub {hub} mm in diameter projecting {height} mm above the upper face.",
            f"Upper hub concentric, Ø{hub} mm × {height} mm projection.",
            f"Add a {height} mm high cylindrical hub of diameter {hub} mm to the middle of the +Z face.",
            f"Top hub: Ø{hub} mm, coaxial, +{height} mm from disk face.",
            f"Leave a {hub} mm diameter hub in the middle, standing {height} mm proud of the top face.",
        )
    if variant.startswith("double"):
        rear, rear_height = r.dims(p, rear_diameter="back", rear_height="rear_height")
        r.cylinder("rear_diameter", "rear_height", at="(0, 0, -rear_height / 2)")
        back = "rear_height"
        r.details.append(f"Add a second coaxial hub of diameter {rear} mm projecting {rear_height} mm below the disk.")
    bore_height = f"{front} + {back} + 2" if back != "0" else f"{front} + 2"
    bore_centre = f"({front} - {back}) / 2" if back != "0" else f"({front}) / 2"
    r.cylinder("bore_diameter", bore_height, at=f"(0, 0, {bore_centre})", cut=True)
    count = 4 if variant.endswith("four") else 6
    phase = 45 if variant == "clocked_hub_four" else 30 if variant == "clocked_flat_six" else 0
    first = f"at {phase} degrees from +X toward +Y" if phase else "on +X"
    pattern = f"PolarLocations(bolt_circle / 2, {count}, start_angle={phase})"
    r.cylinder("hole_diameter", "thickness + 2", at="(0, 0, thickness / 2)", pattern=pattern, cut=True)
    r.note(
        f"Bore a {bore} mm diameter through hole on the disk axis. Put {count} {hole} mm diameter through holes in the disk, spaced uniformly on a {pcd} mm pitch circle centred on the disk axis with the first centre {first}.",
        f"Axial thru bore Ø{bore} mm. Flange drill pattern: {count} × Ø{hole} thru, equally spaced on concentric Ø{pcd} mm PCD. First centre {first}.",
        f"Cut a {bore} mm through bore down the axis. Space {count} through holes of diameter {hole} mm uniformly around a centred {pcd} mm pitch circle, starting {first}.",
        f"Centre bore Ø{bore} mm through. Disk: {count} equal-pitch Ø{hole} mm thru holes, Ø{pcd} mm PCD, first {first}.",
        f"Bore the centre all the way through at {bore} mm. Index off {first.removeprefix('at ').removeprefix('on ')} and drill {count} equally spaced {hole} mm holes through the disk on a concentric {pcd} mm bolt circle.",
    )


def l_bracket(r, variant, p):
    x, y, h, t, d = r.dims(p, length="x", foot_length="y", height="height", thickness="t", hole_diameter="d")
    base_y, upright_z = r.dims(p, foot_y="base_y", upright_z="upright_z")
    r.box("length", "foot_length", "thickness", at="(0, foot_length / 2, thickness / 2)")
    r.box("length", "thickness", "height - thickness", at="(0, thickness / 2, (height + thickness) / 2)")
    r.note(
        f"Make a right-angle bracket {x} mm wide along X. The foot spans Y=0 to {y} mm and Z=0 to {t} mm. The upright rises to Z={h} mm at the Y=0 edge and occupies the first {t} mm along Y.",
        f"Angle bracket width in X {x} mm. Foot Y 0–{y} and Z 0–{t} mm. Upright Y 0–{t} mm, top Z={h} mm.",
        f"Build a {x} mm wide bracket along X with its foot spanning Y=0 to {y} mm and Z=0 to {t} mm. Raise the upright to Z={h} mm over the first {t} mm of Y.",
        f"L section, {x} mm in X. Foot [0,{y}] Y × [0,{t}] Z. Upright [0,{t}] Y, top Z={h}. Dimensions in mm.",
        f"Use a {x} mm wide angle with {t} mm stock. From the heel at Y=0 and underside Z=0, give it a {y} mm foot in +Y and a {h} mm rise over the first {t} mm in Y.",
    )
    foot, upright = {
        "one_each": (1, 1),
        "two_upright": (1, 2),
        "two_each": (2, 2),
        "three_each": (3, 3),
        "upright_slots": (1, 2),
    }[variant]
    (pitch,) = r.dims(p, pitch="pitch") if foot > 1 or upright > 1 else (0,)
    for label, n, axis, datum, value, at in (
        ("foot", foot, "Z", "Y", base_y, "(0, foot_y, thickness / 2)"),
        ("upright", upright, "Y", "Z", upright_z, "(0, thickness / 2, upright_z)"),
    ):
        pattern = f"GridLocations(pitch, 1, {n}, 1)" if n > 1 else None
        position = f"centred across X with {pitch} mm between neighbours" if n > 1 else "on the X centreline"
        if label == "upright" and variant == "upright_slots":
            (slot,) = r.dims(p, slot_length="slot_length")
            r.prism(
                "SlotOverall(slot_length, hole_diameter, rotation=90)",
                "Plane(origin=(0, thickness + 1, upright_z), x_dir=(1, 0, 0), z_dir=(0, -1, 0))",
                "thickness + 2",
                pattern=pattern,
                cut=True,
            )
            r.note(
                f"Cut two vertical obround Y-through slots in the upright, centred at Z={upright_z} mm, {position}. Each is {slot} mm tip to tip along Z and {d} mm wide.",
                f"Upright: 2 vertical obrounds, {slot} mm in Z overall × {d} mm wide, thru Y. Centre Z={upright_z} mm, X pitch {pitch} mm, symmetric in X.",
                f"At Z={upright_z} mm, cut a symmetric pair of Y-through obround slots {pitch} mm apart along X, each {slot} mm tall overall and {d} mm wide.",
                f"Upright obrounds, 2 × {slot} Z overall × {d} wide (mm), thru Y. Z={upright_z} mm, {position}.",
                f"Mill two upright slots all the way through the web in Y. Keep them {slot} mm end to end vertically and {d} mm wide with half-round ends. Set both centres at Z={upright_z} mm and {position}.",
            )
            continue
        r.cylinder("hole_diameter", "thickness + 2", at=at, pattern=pattern, along_y=label == "upright", cut=True)
        holes = "holes" if n > 1 else "hole"
        r.note(
            f"In the {label}, drill {n} {axis}-through {holes} of diameter {d} mm at {datum}={value} mm, {position}.",
            f"{label.capitalize()}: {n} × Ø{d} mm thru {axis}, {datum}={value} mm, {position}.",
            f"On the {label} at {datum}={value} mm, place {n} {holes} {position} and drill Ø{d} mm through along {axis}.",
            f"{label.capitalize()} drill: {n} × Ø{d} mm; thru {axis}; {datum}={value} mm; {position}.",
            f"Set the {label} drill at {datum}={value} mm, {position}. Drill {n} {holes} {d} mm across, right through in {axis}.",
        )


def spacer(r, variant, p):
    d, h, bore = r.dims(p, diameter="d", height="height", bore_diameter="bore")
    if variant.startswith("hex"):
        r.prism("RegularPolygon(diameter / 2, 6)", "Plane.XY", "height")
        outline = f"a regular hexagonal section measuring {d} mm across opposite vertices, with a vertex on +X"
        section = f"regular hexagon with {d} mm across opposite vertices and a vertex on +X"
    else:
        r.cylinder("diameter", "height", at="(0, 0, height / 2)")
        outline = f"a round section of diameter {d} mm"
        section = f"round Ø{d} mm"
    r.note(
        f"Make a {h} mm long Z-axis spacer with {outline}. Drill a centred {bore} mm diameter through bore along Z.",
        f"Spacer, Z length {h} mm, section {section}. Concentric Ø{bore} mm thru bore.",
        f"Create a {section} section, extend it {h} mm along Z, and bore the centre through to {bore} mm.",
        f"Z spacer: {h} mm long, {section}. Axis bore Ø{bore} mm through.",
        f"Face the {section} stock to {h} mm along Z. Bore it on centre at {bore} mm, right through.",
    )
    r.cylinder("bore_diameter", "height + 2", at="(0, 0, height / 2)", cut=True)
    if variant.endswith("recess"):
        recess, depth = r.dims(p, recess_diameter="recess", recess_depth="depth")
        r.cylinder("recess_diameter", "recess_depth + 1", at="(0, 0, height - (recess_depth - 1) / 2)", cut=True)
        r.details.append(f"From the +Z end, counterbore to diameter {recess} mm for a depth of {depth} mm.")


def washer(r, variant, p):
    d, bore, t = r.dims(p, diameter="d", bore_diameter="bore", thickness="t")
    if variant == "flat":
        r.reference_style = "algebra"
    r.cylinder("diameter", "thickness", at="(0, 0, thickness / 2)")
    r.cylinder("bore_diameter", "thickness + 2", at="(0, 0, thickness / 2)", cut=True)
    r.note(
        f"Make a flat circular washer in XY, {d} mm outside diameter, {bore} mm bore diameter and {t} mm axial thickness.",
        f"Flat XY washer, OD {d} mm, concentric ID {bore} mm, thickness {t} mm in Z.",
        f"Make a {t} mm thick disk parallel to XY with an outside diameter of {d} mm and cut a centred Ø{bore} mm bore through it.",
        f"Washer: Ø{d} OD, Ø{bore} ID, {t} thick (mm), flat in XY.",
        f"Turn a flat washer to {d} mm outside and {t} mm thick along Z. Open the centre all the way through to {bore} mm.",
    )
    if variant.endswith("bevel"):
        (bevel,) = r.dims(p, chamfer_size="bevel")
        edge = "outside" if variant.startswith("outer") else "inside"
        index = "-1" if edge == "outside" else "0"
        r.edge("chamfer", f"group_by(Axis.Z)[-1].sort_by(lambda edge: edge.length)[{index}]", "chamfer_size")
        r.note(
            f"On the +Z face apply a {bevel} mm equal-leg chamfer to the {edge} circular edge only.",
            f"Top {edge} rim only: {bevel} mm × 45° chamfer.",
            f"Bevel only the {edge} circular edge at the +Z end by {bevel} mm on both adjoining faces.",
            f"Upper {edge} rim only, chamfer {bevel} mm equal legs.",
            f"Break just the top {edge} corner with a {bevel} mm chamfer at 45 degrees.",
        )
    if variant == "rebated":
        rebate, depth = r.dims(p, rebate_diameter="rebate", rebate_depth="depth")
        r.cylinder("rebate_diameter", "rebate_depth + 1", at="(0, 0, thickness - (rebate_depth - 1) / 2)", cut=True)
        r.details.append(f"Recess the bore to {rebate} mm diameter for the uppermost {depth} mm of thickness.")


def enclosure(r, variant, p):
    x, y, h, wall, floor = r.dims(p, length="x", width="y", height="height", wall="wall", floor="floor")
    r.box("length", "width", "height", at="(0, 0, height / 2)")
    r.box(
        "length - 2 * wall", "width - 2 * wall", "height - floor + 1", at="(0, 0, (height + floor + 1) / 2)", cut=True
    )
    r.note(
        f"Make an open-top rectangular enclosure with outer dimensions {x} mm along X, {y} mm along Y and {h} mm along Z. Leave {wall} mm walls on all four sides and a {floor} mm bottom.",
        f"Open +Z box, outer X {x} × Y {y} × Z {h} mm, four walls {wall} mm, floor {floor} mm.",
        f"Hollow out the top of a block {x} mm in X, {y} mm in Y and {h} mm in Z, retaining four {wall} mm sidewalls and a {floor} mm floor.",
        f"Enclosure OD in mm: X {x}, Y {y}, Z {h}. Top open. Sidewalls {wall}; bottom {floor}.",
        f"Pocket down from the top of a {x} X by {y} Y by {h} Z mm blank. Leave {wall} mm all round and {floor} mm under the pocket.",
    )
    if variant == "plain":
        return
    boss, height = r.dims(p, post_diameter="boss", post_height="boss_height")
    pattern = None
    if variant == "one_drilled":
        arrangement = "one post at the enclosure centre"
    else:
        (px,) = r.dims(p, pitch_x="pitch_x")
        arrangement = f"two posts in one centred row along X with {px} mm pitch"
        pattern = "GridLocations(pitch_x, 1, 2, 1)"
        if variant.startswith("four"):
            (py,) = r.dims(p, pitch_y="pitch_y")
            arrangement = f"four posts in a centred 2 by 2 grid with {px} mm X pitch and {py} mm Y pitch"
            pattern = "GridLocations(pitch_x, pitch_y, 2, 2)"
    r.cylinder("post_diameter", "post_height", at="(0, 0, floor + post_height / 2)", pattern=pattern)
    r.note(
        f"Add {arrangement}, each {boss} mm in diameter and rising {height} mm from the inside floor.",
        f"Inside floor supports {arrangement}. Posts Ø{boss} mm and {height} mm tall above the floor.",
        f"Place {arrangement} on the inside floor. Give every post a {boss} mm diameter and extend it {height} mm up.",
        f"Posts: {arrangement}; Ø{boss} × {height} mm above floor.",
        f"Leave {arrangement} at {boss} mm diameter and {height} mm proud of the pocket floor.",
    )
    if variant.endswith("drilled"):
        (d,) = r.dims(p, drill_diameter="d")
        r.prism("Circle(drill_diameter / 2)", "Plane.XY.offset(floor)", "post_height + 1", pattern=pattern, cut=True)
        r.note(
            f"Drill each post on-axis with a {d} mm diameter blind hole ending exactly at the inside floor plane.",
            f"Axial blind drill Ø{d} mm per post, entry at top and floor flush with the inside enclosure floor.",
            f"Cut a centred hole of diameter {d} mm into the top of each post along Z. Stop at the inside floor plane.",
            f"Post bore Ø{d} mm, on-axis, from top to enclosure floor plane.",
            f"Drill each post dead on centre at {d} mm diameter, stopping level with the inside bottom of the case.",
        )


def shaft(r, variant, p):
    count = 3 if variant.startswith("three") else 2
    steps = []
    heights = []
    for i in range(1, count + 1):
        diameter, length = f"diameter_{i}", f"length_{i}"
        d, h = r.dims(p, **{diameter: f"d{i}", length: f"h{i}"})
        centre = " + ".join([*heights, f"{length} / 2"])
        r.cylinder(diameter, length, at=f"(0, 0, {centre})")
        steps.append((d, h))
        heights.append(length)
    order = ", then ".join(f"{d} mm diameter for {h} mm" for d, h in steps)
    pairs = ", then ".join(f"Ø{d} × {h} mm" for d, h in steps)
    r.note(
        "Make a coaxial stepped shaft on Z. From the lower end upward, use "
        + order
        + " of axial length for each step.",
        f"Stepped shaft, common Z axis. Diameters × axial lengths from bottom up: {pairs}.",
        f"Stack coaxial Z cylinders without gaps. Starting at the bottom use {order} of axial length at each diameter.",
        f"Shaft, common Z axis, bottom to top (diameter × length): {pairs}.",
        f"Turn the shaft in steps, working from the lower end up the Z axis: {order} of axial length.",
    )
    if variant.endswith("beveled"):
        (length,) = r.dims(p, chamfer_size="bevel")
        r.edge("chamfer", "group_by(Axis.Z)[-1]", "chamfer_size")
        r.details.append(f"Chamfer the circular rim at the uppermost end with a {length} mm equal-leg bevel.")


def pocket_block(r, variant, p):
    x, y, t = r.dims(p, length="x", width="y", thickness="t")
    rectangular_stock(r, x, y, t, "Make a block")
    if variant != "through_slot":
        px, py, depth = r.dims(p, pocket_x="px", pocket_y="py", pocket_depth="depth")
        pattern = None
        x_position = "0"
        if variant == "center_pocket":
            where = "one centred"
        else:
            (offset,) = r.dims(p, offset="offset")
            if variant == "two_pockets":
                where = f"two pockets at X=±{offset} mm and Y=0 relative to the block centre"
                pattern = "GridLocations(2 * offset, 1, 2, 1)"
            else:
                where = f"one pocket at X=-{offset} mm and Y=0 relative to the block centre"
                x_position = "-offset"
        r.box(
            "pocket_x",
            "pocket_y",
            "pocket_depth + 1",
            at=f"({x_position}, 0, thickness - (pocket_depth - 1) / 2)",
            pattern=pattern,
            cut=True,
        )
        legacy = f"Mill {where} from +Z. Each rectangular pocket measures {px} mm along X by {py} mm along Y and is {depth} mm deep, with square corners."
        if variant == "center_pocket":
            r.note(
                legacy,
                f"Top pocket, centred, {px} mm X × {py} mm Y × {depth} mm deep, square corners.",
                f"Cut a square-cornered pocket into the top centre of the block, {px} mm along X and {py} mm along Y. Stop {depth} mm below the top.",
                f"+Z pocket: centred, {px} X × {py} Y, depth {depth} mm, square corners.",
                f"Mill one pocket from the top on centre. Go {depth} mm down and leave a {px} mm X by {py} mm Y opening with sharp corners.",
            )
        else:
            r.details.append(legacy)
    if "slot" in variant:
        sx, sy = r.dims(p, slot_x="sx", slot_y="sy")
        a = offset if variant == "pocket_and_slot" else 0
        r.prism(
            "Rectangle(slot_x, slot_y)",
            "Plane.XY.offset(-1)",
            "thickness + 2",
            pattern="Locations((offset, 0))" if a else None,
            cut=True,
        )
        legacy = f"Cut a rectangular Z-through slot {sx} mm along X by {sy} mm along Y, centred at X={a} mm and Y=0 relative to the block centre."
        if a:
            r.details.append(legacy)
        else:
            r.note(
                legacy,
                f"Central rectangular aperture, X {sx} × Y {sy} mm, through Z.",
                f"Open a rectangle through the thickness along Z, centred on the block, measuring {sx} mm across X and {sy} mm across Y.",
                f"Centre slot: {sx} X × {sy} Y (mm), square corners, thru Z.",
                f"Mill a square-cornered opening completely through the middle, {sx} mm in X and {sy} mm in Y.",
            )


def slotted_plate(r, variant, p):
    x, y, t, length, width = r.dims(p, length="x", width="y", thickness="t", slot_length="length", slot_width="width")
    rectangular_stock(r, x, y, t)
    (pitch,) = r.dims(p, pitch="pitch") if variant not in {"single_x", "single_y"} else (0,)
    plane = "Plane.XY.offset(-1)"
    if variant in {"single_x", "single_y"}:
        axis = variant[-1].upper()
        slot = (
            "SlotOverall(slot_length, slot_width, rotation=90)"
            if axis == "Y"
            else "SlotOverall(slot_length, slot_width)"
        )
        r.prism(slot, plane, "thickness + 2", cut=True)
        where = f"one centred slot running along {axis}"
        layout = f"one slot on the plate centre, long axis {axis}"
    elif variant == "parallel_y":
        r.prism(
            "SlotOverall(slot_length, slot_width, rotation=90)",
            plane,
            "thickness + 2",
            pattern="GridLocations(pitch, 1, 3, 1)",
            cut=True,
        )
        where = f"three slots running along Y, evenly spaced with {pitch} mm X pitch and centred as a group"
    elif variant == "cross_pair":
        r.prism(
            "SlotOverall(slot_length, slot_width)",
            plane,
            "thickness + 2",
            pattern="Locations((0, -pitch / 2))",
            cut=True,
        )
        r.prism(
            "SlotOverall(slot_length, slot_width, rotation=90)",
            plane,
            "thickness + 2",
            pattern="Locations((0, pitch / 2))",
            cut=True,
        )
        where = f"two slots along X at negative Y and along Y at positive Y, centred at X=0 and Y=±{pitch / 2:g} mm relative to the plate centre"
    else:
        r.prism(
            "SlotOverall(slot_length, slot_width)",
            plane,
            "thickness + 2",
            pattern="GridLocations(1, pitch, 1, 2)",
            cut=True,
        )
        where = f"two slots both along X, centred at X=0 and Y=±{pitch / 2:g} mm relative to the plate centre"
        layout = f"two slots along X, X=0 and Y=±{pitch / 2:g} mm relative to the plate centre"
    legacy = f"Cut {where}. Each is an obround Z-through slot, {length} mm tip to tip and {width} mm wide, with semicircular ends."
    if variant in {"parallel_y", "cross_pair"}:
        r.details.append(legacy)
    else:
        r.note(
            legacy,
            f"Z-through obrounds: {layout}. Overall length {length} mm, width {width} mm, full-radius ends.",
            f"Machine {layout}. Make them {width} mm wide with semicircular ends {length} mm apart tip to tip, through along Z.",
            f"Through Z, obround {length} overall × {width} wide (mm): {layout}.",
            f"Mill {layout}. Go right through, keeping {width} mm across and {length} mm between the tips of the half-round ends.",
        )


def hole_plate(r, variant, p):
    x, y, t, d, top, pitch = r.dims(
        p, length="x", width="y", thickness="t", hole_diameter="d", opening_diameter="top", pitch="pitch"
    )
    rectangular_stock(r, x, y, t)
    pattern = "GridLocations(pitch, 1, 2, 1)"
    where = f"a pair {pitch} mm apart along X and symmetric about the plate centre"
    if variant == "bore_grid":
        (py,) = r.dims(p, pitch_y="pitch_y")
        pattern = "GridLocations(pitch, pitch_y, 2, 2)"
        where = f"a centred 2 by 2 grid at {pitch} mm X pitch and {py} mm Y pitch"
    r.note(
        f"Drill {d} mm diameter Z-through holes in {where}.",
        f"Ø{d} mm thru Z, {where}.",
        f"Lay out {where} and drill the {d} mm diameter holes right through in Z.",
        f"Z drilling: Ø{d} mm thru, {where}.",
        f"Set out {where}, then run a {d} mm drill all the way through the plate at each point along Z.",
    )
    r.cylinder("hole_diameter", "thickness + 2", at="(0, 0, thickness / 2)", pattern=pattern, cut=True)
    mixed = variant == "mixed_pair"
    if variant != "sink_pair":
        (depth,) = r.dims(p, counterbore_depth="depth")
        r.cylinder(
            "opening_diameter",
            "counterbore_depth + 1",
            at="(-pitch / 2, 0, thickness - (counterbore_depth - 1) / 2)"
            if mixed
            else "(0, 0, thickness - (counterbore_depth - 1) / 2)",
            pattern=None if mixed else pattern,
            cut=True,
        )
        which = "the negative-X hole" if mixed else "every hole"
        r.note(
            f"From +Z, counterbore {which} to diameter {top} mm and depth {depth} mm.",
            f"Upper counterbore at {which}: Ø{top} mm × {depth} mm deep.",
            f"Open {which} to {top} mm diameter from the top, stopping {depth} mm below that face.",
            f"+Z counterbore Ø{top} mm, depth {depth} mm, {which}.",
            f"Spotface {which} from the upper side at {top} mm diameter and take it down {depth} mm.",
        )
    if variant == "sink_pair" or mixed:
        r.cone(
            "hole_diameter",
            "opening_diameter",
            "(opening_diameter - hole_diameter) / 2",
            at=f"({'pitch / 2' if mixed else '0'}, 0, thickness - (opening_diameter - hole_diameter) / 4)",
            pattern=None if mixed else pattern,
            cut=True,
        )
        which = "the positive-X hole" if mixed else "every hole"
        r.note(
            f"From +Z, countersink {which} to {top} mm opening diameter with a 90 degree included angle.",
            f"Upper face countersink at {which}: Ø{top} mm mouth, 90° included.",
            f"Countersink {which} on the +Z side using a 90° included taper, ending with a {top} mm diameter at the face.",
            f"Countersink, top, {which}: 90° included, Ø{top} mm at entry.",
            f"Take a 90-degree countersink to {which} from the upper face and open it out to {top} mm at the mouth.",
        )


def boss_plate(r, variant, p):
    x, y, t, d, h, bore = r.dims(
        p, length="x", width="y", thickness="t", boss_diameter="d", boss_height="height", bore_diameter="bore"
    )
    r.box("length", "width", "thickness", at="(0, 0, thickness / 2)")
    r.note(
        f"Make an XY base plate {x} mm along X, {y} mm along Y and {t} mm thick.",
        f"Base rectangle in XY, {x} × {y} mm, {t} mm thick along Z.",
        f"Create the base from {t} mm stock with length {x} mm in X and width {y} mm in Y.",
        f"XY base: {x} X × {y} Y × {t} Z (mm).",
        f"Start with a {t} mm thick blank, {x} mm long in X and {y} mm wide in Y.",
    )
    (pitch,) = r.dims(p, pitch="pitch") if variant.startswith("paired") else (0,)
    pattern = "GridLocations(pitch, 1, 2, 1)" if pitch else None
    at = "(0, 0, thickness + boss_height / 2)"
    where = f"a pair of bosses at {pitch} mm X pitch, symmetric about the plate centre" if pitch else "a centred boss"
    if variant.startswith("square"):
        outline = f"square with {d} mm sides parallel to X and Y"
        r.box("boss_diameter", "boss_diameter", "boss_height", at=at, pattern=pattern)
        r.details.append(f"Add {where} on top, {outline}, rising {h} mm above the base.")
    elif variant == "tapered_through":
        (tip,) = r.dims(p, tip_diameter="tip")
        r.cone("boss_diameter", "tip_diameter", "boss_height", at=at)
        r.note(
            f"Add a centred circular boss tapering from diameter {d} mm at the plate surface to {tip} mm at its top, {h} mm above the plate.",
            f"Concentric tapered boss, Ø{d} mm at the foot, Ø{tip} mm at the top, rise {h} mm from base.",
            f"Centre a {h} mm high circular boss on the base. Taper it from {d} mm diameter at the joint to {tip} mm diameter at the top.",
            f"Centred frustum on +Z, Ø{d} bottom, Ø{tip} top, {h} mm tall.",
            f"Leave a boss on centre, {h} mm proud, turned down from {d} mm at the base to {tip} mm across at the free end.",
        )
    else:
        r.cylinder("boss_diameter", "boss_height", at=at, pattern=pattern)
        if pitch:
            r.details.append(f"Add {where} on top, round with a {d} mm diameter, rising {h} mm above the base.")
        else:
            r.note(
                f"Add {where} on top, round with a {d} mm diameter, rising {h} mm above the base.",
                f"Central top boss, Ø{d} mm, height {h} mm above plate.",
                f"Raise a cylinder of diameter {d} mm by {h} mm from the centre of the top face.",
                f"Top: centred round boss Ø{d} × {h} mm high.",
                f"Leave a round boss in the middle at {d} mm across and {h} mm proud of the plate.",
            )
    if variant.endswith("through"):
        r.cylinder(
            "bore_diameter", "thickness + boss_height + 2", at="(0, 0, (thickness + boss_height) / 2)", cut=True
        )
        r.note(
            f"Give each boss a centred Z-axis hole of diameter {bore} mm, through the boss and base.",
            f"Boss axis Ø{bore} mm, thru boss and base along Z.",
            f"Drill on the boss centre along Z with a {bore} mm diameter hole through both boss and plate.",
            f"Centred Z bore Ø{bore} mm, thru both layers.",
            f"Run a {bore} mm drill on centre right through the boss and plate in Z.",
        )
    else:
        (depth,) = r.dims(p, bore_depth="depth")
        r.cylinder(
            "bore_diameter",
            "bore_depth + 1",
            at="(0, 0, thickness + boss_height - (bore_depth - 1) / 2)",
            pattern=pattern,
            cut=True,
        )
        r.note(
            f"Give each boss a centred Z-axis hole of diameter {bore} mm, {depth} mm deep from the boss top.",
            f"Blind axial hole per boss: Ø{bore} mm × {depth} mm deep from top.",
            f"Cut a {bore} mm diameter hole on each boss centreline along Z, descending {depth} mm from its top.",
            f"Boss bore on axis, Ø{bore} mm × {depth} mm blind, entry at boss top.",
            f"Drill down on centre from each boss top at {bore} mm diameter and stop {depth} mm in.",
        )


def heat_sink(r, variant, p):
    x, y, t, h, fin, pitch, count = r.dims(
        p, length="x", width="y", thickness="t", fin_height="height", fin_width="fin", pitch="pitch", fin_count="count"
    )
    r.box("length", "width", "thickness", at="(0, 0, thickness / 2)")
    r.details.append(f"Make a heat sink with an XY base {x} mm along X, {y} mm along Y, and {t} mm thick.")
    r.box(
        "fin_width",
        "width",
        "fin_height",
        at="(0, 0, thickness + fin_height / 2)",
        pattern="GridLocations(pitch, 1, fin_count, 1)",
    )
    r.details.append(
        f"On top place {count} parallel fins running the full Y length, each {fin} mm thick along X and {h} mm high above the base. Centre the array along X with {pitch} mm pitch."
    )
    if variant == "crosscut_fins":
        (gap,) = r.dims(p, gap="gap")
        r.box("length + 2", "gap", "fin_height + 1", at="(0, 0, thickness + (fin_height + 1) / 2)", cut=True)
        r.details.append(
            f"Machine a {gap} mm wide transverse gap centred at Y=0 relative to the base centre, across all fins along X and down to the top of the base."
        )


def channel(r, variant, p):
    x, y, h, t = r.dims(p, length="x", width="y", height="height", thickness="t")
    r.box("length", "width", "height", at="(0, 0, height / 2)")
    r.box(
        "length + 2",
        "width - 2 * thickness",
        "height - thickness + 1",
        at="(0, 0, (height + thickness + 1) / 2)",
        cut=True,
    )
    r.details.append(
        f"Make a channel open at both X ends with length {x} mm along X, outside width {y} mm along Y and height {h} mm along Z. The channel has a {t} mm floor and two {t} mm side walls and opens upward."
    )
    if variant == "c_channel":
        (lip,) = r.dims(p, lip="lip")
        r.box(
            "length",
            "lip",
            "thickness",
            at="(0, 0, height - thickness / 2)",
            pattern="GridLocations(1, width - 2 * thickness - lip, 1, 2)",
        )
        r.details.append(
            f"At the top add two inward-facing lips, flush with the top edges, each the full X length and {t} mm thick. Each extends {lip} mm inward from its wall's inside face."
        )


def gusset(r, variant, p):
    x, y, h, t, run, rise, rib = r.dims(
        p, length="x", width="y", height="height", thickness="t", run="run", rise="rise", rib_width="rib"
    )
    r.box("length", "width", "thickness", at="(length / 2, 0, thickness / 2)")
    r.box("thickness", "width", "height - thickness", at="(thickness / 2, 0, (height + thickness) / 2)")
    r.details.append(
        f"Make a support with a {t} mm thick XY base spanning X=0 to {x} mm and {y} mm along Y, centred across Y. Add a full-width vertical wall spanning X=0 to {t} mm, rising to Z={h} mm above the bottom."
    )
    (pitch,) = r.dims(p, pitch="pitch") if variant == "two_ribs" else (0,)
    offset = "centre_y + rib_width / 2" if pitch else "rib_width / 2"
    plane = f"Plane(origin=(thickness, {offset}, thickness), x_dir=(1, 0, 0), z_dir=(0, -1, 0))"
    r.prism(
        "Polygon((0, 0), (run, 0), (0, rise), align=None)",
        plane,
        "rib_width",
        repeat="centre_y in (-pitch / 2, pitch / 2)" if pitch else None,
    )
    where = f"two ribs symmetric about the base centreline Y=0 with {pitch} mm spacing" if pitch else "one centred rib"
    r.details.append(
        f"Add {where}, {rib} mm thick along Y. Each rib's XZ section is a right triangle with its square corner at the inside junction of the base and wall, a {run} mm leg along +X and a {rise} mm leg along +Z."
    )


def bearing_housing(r, variant, p):
    x, y, t, housing, h, bore, z, pitch, mount = r.dims(
        p,
        length="x",
        width="y",
        foot_thickness="t",
        housing_width="housing",
        housing_height="height",
        bore_diameter="bore",
        bore_offset="z",
        mount_pitch="pitch",
        mount_diameter="mount",
    )
    r.box("length", "width", "foot_thickness", at="(0, 0, foot_thickness / 2)")
    r.box("housing_width", "width", "housing_height", at="(0, 0, foot_thickness + housing_height / 2)")
    r.cylinder("bore_diameter", "width + 2", at="(0, 0, foot_thickness + bore_offset)", along_y=True, cut=True)
    r.cylinder(
        "mount_diameter",
        "foot_thickness + 2",
        at="(0, 0, foot_thickness / 2)",
        pattern="GridLocations(mount_pitch, 1, 2, 1)",
        cut=True,
    )
    r.details.extend(
        (
            f"Make a footed bearing housing with a {x} mm X by {y} mm Y mounting foot, {t} mm thick along Z. "
            f"On top, centre a rectangular housing {housing} mm along X, the full {y} mm along Y, and {h} mm tall above the foot.",
            f"Bore the housing through along Y at X=0, with the bore axis {z} mm above the top of the foot and diameter {bore} mm.",
            f"Drill two {mount} mm diameter mounting holes through the foot along Z, on Y=0 and centred as a pair at {pitch} mm pitch along X.",
        )
    )
    if variant == "shouldered_bore":
        seat, depth = r.dims(p, seat_diameter="seat", seat_depth="depth")
        r.cylinder(
            "seat_diameter",
            "seat_depth + 1",
            along_y=True,
            cut=True,
            at="(0, (width - seat_depth + 1) / 2, foot_thickness + bore_offset)",
        )
        r.details.append(
            f"From the +Y face, counterbore the housing hole to {seat} mm diameter for a depth of {depth} mm."
        )


BUILDERS = {
    "plate": plate,
    "flange": flange,
    "l_bracket": l_bracket,
    "spacer": spacer,
    "washer": washer,
    "enclosure": enclosure,
    "shaft": shaft,
    "pocket_block": pocket_block,
    "slotted_plate": slotted_plate,
    "hole_plate": hole_plate,
    "boss_plate": boss_plate,
    "heat_sink": heat_sink,
    "channel": channel,
    "gusset": gusset,
    "bearing_housing": bearing_housing,
}


def recipe(family, variant, param):
    result = Recipe()
    BUILDERS[family](result, variant, param)
    return result
