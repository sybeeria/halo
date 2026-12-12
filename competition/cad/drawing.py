"""Supplemental checks for explicit metric drawing callouts on simple stock."""

import math
import re

from competition.cad.inspection import inspect_spec

_AXES = "XYZ"
_VALUE = r"(\d{1,7}(?:\.\d{1,7})?)"
_MM = rf"(?<![\w.+-]){_VALUE}(?: *mm)?\b"
_WORDS = "one two three four five six seven eight nine ten".split()
_NUM = rf"(\d{{1,2}}|{'|'.join(_WORDS)})"
_STOCK = r"\b(?:plate|blank|stock|block|box|envelope|cuboid)\b"
_CUT = r"\b(?:pocket|recess|window|slot|aperture|opening)\b"
_DRILL = r"\b(?:holes?|bores?|drill(?:ing|ed)?)\b"
_STOCK_CHANGE = (
    r"\b(?:rotat\w*|mirror\w*|scal\w*|trim\w*|saw\w*|reduce\w*|remove\w*|shorten\w*|resize\w*|"
    r"finish\w* to|(?:machin\w*|fac(?:e[ds]?|ing)|mill\w*|grind\w*|plan(?:e[ds]?|ing)|shav\w*) "
    r"(?:to|off|down|\d+(?:\.\d+)? *(?:mm *)?(?:of (?:stock|material) )?(?:off|from))|taper\w*|"
    r"widen\w*|enlarge\w*|extrud\w*|bend\w*|weld\w*|join\w*)\b"
)
_UNCERTAIN = (
    r"""["'″′±°/]|(?<![a-z])(?:cm|m|ft|inches|inch|µm|μm|um|mils?)\b|\d *in\b(?! (?:[xyz]\b|from|off|diameter))"""
    r"|\d,\d|\d{8}|\b(?:or|no|not|instead|approx\w*|about \d\w*|imperial|feet|centimet\w*|met(?:er|re)s?|"
    r"boss\w*|fins?|pads?|ribs?|hub|posts?|upright|raise\w*|add\w*|extend\w*|project\w*|stack\w*|"
    r"degree\w*|shift\w*|move\w*|at least|at most|up to|flange|web|step\w*|walls?|shell|deepen\w*)\b"
    rf"|{_STOCK_CHANGE}"
)


def _check(feature, expected, observed):
    return {
        "feature": feature,
        "status": "match" if expected == observed else "mismatch",
        "detail": f"Expected {expected}, measured {observed}.",
    }


def _length(feature, expected, values):
    measured = ", ".join(f"{n:.12g}" for n in sorted(set(values)))
    row = _check(feature, f"{expected:.12g} mm", f"{measured} mm")
    if all(math.isclose(expected, v, abs_tol=0.010000001, rel_tol=0) for v in values):
        row["status"] = "match"
    return row


def _dimensions(line):
    labels = re.findall(rf"{_MM} +(?:(?:long|wide|high|thick) +)?(?:(?:in|along) +)?([xyz])\b", line)
    if len({axis for _, axis in labels}) != len(labels):
        return {}
    return {axis.upper(): float(value) for value, axis in labels}


def _stock(lines):
    numbered = [line for line in lines if re.search(r"\d", line)]
    if not numbered or not re.search(_STOCK, numbered[0]):
        return {}
    line = numbered[0]
    if re.search(r"\b(?:origin|center\w*|position|offset|at|from [xyz]|corner)\b", line):
        return {}
    if re.search(_CUT, line) or re.search(_DRILL, line) or len(re.findall(r"\d+(?:\.\d+)?", line)) != 3:
        return {}
    # A later unrecognized operation could change the finished envelope or the datum.
    if any(
        not re.search(rf"{_DRILL}|{_CUT}|\b(?:corners?|edges?|depth|deep|down|below|pitch|apart)\b", tail)
        for tail in numbered[1:]
    ):
        return {}
    dims = _dimensions(line)
    if set(dims) == {"X", "Y"}:
        thickness = re.search(rf"\bthickness (?:of )?{_MM}|{_MM} (?:thick\b|plate stock\b)", line)
        if thickness and set(_dimensions(line[: thickness.start()] + " " + line[thickness.end() :])) == {"X", "Y"}:
            dims["Z"] = float(thickness[1] or thickness[2])
    return dims if len(dims) == 3 and min(dims.values()) > 0 else {}


def _offsets(line, dims, cut):
    location = re.search(
        r"\bcenter(?:ed)? (?:offsets?|at) *:? *(.*?) (?:relative to|from) (?:the )?(?:plate|block|part|blank|box) center\b",
        line,
    )
    if location:
        pairs = re.findall(rf"\b([xyz]) *[=:] *([+-]?{_VALUE})(?: *mm)?\b", location[1])
        offsets = {axis.upper(): float(value) for axis, value, _ in pairs}
        if len(pairs) != len(offsets) or not offsets.keys() <= dims.keys():
            return []
    else:
        centered = re.search(
            r"\b(?:centered|center (?:slot|of the (?:block|plate))|on center|through the middle)\b", line
        )
        if not centered or re.search(
            r"\b(?:at|offset\w*|about|relative|along the|only|datum|from center)\b|[=+-] *\d|centered (?:in|on|along|over|between|to)\b",
            line,
        ):
            return []
        offsets = dict.fromkeys(dims, 0)
    return [
        _length(f"Recess {axis} offset", value, [cut["center"][_AXES.index(axis)]]) for axis, value in offsets.items()
    ]


def _rectangle(lines, cuts, bbox):
    matches = [line for line in lines if re.search(_CUT, line)]
    if len(cuts) != 1 or len(matches) != 1 or len(re.findall(_CUT, matches[0])) != 1:
        return []
    line = matches[0]
    if not re.search(r"\b(?:rectangular|square|sharp)\b", line) or re.search(_DRILL, " ".join(lines)):
        return []
    if re.search(_STOCK, re.split(_CUT, line)[0]) or re.search(
        r"\b(?:obround|round|radius|two|pair|multiple)\b", line
    ):
        return []
    extent = re.sub(r"\bat \([^()]{1,100}\)", "", line)
    extent = re.split(r"\b(?:at|offsets?|located|positioned|relative to)\b", extent)[0]
    dims = _dimensions(extent)
    if len(dims) != 2 or min(dims.values()) <= 0:
        return []
    (normal,) = set(_AXES) - dims.keys()
    if normal != "Z" and re.search(r"\b(?:top|bottom)\b", line):
        return []
    axis = re.search(r"\b(?:through|thru) (?:along |in )?([xyz])\b|[+-]([xyz]) pocket", line)
    if axis and (axis[1] or axis[2]).upper() != normal:
        return []
    cut = cuts[0]
    rows = [_check("Recess axis", normal, cut["axis"])]
    if normal != cut["axis"]:
        return rows
    for axis, size in dims.items():
        rows.append(_length(f"Recess {axis} size", size, [cut["size"][_AXES.index(axis)]]))
    following = lines[lines.index(line) + 1 :]
    if following and re.match(r" *(?:stop|go|depth)\b", following[0]):
        line += " " + following[0]
    depth = re.findall(rf"\bdepth *(?:of |[=:] *)?{_MM}|{_MM} (?:deep|below the top|down)\b", line)
    i = _AXES.index(normal)
    if len(depth) == 1:
        rows.append(_length("Recess depth", float(depth[0][0] or depth[0][1]), [cut["size"][i]]))
    elif bbox and re.search(r"\b(?:through|thru)\b", line):
        rows.append(_length("Through recess span", bbox[i], [cut["size"][i]]))
    if bbox and len(depth) == 1:
        side = re.search(r"([+-])[xyz] pocket|\b(top|bottom) pocket|\bpocket (?:from|into) the (top|bottom)\b", line)
        if side:
            face = side[1] or ("+" if (side[2] or side[3]) == "top" else "-")
            distance = bbox[i] / 2 - cut["size"][i] / 2 - (1 if face == "+" else -1) * cut["center"][i]
            rows.append(_length(f"Recess gap to {face}{normal} face", 0, [distance]))
    rows.extend(_offsets(line, dims, cut))
    return rows


def _count(word):
    return int(word) if word.isdigit() else _WORDS.index(word) + 1


def _pattern(text, bores, bbox):
    if not re.search(_DRILL, text) or re.search(
        r"stagger|counter|spotface|thread|tap\w*|stepped|blind|partial|angled|circle|pcd|\bper |"
        r"\b(?:half|sets|pairs|more|another|additional|(?:each|every) (?:faces?|sides?|ends?|rows?|corners?|plates?)|"
        r"both (?:faces|ends)|(?:on|at) both sides|either)\b",
        text,
    ):
        return []
    if len(re.findall(r"\b(?:holes?|bores?)\b", text)) > 1 or len(re.findall(r"\bdrill\w*", text)) > 1:
        return []
    patterns = re.findall(rf"\b{_NUM} rows? of {_NUM}\b|\b(four|4)[ -]corner pattern\b|\b(pair)\b", text)
    if re.search(rf"\bpair of {_NUM} holes\b|\brows? of {_NUM}(?:\.\d| *mm\b| diameter\b| *[-–] *\d| to \d)", text):
        return []
    if len(patterns) != 1 or re.search(
        r"\b(?:pins?|pegs?|slots?|notches?|ribs?|patterns|grooves?|plates|blocks|disks?|shafts?|cylinders?)\b", text
    ):
        return []
    rows, cols, corners, pair = patterns[0]
    count = 2 if pair else 4 if corners else _count(rows) * _count(cols)
    if not 1 < count <= 64:
        return []
    values = re.findall(
        rf"[ø⌀] *{_VALUE}(?: *mm)?\b|\bdiameter (?:of )?{_MM}|{_MM} diameter\b"
        rf"|(?<![\w.+-]){_VALUE} *mm (?:drill|holes?)\b|\bdrill {_VALUE} *mm through\b",
        text,
    )
    if len(values) != 1 or any(b["through"] is None for b in bores):
        return []
    checks = [_check("Bore count", count, len(bores))]
    if count != len(bores):
        return checks
    diameter = float(next(filter(None, values[0])))
    checks.append(_length("Bore diameter", diameter, [b["diameter"] for b in bores]))
    through = re.search(r"\b(?:through|thru)\b", text)
    if through:
        checks.append(_check("Through bores", count, sum(b["through"] for b in bores)))
    axes = re.findall(r"\b(?:through|thru) (?:in |along )?([xyz])\b|\b([xyz])[- ](?:through|thru)\b", text)
    normals = {b["axis"] for b in bores}
    if len(axes) == 1:
        axis = (axes[0][0] or axes[0][1]).upper()
        checks.append(_check("Bore axis", axis, ", ".join(sorted(normals))))
        if normals != {axis}:
            return checks
    if len(normals) != 1:
        return checks
    normal = normals.pop()
    margin = re.findall(rf"{_MM} in (?:from|off) both (?:adjacent )?(?:edges|sides)\b", text)
    for i, axis in enumerate(_AXES):
        if normal == axis:
            continue
        coords = sorted(b["center"][i] for b in bores)
        if not pair and bbox and len(margin) == 1:
            gaps = [bbox[i] / 2 + coords[0], bbox[i] / 2 - coords[-1]]
            checks.append(_length(f"Bore {axis} margin", float(margin[0]), gaps))
        pitch = re.findall(
            rf"{_MM} (?:apart along {axis}|{axis} pitch)\b|\b{axis} pitch *(?:of |[=:] *)?{_MM}", text, re.I
        )
        if len(pitch) == 1:
            locations = sorted(set(coords))
            if len(locations) >= 2:
                gaps = [b - a for a, b in zip(locations[:-1], locations[1:], strict=True)]
                feature = "Bore pitch" if pair else f"Bore {axis} pitch"
                checks.append(_length(feature, float(pitch[0][0] or pitch[0][1]), gaps))
    return checks


def additional_checks(spec: str, metrics: dict, *, previous=None) -> list[dict]:
    """Report only dimensions that the original inspection has not already checked."""
    if len(spec) > 4096 or metrics.get("solid_count", 1) != 1:
        return []
    text = " ".join(spec.lower().replace("centred", "centered").replace("centre", "center").split())
    if re.search(_UNCERTAIN, text):
        return []
    lines = re.split(r"\.(?!\d)|;", text)
    bbox = metrics.get("bbox")
    rows = []
    if bbox:
        for axis, size in _stock(lines).items():
            rows.append(_length(f"Envelope {axis}", size, [bbox[_AXES.index(axis)]]))
    if metrics.get("recesses"):
        rows.extend(_rectangle(lines, metrics["recesses"], bbox))
    if metrics.get("bores") is not None and not re.search(_CUT, text):
        rows.extend(_pattern(text, metrics["bores"], bbox))
    if not rows:
        return []
    prior = {r["feature"] for r in (inspect_spec(spec, metrics) if previous is None else previous)}
    return [r for r in rows if r["feature"] not in prior]


def _ambiguous_pitch(feature, bores):
    if feature == "Bore pitch":
        group = bores
    elif re.fullmatch("[XYZ] bore pitch", feature):
        group = [b for b in bores if b["axis"] == feature[0]]
    else:
        return False
    if len(group) < 3:
        return False
    # A single sorted list of holes cannot distinguish pitch from spacing between rows.
    for index, axis in enumerate(_AXES):
        if axis != group[0]["axis"]:
            values = [b["center"][index] for b in group]
            if max(values) - min(values) <= 0.01:
                return False
    return True


def _supported_checks(spec, metrics, checks):
    uncertain = re.search(_STOCK_CHANGE, " ".join(spec.lower().split()))
    envelope_flagged = False
    for check in checks:
        feature = check["feature"]
        if uncertain and feature.startswith("Envelope "):
            if not envelope_flagged:
                yield {"feature": "Envelope", "status": "unknown", "detail": "Finished dimensions are ambiguous."}
                envelope_flagged = True
        elif _ambiguous_pitch(feature, metrics.get("bores") or []):
            yield {"feature": feature, "status": "unknown", "detail": "Cannot assign the bores to one row."}
        else:
            yield check


def extend_report(spec, metrics, report):
    """Apply extra parsing only to the editor. The paired study always uses its frozen checker."""
    if not metrics or report.get("error"):
        return report
    checks = list(_supported_checks(spec, metrics, report["checks"]))
    extra = additional_checks(spec, metrics, previous=checks)
    if not extra:
        return {**report, "checks": checks}
    redundant = {"Specification"}
    if any(c["feature"] == "Bore count" for c in extra):
        redundant.add("Bores")
    existing = [row for row in checks if row["status"] != "unknown" or row["feature"] not in redundant]
    return {**report, "checks": existing + extra}
