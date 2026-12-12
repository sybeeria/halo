"""Compare explicit drawing dimensions with measured extents and identifiable cuts."""

import math
import re

_TOLERANCE = 0.01
_NUMBER = r"\d{1,7}(?:\.\d{1,7})?"
_LENGTH = rf"({_NUMBER})(?: *mm)?"
_TRIPLE = r" *(?:x|×|by) *".join([_LENGTH] * 3)
_AXIS = "xyz"
_COUNT_WORDS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
_COUNT = rf"(?:\d{{1,3}}|{'|'.join(_COUNT_WORDS)}|pair)"
_HOLE = r"\b(?:holes?|bores?)\b"
_RECESS = r"\b(?:pockets?|recess(?:es)?|windows?|slots?|apertures?|openings?)\b"


def _unknown(feature, detail):
    return {"feature": feature, "status": "unknown", "detail": detail}


def _compare(feature, expected, measured, matches):
    return {
        "feature": feature,
        "status": "match" if matches else "mismatch",
        "detail": f"Expected {expected}, measured {measured}.",
    }


def _length(feature, expected, values, direction=""):
    matches = all(math.isclose(value, expected, abs_tol=_TOLERANCE + 1e-9, rel_tol=0) for value in values)
    unique = sorted({round(value, 6) for value in values})
    observed = ", ".join(f"{value:.12g}" for value in unique[:4])
    if len(unique) > 4:
        observed += ", …"
    return _compare(feature, f"{expected:.12g} mm{direction}", f"{observed} mm", matches)


def _dimensions(line):
    if len(re.findall(_NUMBER, line)) != 3:
        return None
    triple = re.search(rf"(?<![.\w+-]){_TRIPLE}(?![.\w])", line)
    if triple:
        order = re.search(r"\b([xyz]) *(?:[×x,] *)?([xyz]) *(?:[×x,] *)?([xyz])\b", line)
        if order and order.groups() != tuple(_AXIS):
            return None
        return list(map(float, triple.groups()))
    prefix = re.findall(rf"\b([xyz]) *(?:[=:] *)?{_LENGTH}\b", line)
    suffix = re.findall(rf"\b{_LENGTH} +(?:(?:thick|long|wide|high) +)?(?:(?:along|in) +)?([xyz])\b", line)
    for labels in (prefix, [(axis, value) for value, axis in suffix]):
        if len(labels) == 3 and set(dict(labels)) == set(_AXIS):
            return [float(dict(labels)[axis]) for axis in _AXIS]
    return None


def _envelope(text, lines, bbox):
    if not bbox or re.search(
        r"\b(?:boss\w*|fins?|pads?|ribs?|hub|raise|extend|project\w*|posts?|upright|cylinders?|extrude|stack\w*)\b",
        text,
    ):
        return []
    sizes = []
    for line in lines:
        body = re.split(r"\b(?:with|drill|mill)\b", line.replace("start with", "start"))[0].strip()
        if not (
            re.search(r"\b(?:plate|blank|stock|block|box|envelope|overall|dimensions|bbox|cuboid)\b", body)
            or re.fullmatch(_TRIPLE, body)
        ):
            continue
        if (
            re.search(r"\b(?:cent(?:re|er)\w*|position|origin|offset|located|corner|from|to|at)\b", body)
            or re.search(_RECESS, body)
            or re.search(_HOLE, body)
        ):
            continue
        dims = _dimensions(body)
        if dims and min(dims) > 0:
            sizes.append(dims)
    if len(sizes) != 1:
        return []
    return [_length(f"Envelope {axis}", want, [got]) for axis, want, got in zip("XYZ", sizes[0], bbox, strict=True)]


def _pitch(line, bores):
    pitch = re.findall(
        rf"\b(?:([xyz]) +)?(?:pitch|spacing) *(?:of |[=:] *)?{_LENGTH}\b"
        rf"|\b{_LENGTH} +(?:([xyz]) +)?(?:pitch|apart|between neighbou?rs|spacing)\b",
        line,
    )
    if len(pitch) != 1 or len(bores) < 2:
        return None
    before, right, left, after = pitch[0]
    expected = float(right or left)
    directions = set(re.findall(r"\b(?:across|apart along|pitch [\d.]+(?: *mm)? along) ([xyz])\b", line))
    if before or after:
        directions.add(before or after)
    centers = [bore["center"] for bore in bores]
    if not directions and len(centers) == 2:
        normal = "XYZ".index(bores[0]["axis"])
        transverse = ([v for i, v in enumerate(center) if i != normal] for center in centers)
        return _length("Bore pitch", expected, [math.dist(*transverse)])
    if len(directions) != 1:
        return None
    axis = directions.pop()
    if axis.upper() == bores[0]["axis"]:
        return None
    coords = sorted(center[_AXIS.index(axis)] for center in centers)
    gaps = [b - a for a, b in zip(coords[:-1], coords[1:], strict=True)]
    return _length("Bore pitch", expected, gaps, f" along {axis.upper()}")


def _group(line):
    # Stock and tool diameters can occur in the same sentence.
    head, tail = re.split(rf"(?={_HOLE})", line, maxsplit=1)
    if re.search(r"\b(?:plate|blank|block|box)\b", head):
        line = re.split(r"\b(?:with|drill)\b", head)[-1] + tail
    if re.search(r"\b(?:stock|washer|shaft|round|section|circle|cylinder|flange|disk)\b", line) or re.search(
        _RECESS, line
    ):
        return None
    diameter = re.compile(
        rf"(?:[ø⌀] *|\bdia(?:meter)? *(?:of |[=:] *)?){_LENGTH}\b"
        rf"|\b{_LENGTH}[ -]+(?:in )?(?:diameter|dia|across)\b"
        rf"|\b({_NUMBER}) *mm +(?=(?:through )?{_HOLE})"
    )
    values = [float(next(filter(None, match))) for match in diameter.findall(line)]
    line = " ".join(diameter.sub(" diameter ", line).split()).replace("through-hole", "through hole")
    if re.search(rf"\b{_COUNT} *(?:to |[-–x×] *){_COUNT}\b", line):
        return None
    axes = set(re.findall(r"\b([xyz])[- ](?:axis (?=holes?|bores?|drill)|through\b|thru\b)", line))
    axes.update(
        re.findall(
            r"\b(?:(?:through|thru) (?:holes? |bores? )?(?:in |along )?|parallel to |bore along |drilled (?:in|along) )[+-]?([xyz])\b",
            line,
        )
    )
    counts = re.findall(
        rf"(?<![.\w=+-])({_COUNT})\b *(?:[x×] *)?(?:of )?"
        rf"(?:[xyz][- ]|through |thru |blind |axis |diameter |mounting |vertical ){{0,5}}{_HOLE}",
        line,
    )
    counts.extend(re.findall(rf"{_HOLE} *: *({_COUNT}) *[x×] *diameter\b", line))
    if len(values) > 1 or len(axes) > 1 or len(counts) > 1:
        return None
    count = None
    if counts:
        word = counts[0]
        count = int(word) if word.isdigit() else 2 if word == "pair" else _COUNT_WORDS.index(word) + 1
    elif re.search(r"\bpair\b", line):
        count = 2
    elif re.search(r"\b(?:hole|bore)\b", line):
        count = 1
    return next(iter(axes), "").upper(), count, values[0] if values else None


def _check_group(line, group, bores):
    axis, count, diameter = group
    rows = []
    if count:
        rows.append(_compare("Bore count", count, len(bores), len(bores) == count))
    if not bores or (count and count != len(bores)):
        return rows
    measured = {bore["axis"] for bore in bores}
    if axis:
        rows.append(_compare("Bore axis", axis, ", ".join(sorted(measured)), measured == {axis}))
    if diameter:
        rows.append(_length("Bore diameter", diameter, [bore["diameter"] for bore in bores]))
    if re.search(r"\b(?:through|thru)\b", line):
        ends = [bore["through"] for bore in bores]
        if None in ends:
            rows.append(_unknown("Through bores", "Some bore ends could not be classified."))
        else:
            rows.append(_compare("Through bores", f"{count or 'all'} through", sum(ends), all(ends)))
    if len(measured) == 1 and (not axis or axis in measured) and (pitch := _pitch(line, bores)):
        rows.append(pitch)
    return rows


def _bores(text, lines, bores):
    if bores is None or not re.search(_HOLE, text):
        return []
    if re.search(
        r"counter[ -]?(?:b|s)|spotface|\b(?:each|per|rows?|grid|half|partial|angled|degrees?|tapped|threaded|"
        r"stepped|bolt circle|pitch circle|pcd|recess|either|both|every|at least|at most|up to|more|pairs|sets|additional)\b|°",
        text,
    ):
        return [_unknown("Bores", "Compound features or ambiguous hole groups.")]
    requests = [line for line in lines if re.search(_HOLE, line)]
    if any(re.search(r"\b(?:drill\w*|[ø⌀])", line) and not re.search(_HOLE, line) for line in lines):
        return [_unknown("Bores", "Separate drilling instructions.")]
    groups = [_group(line) for line in requests if len(re.findall(_HOLE, line)) == 1]
    if len(groups) != len(requests) or None in groups:
        return [_unknown("Bores", "Ambiguous hole dimensions.")]
    if len(groups) == 1:
        return _check_group(requests[0], groups[0], bores)
    axes = {group[0] for group in groups}
    if "" in axes or len(axes) != len(groups) or any(bore["axis"] not in axes for bore in bores):
        return [_unknown("Bores", "Cannot assign bores to distinct axes.")]
    rows = []
    for line, group in zip(requests, groups, strict=True):
        axis = group[0]
        for row in _check_group(line, group, [b for b in bores if b["axis"] == axis]):
            if row["feature"] != "Bore axis":
                row["feature"] = axis + " " + row["feature"].lower()
                rows.append(row)
    return rows


def _offsets(text, lines, recesses):
    if not recesses or len(recesses) != 1 or len(re.findall(_RECESS, text)) != 1:
        return []
    line = next(line for line in lines if re.search(_RECESS, line))
    if not re.search(r"\b(?:relative to|from) (?:the )?(?:block|plate|part|box|blank) cent(?:re|er)\b", line):
        return []
    center = re.search(r"\bcent(?:re|er)(?:d|ed)? at\b", line)
    if not center or not re.search(r"\b(?:rectangular|square)\b", line):
        return []
    values = re.findall(rf"\b([xyz]) *= *([+-]?{_NUMBER})(?: *mm)?\b", line[center.end() :])
    if len(dict(values)) != len(values):
        return []
    cut = recesses[0]
    return [
        _length(f"Recess {axis.upper()} offset", float(value), [cut["center"][_AXIS.index(axis)]])
        for axis, value in values
        if axis.upper() != cut["axis"]
    ]


def inspect_spec(spec: str, metrics: dict) -> list[dict]:
    """Check explicit mm constraints independently. Unrecognized geometry remains unchecked."""
    unknown = [_unknown("Specification", "No unambiguous supported measurements.")]
    if len(spec) > 4096:
        return unknown
    text = " ".join(spec.lower().split())
    if re.search(
        r'["″′±]|\d *[/,]\d|\b(?:or|no|not|instead|approx\w*|about \d+|between \d+ and|inch\w*|feet|centimet\w*|met(?:er|re)s?)\b'
        r"|(?<![a-z])(?:cm|m|ft|inch\w*|µm|μm|um|mil[s]?)\b|\d *in\b(?! (?:[xyz]\b|from|diameter))",
        text,
    ):
        return unknown
    lines = re.split(r"\.(?!\d)|;", text)
    rows = _envelope(text, lines, metrics.get("bbox"))
    rows.extend(_bores(text, lines, metrics.get("bores")))
    rows.extend(_offsets(text, lines, metrics.get("recesses")))
    return rows or unknown
