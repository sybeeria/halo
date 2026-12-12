"""Discover and change named numeric literals without running generated CAD code."""

import ast
import re
from collections import Counter

MAX_SOURCE_BYTES = 16_384
_MAX_LENGTH = 10_000
_MAX_COUNT = 128
_COUNT_ARGUMENTS = {"GridLocations": (2, 3), "PolarLocations": (1,), "RegularPolygon": (1,)}


def numeric_bindings(target, value):
    """Yield matching names and literal nodes, including nested unpacking."""
    if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)):
        if len(target.elts) == len(value.elts):
            for name, item in zip(target.elts, value.elts, strict=True):
                yield from numeric_bindings(name, item)
    elif isinstance(target, ast.Name):
        literal = (
            value.operand if isinstance(value, ast.UnaryOp) and isinstance(value.op, (ast.UAdd, ast.USub)) else value
        )
        if isinstance(literal, ast.Constant) and type(literal.value) in (int, float):
            yield target, value


def _count_names(call):
    function = call.func
    name = function.id if isinstance(function, ast.Name) else getattr(function, "attr", "")
    if name == "range":
        for arg in call.args:
            yield from (node.id for node in ast.walk(arg) if isinstance(node, ast.Name))
    for i in _COUNT_ARGUMENTS.get(name, ()):
        if i < len(call.args) and isinstance(call.args[i], ast.Name):
            yield call.args[i].id
    for keyword in call.keywords:
        if keyword.arg in ("count", "x_count", "y_count", "side_count") and isinstance(keyword.value, ast.Name):
            yield keyword.value.id


def _control(name, node, counts):
    if isinstance(node, ast.UnaryOp):
        value = node.operand.value
        if isinstance(node.op, ast.USub):
            value = -value
    else:
        value = node.value
    if not -_MAX_LENGTH <= value <= _MAX_LENGTH or 0 < abs(value) < 0.001:
        return None

    key = name.lower()
    if (
        name in counts
        or key in ("n", "nx", "ny", "nz", "count", "rows", "cols", "columns", "sides")
        or key.endswith("_count")
        or key.startswith(("n_", "num_"))
    ):
        if not 1 <= value <= _MAX_COUNT or int(value) != value:
            return None
        low, high, step, unit = max(1, int(value) // 2), min(_MAX_COUNT, 2 * int(value)), 1, "count"
    elif key == "angle" or key.endswith("_angle") or key in ("rotation", "tilt"):
        if abs(value) > 360:
            return None
        low, high, step, unit = max(-360, value - 90), min(360, value + 90), 1, "°"
    else:
        # Keep the starting value on the slider grid even for a fractional half-size.
        places = max(2 if 0 < abs(value) < 1 else 1, len(str(value).partition(".")[2]))
        step, unit = 10**-places, "mm"
        signed = value <= 0 or "offset" in key or key in ("dx", "dy", "dz", "x", "y", "z")
        if key.endswith(("_x", "_y", "_z")) and not key.startswith(("pitch_", "length_", "width_", "spacing_")):
            signed = True
        if signed:
            high = min(_MAX_LENGTH, max(5, 2 * abs(value)))
            low = -high
        else:
            low, high = max(step, round(value / 2, places)), min(_MAX_LENGTH, 2 * value)
    return {"name": name, "value": value, "min": low, "max": high, "step": step, "unit": unit}


def _editable(code):
    if not isinstance(code, str) or len(code) > MAX_SOURCE_BYTES:
        return {}
    try:
        if len(code.encode()) > MAX_SOURCE_BYTES:
            return {}
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return {}

    reads, writes, counts = set(), Counter(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                reads.add(node.id)
            else:
                writes[node.id] += 1
        elif isinstance(node, ast.Call):
            counts.update(_count_names(node))
        elif isinstance(node, ast.alias):
            writes[node.asname or node.name.split(".")[0]] += 1
        elif isinstance(node, ast.arg):
            writes[node.arg] += 1
        elif isinstance(node, ast.MatchMapping):
            writes[node.rest] += 1
        elif isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler, ast.MatchAs, ast.MatchStar)
        ):
            writes[node.name] += 1

    controls = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
        elif isinstance(statement, ast.AnnAssign):
            target = statement.target
        else:
            continue
        for name, node in numeric_bindings(target, statement.value):
            if name.id in reads and writes[name.id] == 1:
                control = _control(name.id, node, counts)
                if control is not None:
                    controls[name.id] = control, node
    return controls


def parameters(code: str) -> list[dict]:
    """Return controls for unambiguous, used top-level literals in source order."""
    return [control for control, _ in _editable(code).values()]


def revise(code: str, values: dict[str, int | float]) -> str:
    """Apply a partial edit, raising ValueError for unknown names or invalid numbers."""
    controls = _editable(code)
    if not isinstance(values, dict) or values.keys() - controls.keys():
        raise ValueError("Send values for editable parameters only.")
    if not values:
        return code

    # AST columns index UTF-8 bytes, and Python accepts all three line endings.
    source = bytearray(code.encode())
    lines = [0, *(m.end() for m in re.finditer(rb"\r\n?|\n", source))]
    for name, (control, node) in reversed(controls.items()):
        if name not in values:
            continue
        value = values[name]
        if type(value) not in (int, float) or not control["min"] <= value <= control["max"]:
            raise ValueError(f"Enter {name} between {control['min']} and {control['max']}.")
        if control["unit"] == "count":
            if value != int(value):
                raise ValueError(f"Enter a whole number for {name}.")
            value = int(value)
        if value == control["value"]:
            continue

        # Keep parentheses, comments and whitespace between a sign and its operand.
        literal = node.operand if isinstance(node, ast.UnaryOp) else node
        start = lines[literal.lineno - 1] + literal.col_offset
        end = lines[literal.end_lineno - 1] + literal.end_col_offset
        if literal is not node:
            sign = lines[node.lineno - 1] + node.col_offset
            source[start:end] = repr(abs(value)).encode()
            source[sign : sign + 1] = b"-" if value < 0 else b"+" if isinstance(node.op, ast.UAdd) else b""
        else:
            source[start:end] = repr(value).encode()
    return source.decode()
