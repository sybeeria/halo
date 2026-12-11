"""Validation, admission and code diagnostics for the demo's shared CPU worker."""

import ast

MAX_SPEC_CHARS = 2_000
MAX_BODY_BYTES = 32_768
DAILY_LIMIT = 40


def validate_request(payload):
    if not isinstance(payload, dict) or payload.keys() - {"spec", "seed"}:
        raise ValueError("Send a JSON object with a spec and an optional seed.")
    spec = payload.get("spec")
    if not isinstance(spec, str) or not spec.strip() or len(spec) > MAX_SPEC_CHARS:
        raise ValueError(f"Enter a part spec of 1–{MAX_SPEC_CHARS:,} characters.")
    try:
        spec.encode("utf-8")
    except UnicodeError as error:
        raise ValueError("The spec must be valid Unicode.") from error
    seed = payload.get("seed")
    if seed is not None and (type(seed) is not int or not 0 <= seed <= 2**32 - 1):
        raise ValueError("The seed must be an integer from 0 through 4294967295.")
    return spec.strip(), seed


def reserve_request(counter, day, limit=DAILY_LIMIT):
    # The worker has one container with one input at a time. Only it writes this Dict.
    state = counter.get("usage")
    used = state["used"] if state and state["day"] == day else 0
    if used >= limit:
        return False
    counter["usage"] = {"day": day, "used": used + 1}
    return True


def _numeric_names(target, value):
    if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)):
        if len(target.elts) == len(value.elts):
            for name, item in zip(target.elts, value.elts, strict=True):
                yield from _numeric_names(name, item)
    elif isinstance(target, ast.Name):
        if isinstance(value, ast.UnaryOp) and isinstance(value.op, (ast.UAdd, ast.USub)):
            value = value.operand
        if isinstance(value, ast.Constant) and type(value.value) in (int, float):
            yield target.id


def unused_dimensions(code: str) -> list[str]:
    """List top-level numeric bindings without a name read anywhere in the generated program."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return []
    reads = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    assigned = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                assigned.update(_numeric_names(target, node.value))
        elif isinstance(node, ast.AnnAssign):
            assigned.update(_numeric_names(node.target, node.value))
    return sorted(assigned - reads)
