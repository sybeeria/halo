"""Reference-free decisions shared by the editor and the supplementary study."""

from competition.cad.inspection import inspect_spec
from competition.cad.prompt import build_messages, fenced
from competition.demo.protocol import unused_dimensions

EXPLANATIONS = {
    "no_code": "The reply did not contain a Python program.",
    "import_error": "The program tried to use an unavailable import.",
    "exception": "The Python program could not finish building the part.",
    "no_result": "The program did not assign the finished part to result.",
    "invalid_solid": "The result was not one valid, closed, positive-volume solid.",
    "timeout": "The build exceeded the time limit.",
    "inspection_failed": "The geometry could not be safely inspected.",
    "mesh_limit": "The preview mesh was empty or too large.",
    "step_failed": "STEP export or the re-import check failed.",
}


def review(spec, code, build):
    """Only a description, the candidate's source, and its own measurements enter selection."""
    if build.get("error"):
        return {"error": build["error"], "checks": [], "unused_dimensions": []}
    metrics = build["metrics"]
    if not metrics["closed"] or metrics["solid_count"] != 1:
        raise ValueError("Expected one closed solid")
    return {"checks": inspect_spec(spec, metrics), "unused_dimensions": unused_dimensions(code)}


def rank(report):
    if report.get("error"):
        return (0, 0, 0, 0)
    states = [c["status"] for c in report["checks"]]
    return (1, -states.count("mismatch"), -len(report["unused_dimensions"]), states.count("match"))


def needs_repair(report):
    valid, minus_missed, minus_unused, _ = rank(report)
    return bool(not valid or minus_missed or minus_unused)


def feedback(report):
    if report.get("error"):
        return EXPLANATIONS[report["error"]]
    issues = [f"{c['feature']}. {c['detail']}" for c in report["checks"] if c["status"] == "mismatch"]
    if report["unused_dimensions"]:
        issues.append("Assigned but never read: " + ", ".join(report["unused_dimensions"]) + ".")
    return "\n".join(issues)[:550]


def repair_messages(spec, code, report):
    if not needs_repair(report):
        raise ValueError("No correction requested")
    request = (
        "Rebuild the requested part. An independent check of your last program found:\n"
        + feedback(report)
        + "\nRecheck all axes, sizes, offsets and operations against the original request. "
        "Return the complete corrected program as a single Python fenced block. Assign one solid to result."
    )
    messages = build_messages({"spec": spec})
    # Preserve the original specification. Skip very long previous programs instead of truncating code.
    if code and len(code.encode()) <= 2200 and len((spec + code + request).encode()) <= 3300:
        return [*messages, {"role": "assistant", "content": fenced(code)}, {"role": "user", "content": request}]
    messages[-1]["content"] += "\n\n" + request
    return messages
