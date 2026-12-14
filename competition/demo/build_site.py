# /// script
# requires-python = ">=3.12"
# dependencies = ["markdown-it-py==4.0.0"]
# ///
"""Build the static Space from the writeup, checked bracket exports and archived measurements."""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from hashlib import sha256
from html import escape
from io import StringIO
from pathlib import Path
from shutil import copyfile
from urllib.parse import urlsplit

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[1]))
from competition.cad.prompt import build_messages  # noqa: E402
from competition.demo.bracket import HEIGHTS, SOURCE_SHA256, at_height  # noqa: E402

SPACE = HERE / "space"
RESULTS = HERE.parent / "results"
MEDIA = (
    "pocket-block.png",
    "live.jpg",
    "halo-cad-demo.mp4",
    "bracket-proof.json",
    "repair-proof.json",
)
PLANS = {
    "first": "One program",
    "repair1": "One + optional repair",
    "rank2": "Best of two",
    "rank4": "Best of four",
    "repair4": "Four + optional repair",
    "rank5": "Best of five",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def benchmark():
    csv_file = StringIO()
    export = csv.writer(csv_file)
    fields = ("id", "family", "passed", "score", "iou", "error_class", "boundary_max_mm")
    export.writerow(("run", "model", "seed", *fields))
    bars = []
    expected = None
    for run, model, prefix, label in (
        ("public", "base", "release/base-", "Base model"),
        ("public", "B1", "release/adapter-", "B1 adapter"),
        ("original", "retrain", "retrain/rerun-eval_final_600-seed", "Same recipe, retrained"),
        ("original", "base", "base/base-eval_final_600-seed", None),
        ("original", "B1", "shipped/b1-eval_final_600-seed", None),
    ):
        count = 0
        for seed in (1, 2, 3):
            bundle = read_json(RESULTS / f"{prefix}{seed}.json")
            evidence = bundle["evaluation"]
            rows = evidence["grades"]["results"]
            ids = [row["id"] for row in rows]
            if expected is None:
                expected = ids
            if len(set(ids)) != 600 or ids != expected or evidence["report"]["seed"] != seed:
                raise ValueError("Mismatched CAD cohort or seed")
            if run == "public" and (bundle["provenance"]["hf_token"] or not bundle["provenance"]["empty_hf_home"]):
                raise ValueError("Expected anonymous evaluation with an empty cache")
            for row in rows:
                export.writerow((run, model, seed, *(row[key] for key in fields)))
            count += sum(row["passed"] for row in rows)
        if label:
            rate = 100 * count / (3 * len(expected))
            bars.append(
                f"<p><span>{label}</span><b>{count:,} / 1,800 &nbsp; {rate:.2f}%</b></p>"
                f'<div class="bar"><span style="width:{rate:.5f}%"></span></div>'
            )
    return "\n".join(bars), csv_file.getvalue()


def edit_marks():
    trial = read_json(RESULTS / "study/editor.json")
    pilot = read_json(RESULTS / "editability.json")["cases"]
    rows = {(case["id"], row["seed"]): row for case in trial["cases"] for row in case["models"]["shipped/b1"]}
    if (
        len(trial["cases"]) != 600
        or len(rows) != 1800
        or any([row["seed"] for row in case["models"]["shipped/b1"]] != [1, 2, 3] for case in trial["cases"])
    ):
        raise ValueError("Expected one B1 reply per design and seed")
    for case in pilot:
        result = case["models"]["shipped/b1"]
        if result["outcome"] != rows[case["id"], 1]["outcome"] or (
            result["outcome"] == "ok" and not result["step"]["passed"]
        ):
            raise ValueError("The editor replay differs from the original pilot")
    totals = Counter()
    pilot_counts = Counter(case["models"]["shipped/b1"]["outcome"] for case in pilot)
    for row in rows.values():
        if row["original"] != "ok":
            totals["failed"] += 1
        elif row["outcome"] == "ambiguous_spec":
            totals["ambiguous"] += 1
        elif row["outcome"] == "ok" and row["edited"]["passed"]:
            exports = (row["before_export"], row["after_export"])
            if (
                any(
                    "error" in res or res["iou"] < 0.9999 or not re.fullmatch("[a-f0-9]{64}", res["step_sha256"])
                    for res in exports
                )
                or exports[0]["step_sha256"] == exports[1]["step_sha256"]
            ):
                raise ValueError("Check both re-imported STEP files")
            totals["passed"] += 1
        else:
            raise ValueError(f"Check edit result {row['outcome']}")
    if (len(pilot), pilot_counts["ok"], pilot_counts["ambiguous_spec"]) != (51, 20, 1):
        raise ValueError("Update the edit pilot figures")
    if totals != {"passed": 624, "ambiguous": 31, "failed": 1145}:
        raise ValueError("Update the editor totals in the writeup and gallery")
    # Paint one square per trial without adding 1,800 DOM nodes.
    spans = []
    start = 0
    for state in ("passed", "ambiguous", "failed"):
        stop = start + totals[state]
        while start < stop:
            row, col = divmod(start, 60)
            n = min(60 - col, stop - start)
            spans.append(f'<rect class="{state}" x="{5 * col}" y="{5 * row}" width="{5 * n}" height="5"/>')
            start += n
    return (
        '<svg viewBox="0 0 300 150" width="100%" aria-hidden="true">'
        '<defs><pattern id="dot" width="5" height="5" patternUnits="userSpaceOnUse">'
        '<rect width="4" height="4" fill="white"/></pattern>'
        '<mask id="grid"><rect width="300" height="150" fill="url(#dot)"/></mask></defs>'
        + '<g mask="url(#grid)">'
        + "".join(spans)
        + "</g></svg>"
    )


def study_table():
    results = read_json(RESULTS / "study/summary.json")
    endpoints = [
        ("Workshop · closed solid", "shop_closed", 120),
        ("Workshop · correct shape", "shop", 120),
        ("Revised · correct shape", "shop_change", 30),
        ("CADBench · closed solid", "cadbench", 105),
        ("Text2CAD · closed solid", "text2cad_bench", 105),
        ("L1 subset · correct shape", "audit", 33),
    ]
    plans = []
    for key, name in PLANS.items():
        arms = [results[model][key] for model in ("base", "b1")]
        rows = []
        for label, metric, total in endpoints:
            cells = []
            for arm in arms:
                if metric == "shop_closed":
                    count = arm[metric]
                else:
                    count = arm[metric]["passed"]
                    if arm[metric]["n"] != total or sum(arm[metric]["per_seed"]) != count:
                        raise ValueError(f"Mismatched study result for {key} {metric}")
                if not 0 <= count <= total:
                    raise ValueError(f"Invalid study count for {key} {metric}")
                cells.append(f"<td><b>{count}</b> / {total}</td>")
            rows.append(f'<tr><th scope="row">{label}</th>{"".join(cells)}</tr>')
        totals = [sum(group["programs"] for group in arm["usage"].values()) for arm in arms]
        caption = f"Programs sampled across 360 trials · Base {totals[0]:,} · B1 {totals[1]:,}"
        hidden = "" if key == "first" else " hidden"
        plans.append(
            f'<table data-plan="{key}" aria-label="{name}"{hidden}>'
            f"<caption>{caption}</caption><thead><tr><th>Test</th><th>Base</th><th>B1</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )
    return {
        "PLANS": "".join(f'<option value="{key}">{label}</option>' for key, label in PLANS.items()),
        "STUDY": "\n".join(plans),
    }


def workbench_url(value):
    if value == "/editor/":
        return value
    url = urlsplit(value)
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or url.path not in ("", "/", "/editor", "/editor/")
        or url.query
        or url.fragment
    ):
        raise ValueError("Use an HTTPS demo origin without credentials, or /editor/ for local previews")
    return f"https://{url.netloc}/editor/"


def article(source):
    if re.search(r"\b(?:TODO|TBD|FIXME)\b", source):
        raise ValueError("Writeup contains unresolved placeholders")
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    md.renderer.rules["table_open"] = lambda *_: (
        '<div class="table-scroll" role="region" aria-label="Scrollable table" tabindex="0"><table>\n'
    )
    md.renderer.rules["table_close"] = lambda *_: "</table></div>\n"
    sections = re.split(r"^## (.+)$", source, flags=re.M)
    if "Platforms used" not in sections[1::2] or "Team lead: @sybeeria" not in sections[0]:
        raise ValueError("Missing project attribution or Platforms used")
    return "\n".join(
        f"<details><summary>{escape(title)}</summary>"
        + '<div class="notes">'
        + md.render(content)
        + "</div></details>"
        for title, content in zip(sections[1::2], sections[2::2], strict=True)
    )


def bracket(gallery):
    proof = read_json(gallery / "bracket-proof.json")
    checks = [proof["original"], proof["edited"], *proof["other_heights"]]
    if proof["negative_control"]["passed"] or sorted(row["height_mm"] for row in checks) != list(HEIGHTS):
        raise ValueError("STEP verification failed")
    mesh = read_json(gallery / "bracket-48.json")
    original = (gallery / "bracket-48.py").read_text()
    if sha256(original.encode()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected original bracket program")
    programs = {}
    for check in checks:
        h = check["height_mm"]
        step = gallery / f"bracket-{h}.step"
        if not check["passed"] or sha256(step.read_bytes()).hexdigest() != check["step_sha256"]:
            raise ValueError(f"Unverified STEP at {h} mm")
        edited = read_json(gallery / f"bracket-{h}.json")
        lifted = [[x, y, h if z == 48 else z] for x, y, z in mesh["vertices"]]
        if edited["vertices"] != lifted or mesh["faces"] != edited["faces"]:
            raise ValueError("Viewer requires matching topology and an isolated top-edge edit")
        programs[h] = (gallery / f"bracket-{h}.py").read_text()
        if programs[h] != at_height(original, h):
            raise ValueError(f"Unexpected program edit at {h} mm")
    payload = json.dumps({**mesh, "programs": programs}, separators=(",", ":"), allow_nan=False)
    return {
        "SPEC": escape(proof["spec"]),
        "PROGRAM": escape(original),
        "MESH": payload.replace("<", r"\u003c"),
        "MIN": str(min(HEIGHTS)),
        "MAX": str(max(HEIGHTS)),
    }


def build_site(writeup, gallery, output, ui_url, embed=False):
    if ui_url is not None:
        ui_url = workbench_url(ui_url)
    source = writeup.read_text(encoding="utf-8")
    bars, scores = benchmark()
    params = {
        **bracket(gallery),
        **study_table(),
        "BARS": bars,
        "MARKS": edit_marks(),
        "ARTICLE": article(source),
        "URL": escape(ui_url, quote=True) if ui_url is not None else "",
        "EMBED": '<button type="button" id="load" class="plain">Open below ↓</button>' if embed else "",
    }
    template = re.sub(
        r"@@RECORDING@@(.*?)@@WORKBENCH@@(.*?)@@END@@",
        r"\1" if ui_url is None else r"\2",
        (SPACE / "index.html").read_text(),
        flags=re.S,
    )
    page = re.sub(r"@@(\w+)@@", lambda hit: params[hit[1]], template)
    media = [*MEDIA, *(f"bracket-{h}.{ext}" for h in HEIGHTS for ext in ("step", "py"))]
    images = re.findall(r"!\[.*?\]\(gallery/([\w.-]+\.png)\)", source)
    (output / "gallery").mkdir(parents=True, exist_ok=True)
    for name in set(media + images):
        copyfile(gallery / name, output / "gallery" / name)
    copyfile(RESULTS / "editability.json", output / "gallery/editability.json")
    messages = build_messages(read_json(gallery / "bracket-proof.json"))
    (output / "gallery/b1-messages.json").write_text(json.dumps(messages, ensure_ascii=False, indent=2) + "\n")
    for name in ("trials.csv", "summary.json", "editor.json", "controls.json"):
        copyfile(RESULTS / "study" / name, output / "gallery" / name)
    for name in ("README.md", "style.css", "viewer.js"):
        copyfile(SPACE / name, output / name)
    copyfile(writeup, output / "writeup.md")
    (output / "scores.csv").write_text(scores, encoding="utf-8")
    (output / "index.html").write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writeup", type=Path, required=True)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ui-url", help="Workbench HTTPS origin or /editor/ for local previews.")
    mode.add_argument("--recording-only", action="store_true", help="Show the saved demo without a workbench.")
    parser.add_argument("--embed", action="store_true", help="Offer a click-to-load Modal frame.")
    args = parser.parse_args()
    if args.recording_only and args.embed:
        parser.error("--embed requires --ui-url and cannot be used with --recording-only")
    build_site(args.writeup, args.gallery, args.out, args.ui_url, args.embed)


if __name__ == "__main__":
    main()
