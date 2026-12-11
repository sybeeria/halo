# /// script
# requires-python = ">=3.12"
# dependencies = ["markdown-it-py==4.0.0"]
# ///
"""Build the static Space from the writeup, checked bracket exports and archived measurements."""

import argparse
import csv
import json
import re
from html import escape
from io import StringIO
from pathlib import Path
from shutil import copyfile
from urllib.parse import urlsplit

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
SPACE = HERE / "space"
RESULTS = HERE.parent / "results"
MEDIA = ("pocket-block.png", "edit-height.png", "live.jpg", "halo-cad-demo.mp4", "bracket-proof.json")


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
    cases = read_json(RESULTS / "editability.json")["cases"]
    states = []
    for case in cases:
        result = case["models"]["shipped/b1"]
        if result["original"] != "ok":
            states.append("failed")
        elif result["outcome"] == "ambiguous_spec":
            states.append("ambiguous")
        elif result["outcome"] == "ok" and result["step"]["passed"]:
            states.append("passed")
        else:
            raise ValueError(f"Check edit result for {case['id']}")
    if (len(states), states.count("passed"), states.count("ambiguous")) != (51, 20, 1):
        raise ValueError("Update the edit totals in the writeup and gallery")
    return "".join(f'<i class="{state}"></i>' for state in sorted(states, key=("passed", "ambiguous", "failed").index))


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
    if not proof["original"]["passed"] or not proof["edited"]["passed"] or proof["negative_control"]["passed"]:
        raise ValueError("STEP verification failed")
    mesh, edited = (read_json(gallery / f"bracket-{h}.json") for h in (48, 62))
    lifted = [[x, y, 62 if z == 48 else z] for x, y, z in mesh["vertices"]]
    if edited["vertices"] != lifted or mesh["faces"] != edited["faces"]:
        raise ValueError("Viewer requires matching topology and an isolated top-edge edit")
    programs = {h: (gallery / f"bracket-{h}.py").read_text() for h in (48, 62)}
    if programs[48].replace("99, 44, 48, 6", "99, 44, 62, 6") != programs[62] or programs[48] == programs[62]:
        raise ValueError("Expected one editable program")
    payload = json.dumps({**mesh, "programs": programs}, separators=(",", ":"), allow_nan=False)
    return {"SPEC": escape(proof["spec"]), "PROGRAM": escape(programs[48]), "MESH": payload.replace("<", r"\u003c")}


def build_site(writeup, gallery, output, ui_url, embed=False):
    url = urlsplit(ui_url)
    if url.scheme != "https" or not url.hostname or url.username or url.password:
        raise ValueError("Use an HTTPS demo URL without credentials")
    source = writeup.read_text(encoding="utf-8")
    bars, scores = benchmark()
    params = {
        **bracket(gallery),
        "BARS": bars,
        "MARKS": edit_marks(),
        "ARTICLE": article(source),
        "URL": escape(ui_url, quote=True),
        "EMBED": '<button type="button" id="load" class="plain">Load here ↓</button>' if embed else "",
    }
    page = re.sub(r"@@(\w+)@@", lambda hit: params[hit[1]], (SPACE / "index.html").read_text())
    media = [*MEDIA, *(f"bracket-{h}.{ext}" for h in (48, 62) for ext in ("step", "py"))]
    images = re.findall(r"!\[.*?\]\(gallery/([\w.-]+\.png)\)", source)
    (output / "gallery").mkdir(parents=True, exist_ok=True)
    for name in set(media + images):
        copyfile(gallery / name, output / "gallery" / name)
    copyfile(RESULTS / "editability.json", output / "gallery/editability.json")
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
    parser.add_argument("--ui-url", required=True)
    parser.add_argument("--embed", action="store_true", help="Offer a click-to-load Modal frame.")
    args = parser.parse_args()
    build_site(args.writeup, args.gallery, args.out, args.ui_url, args.embed)


if __name__ == "__main__":
    main()
