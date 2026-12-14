import csv
import json
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from html import unescape
from xml.etree import ElementTree

import pytest

pytest.importorskip("markdown_it")
from competition.demo import build_site  # noqa: E402
from competition.demo.build_site import (  # noqa: E402
    RESULTS,
    article,
    benchmark,
    bracket,
    edit_marks,
    study_table,
    workbench_url,
)


def test_site_counts_archived_designs():
    chart, export = benchmark()
    rows = list(csv.DictReader(export.splitlines()))
    assert len(rows) == 9000
    assert len({(r["run"], r["model"], r["seed"], r["id"]) for r in rows}) == 9000
    assert sum(r["passed"] == "True" for r in rows if r["model"] == "B1" and r["run"] == "public") == 655
    assert [label.split("</b>")[0] for label in chart.split("<b>")[1:]] == [
        "1 / 1,800 &nbsp; 0.06%",
        "655 / 1,800 &nbsp; 36.39%",
        "551 / 1,800 &nbsp; 30.61%",
    ]
    marks = ElementTree.fromstring(edit_marks())
    pixels = {}
    for block in marks.findall("./g/rect"):
        start = int(block.get("x"))
        for x in range(start, start + int(block.get("width")), 5):
            key = (x // 5, int(block.get("y")) // 5)
            assert key not in pixels
            pixels[key] = block.get("class")
    assert set(pixels) == {(x, y) for x in range(60) for y in range(30)}
    assert Counter(pixels.values()) == {"passed": 624, "ambiguous": 31, "failed": 1145}
    pilot = json.loads((RESULTS / "editability.json").read_text())["cases"]
    assert len(pilot) == 51 and sum(r["models"]["shipped/b1"]["outcome"] == "ok" for r in pilot) == 20


def test_edit_chart_rejects_reused_or_failed_exports(monkeypatch):
    read = build_site.read_json
    trial = read(RESULTS / "study/editor.json")
    rows = trial["cases"][0]["models"]["shipped/b1"]
    monkeypatch.setattr(build_site, "read_json", lambda path: trial if path.name == "editor.json" else read(path))
    before, after = rows[0]["before_export"], rows[0]["after_export"]
    rows[0]["after_export"] = before
    with pytest.raises(ValueError, match="re-imported"):
        edit_marks()
    rows[0]["after_export"] = {**after, "error": "step_wrong_shape"}
    with pytest.raises(ValueError, match="re-imported"):
        edit_marks()
    rows.append(rows[0])
    with pytest.raises(ValueError, match="one B1 reply"):
        edit_marks()


def test_sampling_modes_render_separate_denominators_and_counts():
    study = study_table()
    assert study["PLANS"].count("<option") == study["STUDY"].count("<table") == 6
    assert study["STUDY"].count(" hidden>") == 5
    assert "Base 360 · B1 360" in study["STUDY"]
    assert "Base 692 · B1 528" in study["STUDY"]
    first, repair, *_ = study["STUDY"].split("</table>")
    assert "<td><b>82</b> / 120</td>" in first
    assert "<td><b>15</b> / 120</td>" in first and "<td><b>18</b> / 120</td>" in repair
    assert "<td><b>58</b> / 105</td>" in first and "<td><b>10</b> / 33</td>" in first


def test_approved_workbench_link_shapes():
    assert workbench_url("/editor/") == "/editor/"
    assert workbench_url("https://sample.example/") == "https://sample.example/editor/"
    assert workbench_url("https://sample.example/editor/") == "https://sample.example/editor/"
    for url in ("//example.org", "/other", "http://x.test", "https://u:p@x.test", "https://x.test/?token=x"):
        with pytest.raises(ValueError, match="HTTPS"):
            workbench_url(url)


def test_notes_keep_tables_inside_their_section():
    notes = article("# CAD\nTeam lead: @sybeeria\n\n## Results\n\n|Model|\n|---|\n|B1|\n## Platforms used\nModal")
    assert notes.count("<details>") == 2
    assert "<td>B1</td>" in notes.partition("</details>")[0]
    assert "<summary>Platforms used</summary>" in notes.partition("</details>")[2]
    with pytest.raises(ValueError, match="unresolved"):
        article("# Draft\nTODO")


@pytest.fixture
def bracket_program(tmp_path):
    evaluation = json.loads((RESULTS / "shipped/b1-eval_final_600-seed1.json").read_text())["evaluation"]
    original = next(
        json.loads(line)["reply"].split("```python\n")[1].split("```")[0]
        for line in evaluation["completions"].splitlines()
        if "l_bracket-ffe57362807b321b061d" in line
    )
    checks = {}
    for height in range(40, 81):
        stem = tmp_path / f"bracket-{height}"
        stem.with_suffix(".py").write_text(original.replace("99, 44, 48, 6", f"99, 44, {height}, 6"))
        stem.with_suffix(".json").write_text(json.dumps({"vertices": [[0, 0, height]], "faces": []}))
        step = f"STEP {height}".encode()
        stem.with_suffix(".step").write_bytes(step)
        checks[height] = {"height_mm": height, "passed": True, "step_sha256": sha256(step).hexdigest()}
    proof = {
        "spec": "X < Y",
        "original": checks.pop(48),
        "edited": checks.pop(62),
        "other_heights": list(checks.values()),
        "negative_control": {"passed": False},
    }
    (tmp_path / "bracket-proof.json").write_text(json.dumps(proof))
    return original


def test_bracket_embeds_every_height_and_rejects_mismatched_edits(tmp_path, bracket_program):
    payload = bracket(tmp_path)
    assert unescape(payload["PROGRAM"]) == bracket_program
    assert payload["SPEC"] == "X &lt; Y"
    assert json.loads(payload["MESH"])["programs"] == {
        str(h): bracket_program.replace("99, 44, 48, 6", f"99, 44, {h}, 6") for h in range(40, 81)
    }
    (tmp_path / "bracket-62.json").write_text(json.dumps({"vertices": [[0, 1, 62]], "faces": []}))
    with pytest.raises(ValueError, match="topology"):
        bracket(tmp_path)


def test_bracket_rejects_wrong_step_or_edited_program(tmp_path, bracket_program):
    step = tmp_path / "bracket-55.step"
    correct = step.read_bytes()
    step.write_bytes((tmp_path / "bracket-56.step").read_bytes())
    with pytest.raises(ValueError, match="Unverified STEP at 55 mm"):
        bracket(tmp_path)
    step.write_bytes(correct)
    (tmp_path / "bracket-55.py").write_text(bracket_program)
    with pytest.raises(ValueError, match="Unexpected program edit at 55 mm"):
        bracket(tmp_path)


def test_bracket_rejects_incomplete_proof(tmp_path, bracket_program):
    file = tmp_path / "bracket-proof.json"
    proof = json.loads(file.read_text())
    proof["other_heights"].pop()
    file.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="STEP verification"):
        bracket(tmp_path)


def site_command(tmp_path):
    return [
        sys.executable,
        build_site.__file__,
        "--writeup",
        tmp_path / "report.md",
        "--gallery",
        tmp_path,
        "--out",
        tmp_path / "site",
    ]


@pytest.mark.parametrize("flags", [[], ["--ui-url", "/editor/", "--recording-only"], ["--recording-only", "--embed"]])
def test_site_cli_requires_one_mode(tmp_path, flags):
    result = subprocess.run([*site_command(tmp_path), *flags], capture_output=True, text=True)
    assert result.returncode == 2
    assert "--recording-only" in result.stderr.split("error: ")[-1]
    assert not (tmp_path / "site").exists()


@pytest.mark.parametrize(
    ("flags", "url"),
    [
        (["--recording-only"], None),
        (["--ui-url", "/editor/", "--embed"], "/editor/"),
        (["--ui-url", "https://sample.example"], "https://sample.example/editor/"),
    ],
)
def test_site_cli_builds_gallery(tmp_path, bracket_program, flags, url):
    (tmp_path / "report.md").write_text("# CAD\nTeam lead: @sybeeria\n\n## Platforms used\nModal")
    for name in build_site.MEDIA:
        if name != "bracket-proof.json":
            (tmp_path / name).write_text(name)
    subprocess.run([*site_command(tmp_path), *flags], check=True)
    site = tmp_path / "site"
    page = (site / "index.html").read_text()
    assert "@@" not in page
    assert "<summary>Platforms used</summary>" in page
    assert 'src="gallery/halo-cad-demo.mp4"' in page
    assert (site / "gallery/halo-cad-demo.mp4").read_text() == "halo-cad-demo.mp4"
    assert (site / "gallery/bracket-48.py").read_text() == bracket_program
    assert '<label for="height">Upright height</label>' in page
    assert 'name="height" type="range" min="40" max="80" step="1" value="48"' in page
    assert 'type="radio"' not in page
    fallback = page.split("<noscript>")[1].split("</noscript>")[0]
    for height in (48, 62):
        assert f'href="gallery/bracket-{height}.step" download' in fallback
    for height in range(40, 81):
        for ext in ("step", "py"):
            name = f"bracket-{height}.{ext}"
            assert (site / "gallery" / name).read_bytes() == (tmp_path / name).read_bytes()
    if url:
        assert page.count(f'href="{url}" target="_blank"') == 2
        assert ('id="load"' in page) == ("--embed" in flags)
        assert "Open workbench" in page
    else:
        assert 'href="#live">Recording' in page.partition("</header>")[0]
        assert '<section id="live"' in page
        assert 'href="gallery/halo-cad-demo.mp4?download=true" download' in page
        for text in ("/editor/", "<iframe", 'id="load"', "Open workbench", "Try your own part", "requests per UTC"):
            assert text not in page
