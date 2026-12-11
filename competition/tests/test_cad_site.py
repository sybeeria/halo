import csv
import json
from html import unescape

import pytest

pytest.importorskip("markdown_it")
from competition.demo.build_site import RESULTS, article, benchmark, bracket, edit_marks  # noqa: E402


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
    marks = edit_marks()
    assert tuple(marks.count(f'class="{state}"') for state in ("passed", "ambiguous", "failed")) == (20, 1, 30)


def test_notes_keep_tables_inside_their_section():
    notes = article("# CAD\nTeam lead: @sybeeria\n\n## Results\n\n|Model|\n|---|\n|B1|\n## Platforms used\nModal")
    assert notes.count("<details>") == 2
    assert "<td>B1</td>" in notes.partition("</details>")[0]
    assert "<summary>Platforms used</summary>" in notes.partition("</details>")[2]
    with pytest.raises(ValueError, match="unresolved"):
        article("# Draft\nTODO")


def test_bracket_embeds_both_programs_and_rejects_mismatched_edits(tmp_path):
    evaluation = json.loads((RESULTS / "shipped/b1-eval_final_600-seed1.json").read_text())["evaluation"]
    original = next(
        json.loads(line)["reply"].split("```python\n")[1].split("```")[0]
        for line in evaluation["completions"].splitlines()
        if "l_bracket-ffe57362807b321b061d" in line
    )
    proof = {
        "spec": "X < Y",
        "original": {"passed": True},
        "edited": {"passed": True},
        "negative_control": {"passed": False},
    }
    (tmp_path / "bracket-proof.json").write_text(json.dumps(proof))
    for height in (48, 62):
        (tmp_path / f"bracket-{height}.py").write_text(original.replace("99, 44, 48, 6", f"99, 44, {height}, 6"))
        (tmp_path / f"bracket-{height}.json").write_text(json.dumps({"vertices": [[0, 0, height]], "faces": []}))
    payload = bracket(tmp_path)
    assert unescape(payload["PROGRAM"]) == original
    assert payload["SPEC"] == "X &lt; Y"
    assert "99, 44, 62, 6" in json.loads(payload["MESH"])["programs"]["62"]
    (tmp_path / "bracket-62.json").write_text(json.dumps({"vertices": [[0, 1, 62]], "faces": []}))
    with pytest.raises(ValueError, match="topology"):
        bracket(tmp_path)
