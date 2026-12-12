import hashlib
import io
import json
import sys
import urllib.request

import pytest

from competition.eval.external import SOURCES, load_source, main, select_prompts


def test_cli_writes_verbatim_prompts_and_fixed_strata(tmp_path, monkeypatch):
    cad = [
        {"id": f"{prefix}{index}", "type": kind, "instruction": f"{kind} {index}", "criteria": "hidden"}
        for prefix, kind, count in (("s", "Simulative", 28), ("w", "Wild", 10))
        for index in range(count)
    ]
    cad.append({"id": "02713087-ccce-483c-b995-f8a69c2df4b8", "type": "Simulative", "instruction": "scene"})
    geo = ["id,geo_prompt_en,pro_prompt_en"]
    for level, indices in [(1, range(1, 15)), (2, range(30, 51)), (3, range(2, 9))]:
        geo.extend(f'L{level}_{i},"Part {i}, bevel 45° × 2mm",hidden' for i in indices)
    geo.append('L2_40,"A second wording, 10°",hidden')
    payloads = {
        "cadbench": "\n".join(map(json.dumps, cad)).encode(),
        "text2cad_bench": "\r\n".join(geo).encode("gbk"),
    }
    urls = {}
    for family, data in payloads.items():
        repo, revision, name, _ = SOURCES[family]
        urls[f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}"] = data
        monkeypatch.setitem(SOURCES, family, (repo, revision, name, hashlib.sha256(data).hexdigest()))
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: io.BytesIO(urls[url]))
    monkeypatch.setattr(sys, "argv", ["external.py", "--out", str(tmp_path)])
    main()

    def output(family):
        rows = [json.loads(line) for line in (tmp_path / f"{family}.jsonl").read_bytes().splitlines()]
        assert len(rows) == 35
        assert rows == select_prompts(family, reversed(load_source(family)))
        assert "hidden" not in str(rows)
        return rows

    sim = output("cadbench")
    assert [r["source_id"] for r in sim[:25]] == [
        f"s{i}" for i in (18, 10, 21, 3, 8, 11, 14, 12, 2, 19, 0, 26, 24, 20, 4, 7, 17, 15, 1, 27, 23, 9, 13, 22, 25)
    ]
    assert {r["spec"] for r in sim[25:]} == {f"Wild {i}" for i in range(10)}
    text = output("text2cad_bench")
    assert [r["stratum"] for r in text] == ["L1"] * 14 + ["L2"] * 14 + ["L3"] * 7
    assert [r["source_id"] for r in text[14:28]] == [
        f"L2_{i}" for i in (37, 33, 48, 42, 41, 47, 45, 40, 35, 39, 38, 32, 50, 30)
    ]
    assert text[21] == {
        "id": "text2cad_bench-L2_40",
        "family": "text2cad_bench",
        "split": "text2cad_bench",
        "source_id": "L2_40",
        "stratum": "L2",
        "spec": "A second wording, 10°",
    }
    assert text[14]["spec"] == "Part 37, bevel 45° × 2mm"


def test_modified_download_fails_before_sampling(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"changed"))
    with pytest.raises(ValueError, match="SHA-256 mismatch for FreedomIntelligence/CADBench"):
        load_source("cadbench")


def test_repeated_ids_do_not_fill_a_stratum():
    with pytest.raises(ValueError, match="Need 14 text2cad_bench L1 prompts, found 1"):
        select_prompts("text2cad_bench", [{"id": "L1_1", "geo_prompt_en": "a part"}] * 14)
