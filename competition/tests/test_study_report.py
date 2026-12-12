"""Exercise seed pairing, immutable receipts and the scored public evidence."""

import csv
import json
from collections import Counter
from itertools import product
from math import ceil

import pytest

from competition.eval.cad_eval import DECODING
from competition.eval.study import ADAPTER, BASE, RESULTS, SEEDS, canonical, digest, write_once
from competition.eval.study_report import _checked, endpoint, paired_interval


def test_paired_interval_matches_exhaustive_prompt_resampling():
    # All repeats of a given design travel together, including mixed outcomes.
    before = {"x": (0, 0, 1), "y": (1, 1, 1), "z": (0, 0, 0), "w": (1, 0, 0)}
    after = {"x": (0, 1, 1), "y": (1, 0, 0), "z": (1, 1, 1), "w": (0, 0, 0)}

    def rows(table):
        return {(key, i): bool(record[i - 1]) for key, record in table.items() for i in SEEDS}

    values = sorted(
        round(100 * sum(sum(after[k]) - sum(before[k]) for k in draw) / 12, 2) for draw in product(before, repeat=4)
    )
    assert len(values) == 256
    expected = [values[ceil(q * 256) - 1] for q in (0.025, 0.975)]
    assert paired_interval(rows(before), rows(after)) == {
        "prompts": 4,
        "trials": 12,
        "gain_pp": 8.33,
        "paired_prompt_95_pp": expected,
        "wins": 4,
        "losses": 3,
    }
    same = rows(after)
    assert paired_interval(same, same)["paired_prompt_95_pp"] == [0.0, 0.0]
    same.pop(("x", 1))
    with pytest.raises(ValueError, match="Incomplete"):
        paired_interval(same, same)
    with pytest.raises(ValueError, match="Different"):
        paired_interval(rows(before), same)
    with pytest.raises(ValueError, match="pass/fail"):
        paired_interval(rows(before), dict.fromkeys(rows(before), "false"))


def test_verified_receipt_rejects_changed_order_identity_and_response(tmp_path):
    tasks = [{"id": key, "n": 1, "messages": []} for key in "ab"]
    replies = [{"id": key, "reply": f"No code {key}"} for key in "ab"]
    records = {r["id"]: [{"reply": r["reply"], "code": None}] for r in replies}

    def snapshot(source):
        name, sha = source.split("@")
        return {"source": name, "revision_sha": sha}

    chunk = {
        "model": snapshot(ADAPTER),
        "base": snapshot(BASE),
        "gpu": "NVIDIA H200",
        "seed": 1,
        "decoding": DECODING,
        "finish": {"stop": 2},
        "replies": replies,
        "decode_s": 1.5,
        "template_sha256": "t",
    }
    root = tmp_path / "first"
    write_once(root / "1-input.json", {"model": ADAPTER, "requests_sha256": digest(canonical(tasks))})

    def check(**changes):
        (root / "1.json").write_bytes(canonical([{**chunk, **changes}]))
        (tmp_path / "original-1.json").write_bytes(
            canonical({"records": records, "input": digest(canonical([tasks, replies]))})
        )
        return _checked("b1", tmp_path, 1, tasks, repaired=False)

    result, receipt = check()
    assert result == records
    assert (receipt["model"], receipt["base"], receipt["decoding"]) == (ADAPTER, BASE, DECODING)
    assert receipt["requests_sha256"] == digest(canonical(tasks))
    assert receipt["count"] == 2 and receipt["finish"] == {"stop": 2}
    for change in ({"model": snapshot(BASE)}, {"gpu": "L4"}, {"seed": 2}, {"finish": {"error": 2}}):
        with pytest.raises(ValueError, match="Unexpected inference"):
            check(**change)
    with pytest.raises(ValueError, match="Changed inference"):
        check(replies=replies[::-1])
    replies.reverse()
    with pytest.raises(ValueError, match="Completion order"):
        check()


def test_archived_trials_reconcile_without_inference():
    with (RESULTS / "trials.csv").open(newline="") as stream:
        rows = [{**row, "seed": int(row["seed"])} for row in csv.DictReader(stream)]
    assert len({(r["model"], r["policy"], r["id"], r["seed"]) for r in rows}) == len(rows) == 4350
    candidates = [json.loads(line) for line in (RESULTS / "candidates.jsonl").read_text().splitlines()]
    index = {(r["model"], r["seed"], r["id"], r["candidate"]): r for r in candidates}
    assert len(index) == len(candidates) == 2 * 1815 + 178 + 333
    for row in rows:
        c = index[row["model"], row["seed"], row["id"], row["selected"]]
        assert row["build"] == c["build"]
        assert row["strict"] == (c["grade"] or {}).get("error_class", "")
    table = json.loads((RESULTS / "summary.json").read_text())
    for model in ("base", "b1"):
        for policy in ("first", "rank2", "rank4", "rank5", "repair1", "repair4"):
            selected = [r for r in rows if r["model"] == model and r["policy"] == policy]
            for split, total in {
                "shop": 120,
                "shop_change": 30,
                "cadbench": 105,
                "text2cad_bench": 105,
                "audit": 33,
                "paired_change": 30,
            }.items():
                values = endpoint(selected, split)
                assert len(values) == total
                assert sum(values.values()) == table[model][policy][split]["passed"]
                assert Counter(k for _, k in values) == dict.fromkeys(SEEDS, total // 3)
    assert table["b1"]["repair1"]["usage"]["shop"] == {"programs": 176, "attempted": 56, "accepted": 18}
    assert table["comparison"]["repair1_vs_first"]["shop"]["wins"] == 3


def test_all_editor_requests_keep_their_original_denominator():
    study = json.loads((RESULTS / "editor.json").read_bytes())
    assert len({c["id"] for c in study["cases"]}) == len(study["cases"]) == 600
    assert all(c["after"] - c["before"] == 2 for c in study["cases"])
    for model, (originals, by_seed) in {
        "base/base": (1, [0, 0, 0]),
        "shipped/b1": (655, [211, 207, 206]),
        "retrain/rerun": (551, [176, 168, 178]),
    }.items():
        rows = [r for case in study["cases"] for r in case["models"][model]]
        assert len(rows) == study["summary"][model]["sampled"] == 1800
        assert sum(r["original"] == "ok" for r in rows) == originals
        assert Counter(r["outcome"] for r in rows) == study["summary"][model]["outcomes"]
        passed = [r for r in rows if r["outcome"] == "ok"]
        assert [sum(r["seed"] == s for r in passed) for s in SEEDS] == by_seed
        for row in passed:
            assert row["original"] == "ok" and row["edited"]["passed"] is True and row["name"]
            before, after = row["before_export"], row["after_export"]
            assert before["step_sha256"] != after["step_sha256"]
            assert all("error" not in step and step["iou"] >= 0.9999 for step in (before, after))
    successes = Counter(sum(row["outcome"] == "ok" for row in case["models"]["shipped/b1"]) for case in study["cases"])
    assert successes[3] == 181 and 600 - successes[0] == 238
