import json
import math
import random
import subprocess
import sys

from competition.cad.generate import (
    FROZEN_EVAL,
    SPLITS,
    TRAIN_ADDITIONS,
    base_signature,
    dedupe_report,
    generate,
    make_item,
    read_jsonl,
    variants_for,
)
from competition.cad.prompt import SYSTEM, build_messages, extract_code, fenced, sft_messages


def test_structural_splits_and_fresh(tmp_path):
    items = {}
    for split in SPLITS:
        additions = TRAIN_ADDITIONS if split == "train" else set()
        n = len(variants_for(split))
        rows = items[split] = list(generate(8830, split, n - len(additions)))
        rows.extend(
            make_item(family, variant, split, random.Random(8830), partition_fresh=True)
            for family, variant in sorted(additions)
        )
        assert len({row["id"] for row in rows}) == n
        assert {(row["family"], row["params"]["variant"]) for row in rows} == set(variants_for(split))
        assert all(row["split"] == split for row in rows)
        for row in rows:
            assert set(row) == {"id", "family", "split", "spec", "reference_code", "params", "ref_stats"}
            assert math.isfinite(row["ref_stats"]["volume"]) and row["ref_stats"]["volume"] > 0
            assert len(row["ref_stats"]["bbox"]) == 3
            assert all(math.isfinite(d) and d > 0 for d in row["ref_stats"]["bbox"])
            assert row["ref_stats"]["face_types"]

    assert {row["family"] for row in items["final_unseen"]} == {"channel", "gusset", "heat_sink"}
    blind_families = {row["family"] for row in items["final_blind"]}
    assert blind_families == {"bearing_housing"}
    assert blind_families.isdisjoint(
        row["family"] for split in SPLITS if split != "final_blind" for row in items[split]
    )
    assert not {row["family"] for row in items["train"]} & {row["family"] for row in items["final_unseen"]}
    for split in SPLITS[1:]:
        audit = dedupe_report(items["train"], items[split])
        assert not any(value for key, value in audit.items() if key.endswith("_overlap"))
        assert [row["eval_id"] for row in audit["nearest"]] == [row["id"] for row in items[split]]
        if split == "final_unseen":
            assert all(
                row["signature"]["distance"] == 1 and not row["signature"]["same_family"] for row in audit["nearest"]
            )
        for row in items[split]:
            for old in items["train"]:
                if row["family"] == old["family"]:
                    assert (
                        max(
                            abs(a - b) for a, b in zip(row["ref_stats"]["bbox"], old["ref_stats"]["bbox"], strict=True)
                        )
                        > 1
                    )
    assert set(variants_for("fresh")) == set().union(*(variants_for(s) for s in FROZEN_EVAL))
    frozen_ids = {row["id"] for split in ("dev", "final", "final_unseen") for row in items[split]}
    assert {row["id"] for row in items["fresh"]}.isdisjoint(frozen_ids)
    assert list(generate(8830, "fresh", 3)) == items["fresh"][:3]
    assert {row["id"] for row in generate(8831, "fresh", 5)}.isdisjoint(row["id"] for row in items["fresh"])

    train, fresh = tmp_path / "train.jsonl", tmp_path / "fresh.jsonl"
    train.write_text("".join(json.dumps(row) + "\n" for row in items["train"]), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "competition.cad.generate",
            "--seed",
            "8830",
            "--split",
            "fresh",
            "--n",
            "3",
            "--out",
            str(fresh),
            "--dedupe-against",
            str(train),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert list(read_jsonl(fresh)) == items["fresh"][:3]
    assert json.loads(proc.stdout) == dedupe_report(items["train"], items["fresh"][:3])


def test_dedupe_finds_numeric_rephrasings():
    a = {
        "id": "a",
        "family": "shaft",
        "params": {"variant": "two_steps", "d1": 30, "h1": 12},
        "spec": "Height 8 mm. X=-2.0 mm.",
    }
    b = {
        **a,
        "id": "b",
        "spec": "height 12 mm. x=+0.5 mm.",
        "params": {**a["params"], "variant": "two_beveled", "bevel": 2},
    }
    audit = dedupe_report([a], [b])
    assert audit["masked_spec_overlap"] == 1
    assert audit["geometry_id_overlap"] == audit["feature_variant_overlap"] == 0
    assert audit["base_signature_overlap"] == 1
    assert base_signature(a) == base_signature(b)
    match = audit["nearest"][0]
    grams = [{spec[i : i + 5] for i in range(len(spec) - 4)} for spec in (a["spec"].lower(), b["spec"].lower())]
    assert match == {
        "eval_id": "b",
        "spec_5gram": {"train_id": "a", "jaccard": len(grams[0] & grams[1]) / len(grams[0] | grams[1])},
        "signature": {"train_id": "a", "distance": 0, "same_family": True},
    }


def test_prompt_uses_public_fields_and_exact_python_fence():
    item = {"spec": "Make a small solid.", "reference_code": "result = Box(1, 2, 3)\n", "params": {"private": 187}}
    assert len(SYSTEM.splitlines()) < 60
    assert build_messages(item) == [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Make a small solid."},
    ]
    assert sft_messages(item) == [
        *build_messages(item),
        {"role": "assistant", "content": fenced(item["reference_code"])},
    ]
    assert extract_code("Reasoning complete.\n" + fenced(item["reference_code"])) == "result = Box(1, 2, 3)"
    assert extract_code(fenced("a = 1") + "\n" + fenced("b = 2")) == "b = 2"
    assert extract_code(fenced("a = 1") + "\n```\nb = 2\n```\n```text\nignore\n```") == "b = 2"
    assert extract_code("```javascript\nresult = 4\n```") is None
    assert extract_code("result = 4") is None
