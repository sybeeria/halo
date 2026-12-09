import os
from decimal import Decimal

import pytest

from competition.eval.cad_eval import read_items
from competition.eval.general_screen import arc_result, final_number, instruction_passes, messages_for, tool_result


@pytest.mark.parametrize(
    ("reply", "parsed", "format_ok"),
    [
        ("Reason.\nAnswer: A", "A", True),
        ("**Answer: A**", "A", False),
        ("Answer: (A)", "A", False),
        ("Answer: A — explanation", "A", False),
        ("Answer: water", "A", False),
        ("Answer: B", "B", True),
        ("Answer: A or B", None, False),
    ],
)
def test_arc_scores_content_and_format(reply, parsed, format_ok):
    row = {"answerKey": "A", "choices": {"label": ["A", "B"], "text": ["water", "salt"]}}
    assert arc_result(row, reply) == {
        "expected": "A",
        "parsed": parsed,
        "format_ok": format_ok,
        "correct": parsed == "A",
    }


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("There were 2 before.\n**Answer: −1,250.50**", Decimal("-1250.50")),
        ("Answer: 1.25e3", Decimal(1250)),
        ("Answer: 3/2", Decimal("1.5")),
        ("Answer: unknown", None),
    ],
)
def test_final_number(reply, expected):
    assert final_number(reply) == expected


def test_single_tool_requires_the_expected_function_and_typed_arguments():
    row = {
        "expected": {"name": "lookup", "arguments": {"count": [1], "limit": ["", 2]}},
        "tool": {
            "parameters": {
                "required": ["count"],
                "properties": {
                    "count": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
            }
        },
    }

    def call(arguments, name="lookup"):
        return {"type": "function", "function": {"name": name, "arguments": arguments}}

    assert tool_result(row, {"tool_calls": [call('{"count":1}')]})["correct"]
    assert tool_result(row, {"tool_calls": [call('{"count":1,"limit":2}')]})["correct"]
    for arguments in ('{"count":true}', '{"count":"1"}', '{"count":1,"limit":""}', '{"count":2,"count":1}'):
        assert not tool_result(row, {"tool_calls": [call(arguments)]})["correct"]
    assert not tool_result(row, {"tool_calls": [call('{"count":1}', name="wrong")]})["correct"]
    assert not tool_result(row, {"tool_calls": [call('{"count":1}')] * 2})["correct"]


@pytest.mark.parametrize(
    ("kind", "options", "good", "bad"),
    [
        ("length_constraints:number_words", {"relation": "at least", "num_words": 2}, "one two", "one"),
        ("detectable_format:json_format", {}, '{"x": 1}', '{"x": NaN}'),
        ("change_case:english_lowercase", {}, "some text", "Some text"),
        ("punctuation:no_comma", {}, "one two", "one, two"),
        ("keywords:existence", {"keywords": ["water"]}, "Water.", "rainwater"),
        ("keywords:forbidden_words", {"forbidden_words": ["water"]}, "rainwater", "Water."),
        ("keywords:frequency", {"relation": "at least", "keyword": "water", "frequency": 2}, "water water", "water"),
    ],
)
def test_exact_instruction_checks(kind, options, good, bad):
    assert instruction_passes(kind, options, good)
    assert not instruction_passes(kind, options, bad)
    assert not instruction_passes(kind, options, "")


@pytest.mark.parametrize(
    "source",
    ["hf://datasets/org/repo/final.jsonl", "hf://datasets/org/repo@main/final.jsonl", "org/repo@test"],
)
def test_cad_eval_refuses_unpinned_hub_sources(source):
    with pytest.raises(ValueError, match="commit"):
        read_items(source)


def test_pinned_cad_eval_file_preserves_both_splits(tmp_path, monkeypatch):
    hf = pytest.importorskip("huggingface_hub")
    revision = "a" * 40
    file = tmp_path / "fixture.jsonl"
    file.write_text(
        '{"id":"seen","family":"box","split":"final","spec":"","reference_code":"","params":{},"ref_stats":{}}\n'
        '{"id":"unseen","family":"box","split":"final_unseen","spec":"","reference_code":"","params":{},"ref_stats":{}}\n'
    )

    def download(repo, filename, *, repo_type, revision, token):
        assert (repo, filename, repo_type, revision, token) == (
            "org/repo",
            "v2/final.jsonl",
            "dataset",
            "a" * 40,
            os.getenv("HF_TOKEN") or False,
        )
        return file

    monkeypatch.setattr(hf, "hf_hub_download", download)
    rows = read_items(f"hf://datasets/org/repo@{revision}/v2/final.jsonl")
    assert [(row["id"], row["split"]) for row in rows] == [("seen", "final"), ("unseen", "final_unseen")]


def test_general_screen_omits_only_the_system_message():
    row = {"question": "What is 2 + 2?"}
    user = {"role": "user", "content": row["question"]}
    assert messages_for("gsm8k", row) == [
        {"role": "system", "content": "Solve the math problem and end your response with 'Answer: ' followed by a number."},
        user,
    ]
    assert messages_for("gsm8k", row, no_system_prompt=True) == [user]
