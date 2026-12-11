import json

import pytest

from competition.eval.paired import RESULTS, compare, dev, general


def test_sign_test_and_ties():
    paired = dev(RESULTS / "checkpoint-choice/cad-b2-dev.json")
    assert (paired["base"], paired["candidate"], paired["wins"], paired["losses"]) == (227, 232, 7, 2)
    assert paired["sign_p"] == 0.1796875
    assert paired["requires_general_screen"] is False
    assert compare([False, True], [False, True])["sign_p"] == 1
    assert compare([False] * 6, [True] * 6)["sign_p"] == 0.03125


def test_pairing_fails_closed(tmp_path):
    other = json.loads((RESULTS / "checkpoint-choice/cad-b2-dev.json").read_text())
    other["evaluation"]["grades"]["results"].reverse()
    entry = tmp_path / "dev.json"
    entry.write_text(json.dumps(other))
    with pytest.raises(ValueError, match="disagree"):
        dev(entry)


@pytest.mark.parametrize(
    ("name", "math", "instruction"),
    [
        ("mix-base-correctness.tsv", (91, 96, 6, 1), (23, 25, 5, 3)),
        ("general-base-seed1.json", (89, 96, 8, 1), (23, 25, 6, 4)),
    ],
)
def test_screen_references(name, math, instruction):
    result = general(RESULTS / "base" / name, RESULTS / "shipped/general-b1-seed1.json")
    assert {k for k, v in result.items() if v["passed"]} == {"ifeval", "gsm8k", "arc_challenge", "tool_calling"}
    for key, expected in (("gsm8k", math), ("ifeval", instruction)):
        assert tuple(result[key][k] for k in ("base", "candidate", "wins", "losses")) == expected
