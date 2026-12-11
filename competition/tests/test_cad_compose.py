"""Exercise composition through the SFT prompt and resulting solid."""

import random

import pytest

from competition.cad.compose import compose
from competition.cad.generate import make_item
from competition.cad.geometry import build_reference
from competition.cad.prompt import extract_code, sft_messages


def test_composed_bracket_matches_feature_positions():
    rng = random.Random(12)
    source = [make_item("l_bracket", "two_upright", "train", rng) for _ in range(5)]
    rows = compose(source, seed=3, validate=True)
    assert rows == compose(source, seed=3)
    assert [i for i, row in enumerate(rows) if row["id"] != source[i]["id"]] == [1]
    assert [r["family"] for r in rows] == ["l_bracket"] * 5
    _, question, answer = sft_messages(rows[1])
    assert question["content"] == (
        source[1]["spec"]
        + "\nOn the upright +Y face, 1 × 4 mm square pad projecting 2 mm, sides parallel to X and Z. "
        "Group centre 10 mm in from the -X edge, Z shift -2 mm from midway between foot top and upright top."
        "\nOn the foot +Z face, 3 × through obround slot 8 mm overall along X, 4 mm wide, pitch 10 mm along Y. "
        "Group centre 9 mm in from the +X edge, Y shift +2 mm from midway between upright and toe."
    )
    solid = build_reference(extract_code(answer["content"]))
    p = source[1]["params"]
    x, t = p["x"] / 2, p["t"]
    z = (p["height"] + t) / 2 - 2
    assert solid.is_inside((10 - x, t + 1, z))
    assert not solid.is_inside((10 - x, t + 1, z + 3))
    for shift in (-10, 0, 10):
        y = (p["y"] + t) / 2 + 2 + shift
        assert not solid.is_inside((x - 9 + 3, y, t / 2))
        assert solid.is_inside((x - 9, y + 3, t / 2))


def test_compose_rejects_wrong_split_or_variant():
    row = {"id": "example", "family": "l_bracket", "split": "train", "params": {"variant": "one_each"}}
    for invalid in ({"split": "other"}, {"params": {"variant": "unknown"}}):
        with pytest.raises(ValueError, match="Only original training variants"):
            compose([row | invalid])
    with pytest.raises(ValueError, match="distinct"):
        compose([row, row])
