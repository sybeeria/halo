"""Check the frozen CAD assessment against independent solid constructions."""

import hashlib
import subprocess
import sys
from collections import Counter

import build123d as cad
import pytest

from competition.cad.families import VARIANTS
from competition.cad.geometry import build_reference
from competition.cad.prompt import build_messages
from competition.eval.cad_eval import read_items

DIGEST = "159173facc76c19e9cb26cc1b6cd4b5af3375db0b05ad78832e9edd0ec3a8b20"


@pytest.fixture(scope="module")
def assessment(tmp_path_factory):
    path = tmp_path_factory.mktemp("assessment") / "independent.jsonl"
    subprocess.run([sys.executable, "-m", "competition.cad.holdout", str(path)], check=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DIGEST
    return read_items(str(path))


def test_independent_assessment(assessment):
    counts = Counter(item["family"] for item in assessment)
    assert len(counts) == 6 and set(counts.values()) == {6}
    assert counts.keys().isdisjoint(VARIANTS)
    assert {item["split"] for item in assessment} == {"independent"}
    assert len({item["spec"] for item in assessment}) == 36
    for item in assessment:
        assert build_messages(item)[-1] == {"role": "user", "content": item["spec"]}


def _expected(variant, **p):
    if variant == "v_support":
        x, y, z, half = p["x"], p["y"], p["z"], p["mouth"] / 2
        wedge = cad.Plane.XZ * cad.Polygon((-half, z), (half, z), (0, z - p["depth"]), align=None)
        return cad.Pos(Z=z / 2) * cad.Box(x, y, z) - cad.extrude(wedge, amount=y, both=True)
    if variant == "tee_rail":
        x, y, z = p["length"], p["width"], p["height"]
        side = (y - p["web"]) / 2
        slot = cad.Box(x + 2, side, z - p["cap"])
        block = cad.Box(x, y, z)
        for sign in (-1, 1):
            block -= cad.Pos(0, sign * (y - side) / 2, -p["cap"] / 2) * slot
        return block
    if variant == "eye_link":
        x, y, z = p["pitch"], p["width"], p["z"]
        link = cad.Box(x, y, z)
        for offset, bore in ((-x / 2, p["left"]), (x / 2, p["right"])):
            link += cad.Pos(X=offset) * cad.Cylinder(y / 2, z)
            link -= cad.Pos(X=offset) * cad.Cylinder(bore / 2, z + 2)
        return link
    if variant == "arched_lug":
        width, rise = p["width"], p["rise"]
        outline = cad.Pos(Y=-rise / 2) * cad.Rectangle(width, rise) + cad.Circle(width / 2)
        return cad.extrude(cad.Plane.XZ * (outline - cad.Circle(p["bore"] / 2)), amount=p["thickness"])
    if variant == "toroidal_seal":
        profile = cad.Pos(X=(p["outer"] - p["cord"]) / 2) * cad.Circle(p["cord"] / 2)
    elif variant == "conical_shell":
        a, b, h, t = p["bottom"] / 2, p["top"] / 2, p["height"], p["wall"]
        profile = cad.Polygon((a, 0), (b, h), (b - t, h), (a - t, 0), align=None)
    else:
        raise ValueError(variant)
    return cad.revolve(cad.Plane.XZ * profile, axis=cad.Axis.Z)


def test_reference_geometry(assessment):
    for item in assessment:
        actual = build_reference(item["reference_code"])
        expected = _expected(**item["params"])
        offset = expected.bounding_box().center() - actual.bounding_box().center()
        overlap = expected & (cad.Pos(offset) * actual)
        assert overlap.volume == pytest.approx(expected.volume, rel=1e-9), item["id"]
        assert overlap.volume == pytest.approx(actual.volume, rel=1e-9), item["id"]
