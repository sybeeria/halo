"""Check the frozen shop requests against independent stock and cut dimensions."""

import json
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from math import pi, sqrt

import pytest

from competition.cad.geometry import build_reference

FAMILIES = (
    "electronics_enclosures",
    "motor_mounting_plates",
    "sensor_brackets",
    "cable_management",
    "parametric_spacers",
)


@pytest.fixture(scope="module")
def batches(tmp_path_factory):
    root = tmp_path_factory.mktemp("shop")
    paths = [root / f"{name}.jsonl" for name in ("primary", "change", "ask")]
    subprocess.run(
        [
            sys.executable,
            "-m",
            "competition.cad.shop",
            str(paths[0]),
            "--changes",
            str(paths[1]),
            "--underspecified",
            str(paths[2]),
        ],
        check=True,
    )
    return [[json.loads(line) for line in path.read_text().splitlines()] for path in paths]


def test_frozen_requests(batches):
    # Hash source and requests before model evaluation. OCC measurements vary slightly by platform.
    fingerprints = (
        "e0196694d1b15f92bc802c18ebd93a632670e16dbe1f775ef95de9dadf0c5178",
        "059eee711321ee0067006ca6097b644fa4c1676d001bd8b4a48ce63997727845",
        "20ea229b26b116fdd35579169f1e6d030eba19f786d7e0e11859f22473bba210",
    )
    for rows, count, split, digest in zip(
        batches, (8, 2, 1), ("shop", "shop_change", "shop_underspecified"), fingerprints, strict=True
    ):
        assert Counter(row["family"] for row in rows) == dict.fromkeys(FAMILIES, count)
        assert {row["split"] for row in rows} == {split}
        frozen = [{k: v for k, v in row.items() if k != "ref_stats"} for row in rows]
        assert sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest() == digest
    for field in ("id", "spec"):
        assert len({row[field] for batch in batches for row in batch}) == 55
    for row in batches[2]:
        assert row["reference_code"] is row["ref_stats"] is None
        assert len(row["missing"]) >= 2


def _area(diameter):
    return pi * diameter**2 / 4


def _slot(length, width):
    return width * (length - width) + _area(width)


def _frustum(d1, d2, height):
    return pi * height * (d1**2 + d1 * d2 + d2**2) / 12


def test_dimensions_and_stock_balance(batches):
    a = _area
    expected = {
        "potting_tray": ((70, 44, 21), 70 * 44 * 21 - 66 * 40 * 18),
        "beacon_cup": ((56, 56, 26), a(56) * 3 + (a(48) - a(42)) * 23),
        "meter_lid": ((90, 50, 3), 3 * (90 * 50 - 4 * 25 + a(10) - 42 * 18 - 4 * a(3.2))),
        "logger_jacks": ((80, 54, 32), 80 * 54 * 32 - 75 * 49 * 29 - 2.5 * (14 * 7 + a(8))),
        "vent_hood": ((72, 46, 22), 72 * 46 * 22 - 68 * 42 * 20 - 5 * _slot(26, 4) * 2),
        "relay_divider": ((105, 60, 20), 105 * 60 * 20 - (101 - 3) * 56 * 18),
        "board_posts": ((100, 70, 24), 100 * 70 * 24 - 94 * 64 * 20 + 4 * (a(8) * 6 - a(3) * 10)),
        "card_sleeve": ((84, 40, 26), 84 * (40 * 26 - 36 * 22) - 9 * 12 * 2),
        "two_lug_disc": ((60, 60, 4), 4 * (a(60) - a(18) - 2 * a(4.5))),
        "stepper_square": ((52, 52, 5), 5 * (52**2 - a(22.5) - 4 * a(3.5))),
        "twin_drive": ((90, 44, 4), 4 * (_slot(90, 44) - 2 * a(22) - 4 * a(3.4))),
        "pilot_seat": ((52, 52, 7), 7 * (a(52) - 3 * a(4.2)) - 2 * a(24) - 5 * a(12)),
        "belt_tensioner": ((88, 58, 6), 6 * (88 * 58 - a(18) - 2 * a(4) - 2 * _slot(26, 6))),
        "tapered_arm": ((80, 44, 4), 4 * (38 * 44 + 42 * (44 + 20) / 2 - a(16) - 2 * a(3.2) - a(6))),
        "register_boss": ((64, 40, 9), 6 * (64 * 40 - 2 * a(5.5)) + 3 * a(28) - 9 * a(20)),
        "recessed_fasteners": ((82, 62, 10), 10 * (82 * 62 - a(30)) - 4 * (4 * a(10) + 6 * a(5.5))),
        "probe_tab": ((50, 24, 3), 3 * (50 * 24 - a(12.5) - a(5))),
        "photoeye_angle": ((42, 32, 38), 4 * (42 * (32 + 34) - a(18.5) - 2 * a(5))),
        "pivot_fork": ((36, 24, 30), 36 * 24 * 5 + 2 * 5 * (24 * 25 - a(6))),
        "reflector_flag": ((50, 24, 2), 2 * (38 * 24 + a(24) / 2 - a(9) - 2 * a(3.5))),
        "hall_riser": ((48, 20, 14), 5 * (48 * 20 - a(6)) + 16 * 20 * 9 - 2 * 6 * a(2.5)),
        "range_slide": ((38, 5, 64), 5 * (38 * 64 - 2 * _slot(36, 5))),
        "beam_bridge": ((58, 20, 33), 2 * 6 * 28 * 20 + 5 * (58 * 20 - a(12))),
        "thermistor_cradle": ((46, 32, 14), 46 * (32 * 14 - a(10) / 2) - 2 * 14 * a(4.5)),
        "wire_comb": ((72, 6, 20), 6 * (72 * 20 - 6 * 6 * 13)),
        "cable_saddle": ((44, 16, 12), 16 * (44 * 12 - a(16) / 2) - 2 * 12 * a(4.5)),
        "return_lips": ((120, 30, 18), 120 * (30 * 2 + 2 * 16 * 2 + 2 * 4 * 2)),
        "tie_anchor": ((34, 24, 4), 4 * (34 * 24 - a(4.5) - 2 * 3 * 14)),
        "half_pipe": ((95, 32, 16), 95 * (a(32) - a(26)) / 2),
        "entry_funnel": ((30, 30, 16), 12 * (a(20) - a(10)) + 4 * a(30) - _frustum(10, 18, 4)),
        "gland_panel": ((96, 46, 3), 3 * (96 * 46 - a(25) - 2 * a(16))),
        "slack_reel": ((60, 60, 24), 18 * a(32) + 6 * a(60) - 24 * a(8)),
        "roller_sleeve": ((14, 14, 23.5), 23.5 * (a(14) - a(8.1))),
        "hex_standoff": ((20 / sqrt(3), 10, 18), 18 * (50 * sqrt(3) - a(4.3))),
        "rail_pack": ((68, 18, 2.5), 2.5 * (68 * 18 - 2 * a(6.6))),
        "taper_bobbin": ((24, 24, 16), _frustum(24, 14, 16) - 16 * a(5.5)),
        "fork_shim": ((32, 28, 1.5), 1.5 * (32 * 28 - 16 * 10 - a(10) / 2)),
        "double_pilot": ((26, 26, 15), 8 * a(26) + 4 * a(16) + 3 * a(20) - 15 * a(10.2)),
        "eccentric_liner": ((22, 22, 12), 12 * (a(22) - a(8))),
        "level_wedge": ((60, 24, 10), (60 * 24 - a(6.5)) * (4 + 10) / 2),
    }
    rows = batches[0]
    assert [row["params"]["variant"] for row in rows] == list(expected)
    assert len({row["ref_stats"]["volume"] for row in rows}) == 40
    for row in rows:
        bbox, volume = expected[row["params"]["variant"]]
        stats = row["ref_stats"]
        assert stats["bbox"] == pytest.approx(bbox, abs=1e-6), row["id"]
        assert stats["volume"] == pytest.approx(volume, abs=1e-6), row["id"]
        assert stats["face_types"]["PLANE"] >= 2


def _contains(solid, location):
    # Probe from the bottom at the centre of the footprint, independent of model origin.
    x, y, z = location
    bounds = solid.bounding_box()
    return solid.is_inside((bounds.center().X + x, bounds.center().Y + y, bounds.min.Z + z))


def test_revision_fit_and_material_change(batches):
    primary = {row["id"]: row for row in batches[0]}
    # Signed volume difference, height difference, one changed point and one preserved point.
    expected = {
        "potting_tray": (6 * (70 * 44 - 66 * 40), 6, (34, 0, 23), (0, 0, 2), False),
        "logger_jacks": (2.5 * (_area(8) - _area(12)), 0, (23, -26, 11), (18, 26, 11), True),
        "stepper_square": (0, 0, (18, 18, 2), (14, 0, 2), True),
        "pilot_seat": (1.5 * (_area(12) - _area(24)), 0, (10, 0, 4), (10, 0, 2), True),
        "photoeye_angle": (0, 0, (0, 14, 12), (0, -7, 2), True),
        "range_slide": (-2 * 5 * 5 * 12, 0, (11, 0, 54), (0, 0, 32), True),
        "wire_comb": (-6 * 6 * 2 * 13, 0, (9, 0, 12), (0, 0, 12), True),
        "return_lips": (-2 * 120 * 2 * 2, 0, (0, 10, 17), (0, 12, 17), True),
        "roller_sleeve": (-4.5 * (_area(14) - _area(8.1)), -4.5, (6, 0, 21), (6, 0, 18), True),
        "fork_shim": (-1.5 * (16 * 2 + (_area(12) - _area(10)) / 2), 0, (8, 5.5, 1), (-8, 0, 1), True),
    }
    assert [row["params"]["variant"] for row in batches[1]] == list(expected)
    for revision in batches[1]:
        original = primary[revision["parent_id"]]
        variant = original["params"]["variant"]
        volume, dz, probe, preserved, formerly_solid = expected[variant]
        before, after = original["ref_stats"], revision["ref_stats"]
        assert after["volume"] - before["volume"] == pytest.approx(volume, abs=1e-6), variant
        x, y, z = before["bbox"]
        assert after["bbox"] == pytest.approx((x, y, z + dz), abs=1e-6), variant
        solids = [build_reference(row["reference_code"]) for row in (original, revision)]
        assert [_contains(s, probe) for s in solids] == [formerly_solid, not formerly_solid], variant
        assert all(_contains(s, preserved) for s in solids), variant
        if variant == "stepper_square":
            assert [_contains(s, (15.5, 15.5, 2)) for s in solids] == [False, True]
        if variant == "photoeye_angle":
            assert [_contains(s, (0, 14, 32)) for s in solids] == [False, True]


def test_asymmetric_features(batches):
    # Each pair samples air, then material. Mirroring a design can preserve volume and envelope.
    probes = {
        "logger_jacks": ((-24, -26, 11), (-24, 26, 11)),
        "relay_divider": ((-12, 0, 10), (12, 0, 10)),
        "board_posts": ((39, 24, 1), (42, 24, 9)),
        "card_sleeve": ((39, 0, 25), (-39, 0, 25)),
        "pilot_seat": ((18, 0, 5), (-18, 0, 5)),
        "belt_tensioner": ((30, 19, 3), (-30, 19, 3)),
        "tapered_arm": ((30, 0, 2), (-30, 0, 2)),
        "recessed_fasteners": ((17, 0, 5), (-17, 0, 5)),
        "probe_tab": ((13, 0, 2), (-13, 0, 2)),
        "reflector_flag": ((13, 0, 1), (-13, 0, 1)),
        "hall_riser": ((16, 6, 9), (16, 6, 7)),
        "beam_bridge": ((-7, 0, 30), (7, 0, 30)),
        "cable_saddle": ((0, 0, 3), (0, 0, 9)),
        "entry_funnel": ((7, 0, 15), (7, 0, 13)),
        "gland_panel": ((27, -10, 1), (27, 10, 1)),
        "taper_bobbin": ((10, 0, 14), (10, 0, 2)),
        "double_pilot": ((9, 0, 13), (9, 0, 1)),
        "eccentric_liner": ((5, -1, 6), (-5, -1, 6)),
        "level_wedge": ((-20, 0, 7), (20, 0, 7)),
    }
    primary = {row["params"]["variant"]: row for row in batches[0]}
    for variant, (void, material) in probes.items():
        solid = build_reference(primary[variant]["reference_code"])
        assert not _contains(solid, void), variant
        assert _contains(solid, material), variant
