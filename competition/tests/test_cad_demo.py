from datetime import date

import pytest

from competition.demo.protocol import reserve_request, validate_request


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"spec": "  Make a plate.  "}, ("Make a plate.", None)),
        ({"spec": "é" * 2_000, "seed": 2**32 - 1}, ("é" * 2_000, 2**32 - 1)),
    ],
)
def test_validate_request(body, expected):
    assert validate_request(body) == expected


@pytest.mark.parametrize(
    "body",
    [
        None,
        [],
        {},
        {"spec": " \n "},
        {"spec": 12},
        {"spec": "é" * 2_001},
        {"spec": "\ud800"},
        {"spec": "Box", "seed": True},
        {"spec": "Box", "seed": "1"},
        {"spec": "Box", "seed": -1},
        {"spec": "Box", "seed": 2**32},
        {"spec": "Box", "code": "x"},
    ],
)
def test_invalid_request(body):
    with pytest.raises(ValueError):
        validate_request(body)


def test_daily_cap():
    store = {}
    today, tomorrow = date(2026, 12, 9).isoformat(), date(2026, 12, 10).isoformat()
    assert reserve_request(store, today, 2) is True
    assert reserve_request(store, today, 2) is True
    assert reserve_request(store, today, 2) is False
    assert store == {"usage": {"day": today, "used": 2}}
    assert reserve_request(store, tomorrow, 2) is True
    assert store == {"usage": {"day": tomorrow, "used": 1}}
