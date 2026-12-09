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


def test_gateway_and_gradio_share_daily_cap(monkeypatch):
    import json  # noqa: PLC0415
    from datetime import UTC, datetime  # noqa: PLC0415
    from types import SimpleNamespace  # noqa: PLC0415

    pytest.importorskip("modal")
    pytest.importorskip("gradio", minversion="6.15.1")
    from fastapi.testclient import TestClient  # noqa: PLC0415

    from competition.demo import modal_demo  # noqa: PLC0415

    now = datetime(2026, 12, 9, tzinfo=UTC)
    today = now.date().isoformat()
    counter = {"usage": {"day": today, "used": 38}}
    completions = []

    def complete(spec, seed):
        completions.append((spec, seed))
        return {"code": None}

    generate_part = modal_demo.generate_part.local

    async def generate_locally(payload):
        return generate_part(payload)

    monkeypatch.setattr(modal_demo, "datetime", SimpleNamespace(now=now.astimezone))
    monkeypatch.setattr(modal_demo, "quota", counter)
    monkeypatch.setattr(modal_demo, "generate_part", SimpleNamespace(remote=SimpleNamespace(aio=generate_locally)))
    monkeypatch.setattr(modal_demo, "Model", lambda: SimpleNamespace(complete=SimpleNamespace(remote=complete)))
    monkeypatch.setenv("HALO_CAD_DEMO_KEY", "demo-test-only")

    def generate_in_gradio(client, spec):
        joined = client.post("/gradio_api/call/generate", json={"data": [spec]})
        assert joined.status_code == 200
        event = client.get(f"/gradio_api/call/generate/{joined.json()['event_id']}")
        assert event.status_code == 200
        assert "event: complete" in event.text
        return json.loads(event.text.split("data: ", 1)[1])

    with TestClient(modal_demo.gateway.local()) as gateway, TestClient(modal_demo.ui.local()) as ui:
        auth = {"Authorization": "Bearer demo-test-only"}
        scripted = gateway.post("/", headers=auth, json={"spec": "Scripted part", "seed": 7})
        assert scripted.status_code == 200
        assert scripted.json() == {"code": None, "error": "no_code"}

        bypass = ui.post("/gradio_api/run/generate", json={"data": ["Skip the queue"]})
        assert bypass.status_code == 404
        assert "Please join the queue" in bypass.json()["detail"]

        assert generate_in_gradio(ui, "x" * 2_001)[-1] == "Enter a part spec of 1–2,000 characters."
        assert generate_in_gradio(ui, "Browser part") == [
            "",
            None,
            None,
            None,
            "The model did not return a complete Python code block.",
        ]
        limit_message = "The daily request limit has been reached. Try again after midnight UTC."
        assert generate_in_gradio(ui, "Another browser part") == ["", None, None, None, limit_message]
        denied = gateway.post("/", headers=auth, json={"spec": "Another scripted part"})
        assert denied.status_code == 429
        assert denied.json() == {"error": limit_message}

    assert completions == [("Scripted part", 7), ("Browser part", None)]
    assert counter == {"usage": {"day": today, "used": 40}}
