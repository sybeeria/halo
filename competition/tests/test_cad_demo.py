import base64
import hashlib
import json
import sys
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from competition.cad.prompt import extract_code
from competition.demo.protocol import reserve_request, unused_dimensions, validate_request
from competition.demo.space.examples import EXAMPLES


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
    pytest.importorskip("modal")
    pytest.importorskip("gradio", minversion="6.15.1")
    from fastapi.testclient import TestClient  # noqa: PLC0415

    from competition.demo import modal_demo  # noqa: PLC0415

    now = datetime(2026, 12, 9, tzinfo=UTC)
    today = now.date().isoformat()
    counter = {"usage": {"day": today, "used": 35}}
    example = EXAMPLES["Counterbored washer"]
    code = "x, offset = 2, -3\nresult = Box(x, x, x)"
    step = b"ISO-10303-21;\nEND-ISO-10303-21;"
    completions = []

    def complete(spec, seed):
        completions.append((spec, seed))
        if spec == example:
            return {"code": code, "timing": {}}
        if spec == "Custom":
            return {"code": "result = Box(2, 2, 2)", "timing": {}}
        return {"code": None}

    def build(source):
        assert source in {code, "result = Box(2, 2, 2)"}
        return {
            "step": base64.b64encode(step).decode(),
            "metrics": {"bbox": [2, 2, 2], "volume": 8, "solid_count": 1, "closed": True, "step_roundtrip": True},
            "mesh": {"vertices": [[0, 0, 0], [2, 0, 0], [0, 2, 0]], "faces": [[0, 1, 2]]},
        }

    generate_part = modal_demo.generate_part.local

    async def generate_locally(payload, correction=None):
        return generate_part(payload, correction)

    monkeypatch.setattr(modal_demo, "datetime", SimpleNamespace(now=now.astimezone))
    monkeypatch.setattr(modal_demo, "quota", counter)
    monkeypatch.setattr(modal_demo, "generate_part", SimpleNamespace(remote=SimpleNamespace(aio=generate_locally)))
    monkeypatch.setattr(modal_demo, "Model", lambda: SimpleNamespace(complete=SimpleNamespace(remote=complete)))
    monkeypatch.setattr(modal_demo, "build_cad", SimpleNamespace(remote=build))
    monkeypatch.setenv("HALO_CAD_DEMO_KEY", "demo-test-only")

    def generate_in_gradio(client, spec):
        joined = client.post("/gradio_api/call/generate", json={"data": [spec]})
        assert joined.status_code == 200
        event = client.get(f"/gradio_api/call/generate/{joined.json()['event_id']}")
        assert event.status_code == 200
        assert "event: complete" in event.text
        return json.loads(event.text.split("data: ", 1)[1])

    with TestClient(modal_demo.gateway.local()) as gateway, TestClient(modal_demo.ui.local()) as ui:
        assert "Halo CAD · Workbench" in ui.get("/editor/").text
        catalog = ui.get("/editor/examples").json()
        assert catalog["live"] and len(catalog["examples"]) == 4
        assert set(catalog["examples"][0]) == {"id", "label", "spec"}
        ticket = ui.post("/editor/generate", headers={"Prefer": "respond-async"}, json={"spec": "Custom"})
        assert ticket.status_code == 202 and set(ticket.json()) == {"ticket"}
        generated = ui.post("/editor/poll", json=ticket.json())
        assert generated.status_code == 200
        assert generated.json()["step"] == base64.b64encode(step).decode()
        assert generated.json()["code"] == "result = Box(2, 2, 2)"
        assert ui.post("/editor/poll", json=ticket.json()).status_code == 410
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
        markdown = "\n".join(
            c["props"]["value"] for c in ui.get("/config").json()["components"] if c["type"] == "markdown"
        )
        assert "A cold request can take about" in markdown
        assert "Unedited examples use seed 42." in markdown and "40 requests per UTC day" in markdown
        assert "https://huggingface.co/spaces/sybeeria/halo-cad/resolve/main/gallery/halo-cad-demo.mp4" in markdown
        status = "Solid built. We haven’t checked whether it matches your specification."
        assert generate_in_gradio(ui, "Custom")[-1] == status
        source, preview, download, measurements, warning = generate_in_gradio(ui, example)
        assert source == code
        assert ui.get(preview["url"]).content.startswith(b"\x89PNG")
        assert ui.get(download["url"]).content == step
        assert measurements == "Bounding box (X × Y × Z)  2.000 × 2.000 × 2.000 mm\nVolume  8.000 mm³\nSolid count  1"
        assert warning == status + "\nWarning — the code never reads offset. Check for missing features."
        limit_message = "Daily limit reached. Watch the recorded example or try again after midnight UTC."
        assert generate_in_gradio(ui, "Another browser part") == ["", None, None, None, limit_message]
        denied = gateway.post("/", headers=auth, json={"spec": "Another scripted part"})
        assert denied.status_code == 429
        assert denied.json() == {"error": limit_message}
        editing = ui.post("/editor/generate", json={"spec": "Over quota", "samples": 4})
        assert editing.status_code == 429 and editing.json() == denied.json()

    assert completions == [
        ("Custom", None),
        ("Scripted part", 7),
        ("Browser part", None),
        ("Custom", None),
        (example, 42),
    ]
    assert counter == {"usage": {"day": today, "used": 40}}


@pytest.mark.parametrize(
    ("program", "names"),
    [
        ("diameter, (x, y) = 20, (-4, +3.5)\nresult = Circle(diameter)", ["x", "y"]),
        ("a = b = 2\nz: float = -1.5\nresult = Box(a, a, a)", ["b", "z"]),
        ("visible = True\nlabel = 'abc'\narea = 2 * 3\nwith BuildPart():\n    local = 1", []),
        ("height = 1\nwith BuildPart():\n    Box(height, 1, 1)", []),
        ("a, b = ", []),
    ],
)
def test_unused_dimensions(program, names):
    assert unused_dimensions(program) == names


@pytest.mark.parametrize(
    ("prefix", "wrong", "correct"),
    [("shipped/b1", (129, 811), (13, 655)), ("retrain/rerun", (109, 1036), (2, 551))],
)
def test_archived_dimension_warnings(prefix, wrong, correct):
    results = Path(__file__).resolve().parents[1] / "results"
    total, flagged = Counter(), Counter()
    for seed in (1, 2, 3):
        run = json.loads((results / f"{prefix}-eval_final_600-seed{seed}.json").read_text())["evaluation"]
        assert run["report"]["seed"] == seed
        grades = {r["id"]: r["error_class"] for r in run["grades"]["results"]}
        assert len(grades) == len(run["grades"]["results"]) == 600
        for line in run["completions"].splitlines():
            sample = json.loads(line)
            outcome = grades.pop(sample["id"])
            total[outcome] += 1
            code = extract_code(sample["reply"])
            assert code
            if unused_dimensions(code):
                flagged[outcome] += 1
        assert not grades
    assert (flagged["wrong_shape"], total["wrong_shape"]) == wrong
    assert (flagged["ok"], total["ok"]) == correct


def test_demo_model_pins(monkeypatch, tmp_path):
    pytest.importorskip("modal")
    from competition.demo import modal_demo  # noqa: PLC0415

    download = Mock()
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    modal_demo.cache_public_models()
    assert download.call_args_list == [
        call(
            "sybeeria/halo-cad-ministral3-8b-lora",
            revision="1f0f0c54ced318eb021be5c35f878bbd27689a1f",
            token=False,
            local_dir=modal_demo.HUB_ADAPTER,
            allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
        ),
        call(
            "mistralai/Ministral-3-8B-Instruct-2512-BF16",
            revision="fb3313d27dd71163eb24636a1845883489b542f2",
            token=False,
            local_dir=modal_demo.BASE_PATH,
        ),
    ]
    assert modal_demo.ADAPTER_SHA256 == "1e8b7eac3f7fb3d5abf83a512f4a7261681269373aa5d24a8a7064b25ddf1002"
    weights = tmp_path / "adapter_model.safetensors"
    weights.write_bytes(b"adapter")
    monkeypatch.setattr(modal_demo, "ADAPTER_SHA256", hashlib.sha256(b"adapter").hexdigest())
    modal_demo.verify_adapter(tmp_path)
    weights.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="Adapter SHA-256"):
        modal_demo.verify_adapter(tmp_path)


def test_inspection_failures_are_explained_in_gradio():
    pytest.importorskip("gradio", minversion="6.15.1")
    from competition.demo.space.app import format_result  # noqa: PLC0415

    for code, message in {
        "mesh_limit": "The preview mesh was empty or too large.",
        "inspection_failed": "The geometry could not be safely inspected.",
        "step_failed": "STEP export or the re-import check failed.",
    }.items():
        assert format_result({"error": code}) == ("", None, None, None, message)
