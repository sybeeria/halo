"""Exercise the same HTTP protocol used by the workbench, including concurrent repair."""

import asyncio
import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from competition.cad.prompt import extract_code
from competition.demo.parameters import revise
from competition.demo.protocol import MAX_BODY_BYTES
from competition.demo.workbench import ARCHIVES, SESSION_SECONDS, RequestError, Workbench, mount_editor

SPEC = "Plate 75 x 35 x 7 mm."
CODE = "from build123d import *\nw = 70\nresult = Box(w, 35, 7)"


def _built(width):
    return {
        "metrics": {"closed": True, "bbox": [width, 35, 7], "solid_count": 1, "volume": width * 35 * 7},
        "mesh": {"vertices": [[0, 0, 0]], "faces": [[0, 0, 0]]},
        "step": "c3RlcA==",
    }


def _client(workbench):
    return TestClient(mount_editor(FastAPI(), workbench))


def test_archives_are_unmodified_b1_replies():
    report = Path(__file__).resolve().parents[1] / "results/shipped/b1-eval_final_600-seed1.json"
    evidence = json.loads(report.read_bytes())["evaluation"]
    answers = {row["id"]: extract_code(row["reply"]) for row in map(json.loads, evidence["completions"].splitlines())}
    grades = {row["id"]: row["error_class"] for row in evidence["grades"]["results"]}
    assert len(ARCHIVES) == 4
    assert [row["original_grade"] for row in ARCHIVES.values()] == ["ok", "ok", "ok", "wrong_shape"]
    for ident, example in ARCHIVES.items():
        assert example["code"] == answers[ident] + "\n"
        assert example["original_grade"] == grades[ident]


def test_immutable_source_and_expiration():
    clock = [1]
    programs = []

    async def build(code):
        programs.append(code)
        return _built(99)

    with _client(Workbench(build, clock=lambda: clock[0])) as client:
        assert client.get("/editor/").status_code == 200
        assert "inspection" in client.get("/editor/editor.js").text
        catalog = client.get("/editor/examples").json()
        assert catalog["live"] is False
        first = catalog["examples"][0]
        assert set(first) == {"id", "label", "spec"}
        program = ARCHIVES[first["id"]]["code"]
        archive = client.post("/editor/example", json={"id": first["id"]}).json()
        token = archive["token"]
        assert archive["code"] == program
        assert [p["value"] for p in archive["parameters"]][:4] == [99, 44, 48, 6]
        for values in ({"height": 62}, {"length": 117}):
            response = client.post("/editor/edit", json={"token": token, "values": values})
            assert response.headers["cache-control"] == "no-store"
            assert response.json()["code"] == revise(program, values)
            assert response.json()["origin"] == "edited"
        assert programs == [program, revise(program, {"height": 62}), revise(program, {"length": 117})]
        assert client.post("/editor/generate", json={"spec": SPEC}).status_code == 403
        assert client.post("/editor/edit", json={"token": "bad", "values": {"height": 61}}).status_code == 410
        for invalid in ({"height": False}, {"x": 14}, {"height": 99}, {"height": "10"}, [], [1]):
            assert client.post("/editor/edit", json={"token": token, "values": invalid}).status_code == 422
        clock[0] += SESSION_SECONDS
        assert client.post("/editor/edit", json={"token": token, "values": {"height": 61}}).status_code == 410
        assert len(programs) == 3


@pytest.mark.parametrize("auto", [True, False])
def test_ai_repair_keeps_only_strict_improvement(auto):
    calls = []

    async def generate(spec, messages):
        calls.append((spec, messages))
        width = 70 if messages is None else 75
        return {"code": revise(CODE, {"w": width}), **_built(width)}

    with _client(Workbench(None, generate)) as client:
        part = client.post("/editor/generate", json={"spec": SPEC, "auto_repair": auto}).json()
        if not auto:
            assert part["can_repair"]
            assert part["checks"][0]["status"] == "mismatch"
            token = part["token"]
            part = client.post("/editor/repair", json={"token": token}).json()
            assert client.post("/editor/repair", json={"token": token}).status_code == 409
        assert part["origin"] == "repaired"
        assert part["can_repair"] is False
        assert part["metrics"]["bbox"] == [75, 35, 7]
        assert [check["status"] for check in part["checks"]] == ["match"] * 3
        assert part["code"] == revise(CODE, {"w": 75})
        assert len(calls) == 2
        assert calls[0] == (SPEC, None)
        assert "measured 70 mm" in calls[1][1][-1]["content"]
        assert client.post("/editor/repair", json={"token": part["token"]}).status_code == 409


def test_no_user_code_or_cross_site_posts():
    with _client(Workbench(None)) as client:
        for action in ("example", "generate", "repair", "edit"):
            assert client.post("/editor/" + action, json={"code": CODE}).status_code == 422
        assert client.post("/editor/example", json={}, headers={"sec-fetch-site": "cross-site"}).status_code == 403
        assert client.post("/editor/example", content="{}").status_code == 415
        assert client.post("/editor/generate", json={"spec": "x" * MAX_BODY_BYTES}).status_code == 413
        assert client.post("/editor/example", json={"id": list(ARCHIVES)}).status_code == 404
        assert client.get("/editor/archives.json").status_code == 404


def test_failed_build_quota_and_racing_attempts():
    async def run():
        entered = asyncio.Event()
        release = asyncio.Event()
        calls = []

        async def generate(spec, messages):
            calls.append(messages)
            if messages is None:
                return {"code": None, "error": "no_code"}
            entered.set()
            await release.wait()
            return {"code": CODE, "error": "invalid_solid"}

        service = Workbench(None, generate)
        original = await service.run("generate", {"spec": SPEC})
        assert original["error"] == "The reply did not contain a Python program."
        assert original["can_repair"] is True
        job = {"token": original["token"]}
        pending = asyncio.create_task(service.run("repair", job))
        await asyncio.wait_for(entered.wait(), timeout=1)
        with pytest.raises(RequestError, match="no repair"):
            await service.run("repair", job)
        release.set()
        replay = await pending
        assert replay["token"] == job["token"] and replay["can_repair"] is False
        assert replay["error"] == original["error"] and "Kept the first" in replay["repair_note"]
        assert len(calls) == 2

    asyncio.run(run())


def test_unavailable_correction_preserves_valid_first_program():
    async def generate(spec, messages):
        if messages:
            raise RequestError(429, "Daily limit reached.")
        return {"code": CODE, **_built(70)}

    with _client(Workbench(None, generate)) as client:
        part = client.post("/editor/generate", json={"spec": SPEC, "auto_repair": True}).json()
        assert part["origin"] == "generated" and part["code"] == CODE
        assert part["repair_note"] == "Daily limit reached."
        assert client.post("/editor/generate", json={"spec": SPEC, "auto_repair": "false"}).status_code == 422


@pytest.mark.parametrize("count", (0, True, 2, 5, "4"))
def test_other_sampling_budgets_never_spend_quota(count):
    calls = []

    async def generate(spec, messages):
        calls.append(spec)

    with _client(Workbench(None, generate)) as client:
        assert client.post("/editor/generate", json={"spec": SPEC, "samples": count}).status_code == 422
    assert calls == []


def test_four_candidates_pick_first_strictly_better_and_skip_unneeded_repair():
    calls = []
    responses = [
        {"code": None, "error": "no_code"},
        {"code": CODE, **_built(70)},
        {"code": revise(CODE, {"w": 75}), **_built(75)},
        {"code": revise(CODE, {"w": 75}) + "\n# equivalent", **_built(75)},
    ]

    async def generate(spec, messages):
        calls.append((spec, messages))
        return responses[len(calls) - 1]

    with _client(Workbench(None, generate)) as client:
        queued = client.post(
            "/editor/generate",
            json={"spec": SPEC, "samples": 4, "auto_repair": True},
            headers={"prefer": "respond-async"},
        )
        assert queued.status_code == 202 and set(queued.json()) == {"ticket"}
        response = client.post("/editor/poll", json=queued.json())
        assert response.status_code == 200
        assert response.json()["selection"] == {"selected": 3, "count": 4, "limited": False}
        assert response.json()["code"] == responses[2]["code"]
        assert response.json()["can_repair"] is False
        assert client.post("/editor/poll", json=queued.json()).status_code == 410
        assert client.post("/editor/poll", json={"ticket": "unused"}).status_code == 410
    assert calls == [(SPEC, None)] * 4


def test_partial_batch_and_parameter_state():
    calls = []

    async def generate(spec, messages):
        calls.append(spec)
        if len(calls) > 1:
            raise RequestError(429, "Exhausted")
        return {"code": CODE, **_built(70)}

    async def build(code):
        assert code == revise(CODE, {"w": 75})
        return _built(75)

    with _client(Workbench(build, generate)) as client:
        result = client.post("/editor/generate", json={"spec": SPEC, "samples": 4, "auto_repair": True}).json()
        assert result["selection"] == {"count": 1, "selected": 1, "limited": True}
        edit = client.post("/editor/edit", json={"token": result["token"], "values": {"w": 75}}).json()
        assert edit["parameters"][0]["value"] == 75
        assert edit["changes"] == [{"name": "w", "before": 70, "after": 75, "unit": "mm"}]
        assert [check["status"] for check in edit["checks"]] == ["match"] * 3
    assert calls == [SPEC, SPEC]


@pytest.mark.parametrize("auto", [False, True])
def test_unavailable_repair_preserves_downloads_and_does_not_retry(auto):
    calls = []
    original = {"code": CODE, **_built(70)}

    async def generate(spec, messages):
        calls.append(messages)
        if messages is not None:
            raise TimeoutError("internal detail")
        return original

    async def build(code):
        assert code == CODE
        return _built(70)

    with _client(Workbench(build, generate)) as client:
        job = {"spec": SPEC, "auto_repair": auto}
        ticket = client.post("/editor/generate", json=job, headers={"prefer": "respond-async"}).json()
        response = client.post("/editor/poll", json=ticket)
        if not auto:
            ticket = client.post(
                "/editor/repair", json={"token": response.json()["token"]}, headers={"prefer": "respond-async"}
            ).json()
            response = client.post("/editor/poll", json=ticket)
        assert response.status_code == 200
        part = response.json()
        assert {k: part[k] for k in original} == original
        assert part["can_repair"] is False
        assert part["repair_note"] == "The repair service did not respond. Kept the original program."
        assert client.post("/editor/repair", json={"token": part["token"]}).status_code == 409
    assert len(calls) == 2


def test_interrupted_sampling_uses_best_completed_program_when_available():
    calls = []

    async def generate(spec, messages):
        calls.append(messages)
        if len(calls) == 1:
            return {"error": "no_code", "code": None}
        if len(calls) == 2:
            return {"code": CODE, **_built(70)}
        raise RequestError(503, "Unavailable")

    with _client(Workbench(None, generate)) as client:
        response = client.post("/editor/generate", json={"spec": SPEC, "samples": 4, "auto_repair": True})
        assert response.status_code == 200
        result = response.json()
        assert result["selection"] == {"selected": 2, "count": 2, "limited": False, "interrupted": True}
        assert result["code"] == CODE and result["step"] == _built(70)["step"]
        assert calls == [None] * 3
        assert client.post("/editor/generate", json={"spec": SPEC, "samples": 4}).status_code == 503


@pytest.mark.parametrize(
    ("spec", "bbox"),
    [
        ("Plate 60 x 30 x 7 mm. Face off 2 mm from the top.", [60, 30, 5]),
        ("Plate 60 x 30 x 7 mm. Mill 2 mm off the top.", [60, 30, 5]),
        ("Plate 60 x 30 x 7 mm. Face 2 mm off the top.", [60, 30, 5]),
        ("Plate 60 x 30 x 7 mm. Grind 1.5 mm from each side.", [57, 30, 7]),
        ("Plate 30 x 60 x 5 mm. Rotate it 90 degrees about Z.", [60, 30, 5]),
    ],
)
def test_initial_stock_is_not_assumed_to_be_the_finished_envelope(spec, bbox):
    async def generate(text, messages):
        assert messages is None
        result = _built(60)
        result["metrics"]["bbox"] = bbox
        return {"code": CODE, **result}

    with _client(Workbench(None, generate)) as client:
        part = client.post("/editor/generate", json={"spec": spec, "auto_repair": True}).json()
        assert part["can_repair"] is False
        assert [(c["feature"], c["status"]) for c in part["checks"]] == [("Envelope", "unknown")]


def test_multirow_pattern_does_not_measure_pitch_between_coincident_columns():
    spec = "Drill four Ø4 through holes on a rectangle, X pitch 24 mm, Y = -5 and +5."
    bores = [
        {"axis": "Z", "center": [x, y, 0], "diameter": 4, "through": True, "depth": 7}
        for x in (-12, 12)
        for y in (-5, 5)
    ]

    async def generate(text, messages):
        assert messages is None
        result = _built(70)
        result["metrics"]["bores"] = bores
        return {"code": CODE, **result}

    with _client(Workbench(None, generate)) as client:
        part = client.post("/editor/generate", json={"spec": spec, "auto_repair": True}).json()
        assert part["can_repair"] is False
        statuses = {c["feature"]: c["status"] for c in part["checks"]}
        assert statuses["Bore diameter"] == "match"
        assert statuses["Bore pitch"] == "unknown"


def test_counterbore_angle_does_not_hide_an_actual_stock_error():
    spec = "Plate 75 x 35 x 7 mm. Countersink the two bores at a 90 degree included angle."

    async def generate(text, messages):
        return {"code": CODE, **_built(70)}

    with _client(Workbench(None, generate)) as client:
        part = client.post("/editor/generate", json={"spec": spec}).json()
        assert part["can_repair"] is True
        assert part["checks"][0] == {
            "feature": "Envelope X",
            "detail": "Expected 75 mm, measured 70 mm.",
            "status": "mismatch",
        }


@pytest.mark.parametrize("samples", [1, 4])
def test_an_unmeasurable_pitch_is_no_improvement_on_a_wrong_pitch(samples):
    spec = "Plate 100 x 30 x 5 mm. Drill four Ø4 through holes along Z, X pitch 24 mm, all centered on Y = 0."
    calls = []

    async def generate(text, messages):
        calls.append(messages)
        first = len(calls) == 1
        result = _built(100)
        bores = [
            {"axis": "Z", "center": [x, 0 if first else 5 * (-1) ** i, 0], "diameter": 4, "through": True, "depth": 5}
            for i, x in enumerate((-30, -10, 10, 30))
        ]
        result["metrics"].update({"bbox": [100, 30, 5], "bores": bores})
        return {"code": CODE if first else CODE + "\n# staggered", **result}

    with _client(Workbench(None, generate)) as client:
        part = client.post("/editor/generate", json={"spec": spec, "samples": samples, "auto_repair": True}).json()
        assert part["origin"] == "generated" and part["code"] == CODE
        assert part["can_repair"] is False
        assert [c["feature"] for c in part["checks"] if c["status"] == "mismatch"] == ["Bore pitch"]
        assert calls[:-1] == [None] * samples
        assert "Bore pitch." in calls[-1][-1]["content"]
        if samples == 4:
            assert part["selection"] == {"count": 4, "selected": 1, "limited": False}
