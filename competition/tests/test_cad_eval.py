import hashlib
import json
import socket
import sys
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import pytest

from competition.eval import cad_eval


@pytest.fixture
def model_endpoint():
    models = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            assert self.path == "/v1/models"
            data = json.dumps({"data": models}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as endpoint:
        worker = Thread(target=endpoint.serve_forever, daemon=True)
        worker.start()
        yield f"http://127.0.0.1:{endpoint.server_port}/v1", models
        endpoint.shutdown()
        worker.join()


def test_external_server_validates_id_and_checkpoint(model_endpoint):
    url, cards = model_endpoint
    args = Namespace(base_url=url, model="wanted/checkpoint", server_model="cad-model")
    cards[:] = [{"id": "other", "root": "wanted/checkpoint"}]
    with pytest.raises(RuntimeError, match="Expected one model"), cad_eval.server(args):
        pytest.fail("An unregistered model was accepted")
    cards[:] = [{"id": "cad-model", "root": "other/checkpoint"}]
    with pytest.raises(RuntimeError, match="other/checkpoint"), cad_eval.server(args):
        pytest.fail("A mismatched checkpoint was accepted")
    cards[:] = [{"id": "cad-model", "root": "wanted/checkpoint"}]
    with cad_eval.server(args) as (server, _, identity):
        assert server == url
        assert identity["model"] == {"source": "wanted/checkpoint", "revision_sha": None}
        assert identity["id"] == "cad-model"
        assert identity["chat_template_sha256"] is None
    revision = "f" * 40
    args.model += f"@{revision}"
    with pytest.raises(RuntimeError, match="required commit"), cad_eval.server(args):
        pytest.fail("An unverified revision was accepted")
    cards[0]["root"] = f"/hf/models--wanted--checkpoint/snapshots/{revision}"
    with cad_eval.server(args) as (_, _, identity):
        assert identity["model"]["revision_sha"] == revision


def test_managed_launch_pins_model_tokenizer_and_template(tmp_path, monkeypatch):
    calls = []
    template = b"{{ messages | length }}"
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": template.decode()}))

    class Hub:
        def model_info(self, repo, revision, *, token):
            calls.append((repo, revision, token))
            return SimpleNamespace(id=repo, sha="a" * 40 if revision == "eval-tag" else "b" * 40)

    def snapshot(repo, *, revision, allow_patterns, token):
        assert repo == "wanted/base" and revision == "b" * 40 and token is False
        assert "chat_template.jinja" in allow_patterns
        return str(tmp_path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=Hub, snapshot_download=snapshot))
    monkeypatch.setattr(cad_eval, "adapter_config", lambda repo, sha: None)
    args = Namespace(model="wanted/checkpoint@eval-tag", base_model="wanted/base@base-tag", out=tmp_path, seed=42)
    monkeypatch.delenv("CAD_VLLM_PORT", raising=False)
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        command, url, identity = cad_eval.launch_command(args)
        port = int(command[command.index("--port") + 1])
        assert port != occupied.getsockname()[1]
        assert url == f"http://127.0.0.1:{port}/v1"
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", port))
    assert calls == [("wanted/checkpoint", "eval-tag", False), ("wanted/base", "base-tag", False)]
    assert command[command.index("--revision") + 1] == "a" * 40
    assert command[command.index("--tokenizer-revision") + 1] == "b" * 40
    assert command[command.index("--served-model-name") + 1] == identity["id"]
    assert identity["model"] == {"source": "wanted/checkpoint", "revision_sha": "a" * 40}
    assert identity["tokenizer"] == {"source": "wanted/base", "revision_sha": "b" * 40}
    assert identity["chat_template_sha256"] == hashlib.sha256(template).hexdigest()


def test_sandbox_check_aborts_before_serving(tmp_path, monkeypatch):
    item = {
        "id": "first",
        "family": "box",
        "split": "dev",
        "spec": "A cube",
        "reference_code": "from build123d import Box\nresult = Box(1, 1, 1)",
        "params": {},
        "ref_stats": {},
    }
    source = tmp_path / "dev.jsonl"
    source.write_text(json.dumps(item) + "\n")
    monkeypatch.setattr(
        sys, "argv", ["cad_eval.py", "--model", "base", "--seed", "41", "--eval-data", str(source)]
    )
    temp_repo = tmp_path / "repo"
    temp_repo.mkdir()
    monkeypatch.setattr(cad_eval, "ROOT", temp_repo)
    monkeypatch.setattr(cad_eval.tempfile, "gettempdir", lambda: str(temp_repo))
    runtime = {"CAD_PYTHONPATH": "/example"}
    monkeypatch.setattr(cad_eval, "bootstrap_env", lambda: runtime)
    monkeypatch.setenv("HF_TOKEN", "fixture-token")

    def busted_grader(items_path, completions_path, grades_path, env):
        assert env is runtime
        assert json.loads(items_path.read_text()) == item
        assert json.loads(completions_path.read_text()) == {
            "id": "first",
            "reply": "```python\n" + item["reference_code"] + "\n```",
        }
        assert grades_path.parent.parent.parent == tmp_path
        assert grades_path.parent.parent.name.startswith("cad-eval-seed41-")
        return [{"id": "first", "passed": False, "error_class": "import_error"}]

    monkeypatch.setattr(cad_eval, "grade", busted_grader)
    monkeypatch.setattr(cad_eval, "server", lambda _: pytest.fail("Started vLLM before validating the grader"))
    with pytest.raises(RuntimeError, match="CAD sandbox self-check failed for first: import_error"):
        cad_eval.main()


@pytest.mark.parametrize("second_attempt_succeeds", [True, False])
def test_decode_retries_a_failed_request_once(monkeypatch, second_attempt_succeeds):
    requests = []

    def request(url, key, body):
        requests.append((url, key, body))
        if len(requests) == 1 or not second_attempt_succeeds:
            raise TimeoutError("connection stalled")
        return {
            "model": "model",
            "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
        }

    monkeypatch.setattr(cad_eval, "request_json", request)
    args = Namespace(n_samples=1, seed=2)
    endpoint = "http://127.0.0.1:8000/v1"
    rows = [{"id": "a"}]
    if second_attempt_succeeds:
        replies, finishes = cad_eval.decode(rows, lambda _: [], args, endpoint, "model", None)
        assert replies == [{"id": "a", "reply": "hello"}]
        assert finishes == {"stop": 1}
    else:
        with pytest.raises(TimeoutError, match="connection stalled"):
            cad_eval.decode(rows, lambda _: [], args, endpoint, "model", None)
    assert requests == [(endpoint + "/chat/completions", None, requests[0][2])] * 2


def test_jsonl_preserves_valid_utf8_and_escapes_unpaired_surrogates(tmp_path):
    row = {"reply": "±" + chr(0xD800)}
    output = tmp_path / "out.jsonl"
    cad_eval.write_jsonl(output, [row])
    raw = output.read_text(encoding="utf-8")
    assert raw == '{"reply": "±\\ud800"}\n'
    assert json.loads(raw) == row


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("org/repo", ("org/repo", None)),
        ("org/repo@" + "a" * 40, ("org/repo", "a" * 40)),
        ("https://huggingface.co/org/repo", ("org/repo", None)),
        ("https://huggingface.co/org/repo/", ("org/repo", None)),
        ("https://huggingface.co/org/repo/tree/" + "b" * 40, ("org/repo", "b" * 40)),
        ("https://huggingface.co/org/repo/tree/main/", ("org/repo", "main")),
    ],
)
def test_model_spec_accepts_hub_ids_and_urls(value, expected):
    assert cad_eval.model_spec(value) == expected


def test_model_spec_rejects_empty_revision():
    with pytest.raises(ValueError, match="Missing Hub revision"):
        cad_eval.model_spec("org/repo@")
