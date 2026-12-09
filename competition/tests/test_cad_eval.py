import hashlib
import json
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
    command, _, identity = cad_eval.launch_command(args)
    assert calls == [("wanted/checkpoint", "eval-tag", False), ("wanted/base", "base-tag", False)]
    assert command[command.index("--revision") + 1] == "a" * 40
    assert command[command.index("--tokenizer-revision") + 1] == "b" * 40
    assert command[command.index("--served-model-name") + 1] == identity["id"]
    assert identity["model"] == {"source": "wanted/checkpoint", "revision_sha": "a" * 40}
    assert identity["tokenizer"] == {"source": "wanted/base", "revision_sha": "b" * 40}
    assert identity["chat_template_sha256"] == hashlib.sha256(template).hexdigest()
