"""Exercise the release entrypoint locally with a fake GPU, server and training CLI."""

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

pytest.importorskip("modal")
from competition.venue import rehearse  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    code = tmp_path / "code"
    (code / "competition/eval").mkdir(parents=True)
    manifest = yaml.safe_load((ROOT / rehearse.MANIFEST).read_text())
    recipe = Path(manifest["run"]["config"])
    (code / recipe.parent).mkdir(parents=True)
    for path in (recipe, rehearse.MANIFEST):
        shutil.copyfile(ROOT / path, code / path)
    monkeypatch.setattr(rehearse.cad_app, "CODE", code)
    monkeypatch.setattr(rehearse, "_preflight", lambda root: "H200, 140000")
    monkeypatch.setattr(rehearse.modal, "current_function_call_id", lambda: "fixture")
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_HOME", "/stale")
    monkeypatch.setenv("HF_HUB_CACHE", "/stale")
    monkeypatch.setenv("CAD_VLLM_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monitor = tmp_path / "nvidia-smi"
    # The Hopper image's shell startup queries nvidia-smi, which would recursively launch this stub.
    monkeypatch.delenv("BASH_ENV", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    monitor.write_text("#!/bin/sh\necho 123\n")
    monitor.chmod(0o755)
    return code, manifest


@pytest.fixture
def evaluator(checkout, monkeypatch):
    code, manifest = checkout
    script = code / "competition/eval/eval.sh"
    script.write_text(
        """
set -eu
test ! -e "$HF_HOME"
test -z "${HF_HUB_CACHE-}${HF_TOKEN-}${CAD_VLLM_BASE_URL-}"
test "$HF_HUB_DISABLE_IMPLICIT_TOKEN$VLLM_NO_USAGE_STATS$DO_NOT_TRACK" = 111
python3 - "$@" <<'EOF'
import json, os, sys
from pathlib import Path
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
model, seed, base = args['--model'], int(args['--seed']), args['--base-model']
out = Path(os.environ['TMPDIR']) / f'cad-eval-seed{seed}-result'
out.mkdir()
src = Path(os.environ['HF_HOME']) / 'snapshot'
src.mkdir(parents=True)
(src / 'adapter_model.safetensors').write_bytes(b'weights')
(src / 'adapter_config.json').write_bytes(b'config')
def identity(value):
    repo, revision = value.split('@')
    return {'source': repo, 'revision_sha': revision}
served = dict(mode='managed', model=identity(model), loaded_base=identity(base), tokenizer=identity(base),
              served_source=str(src), model_card={'root': str(src)})
report = dict(seed=seed, model=model, eval_data=args['--eval-data'], served=served, samples_per_item=1,
              items_sha256='fixture', items=600, replies=600, sandbox_self_check={'passed': True})
(out / 'report.json').write_text(json.dumps(report))
(out / 'completions.jsonl').write_text('{}\\n' * 600)
(out / 'grades.json').write_text(json.dumps({'results': [{}] * 600}))
(out / 'vllm.log').write_text('local')
EOF
"""
    )
    monkeypatch.setattr(rehearse, "ITEMS_SHA256", "fixture")
    monkeypatch.setattr(rehearse, "ADAPTER_SHA256", hashlib.sha256(b"weights").hexdigest())
    monkeypatch.setattr(rehearse, "CONFIG_SHA256", hashlib.sha256(b"config").hexdigest())
    monkeypatch.setattr(rehearse, "evaluate", SimpleNamespace(remote=rehearse.evaluate.local))
    return manifest


@pytest.mark.parametrize("mode", ["base", "adapter"])
def test_release_evaluation(evaluator, mode, tmp_path):
    out = tmp_path / f"{mode}.json"
    rehearse.main(mode, str(out), 2)
    result = json.loads(out.read_text())
    proof, evaluation = result["provenance"], result["evaluation"]
    assert proof["command"] == evaluator["finetune"]["eval_command"]
    assert proof["SEED"] == "2"
    assert proof["empty_hf_home"] is True
    assert proof["hf_token"] is False
    assert proof["vllm_no_usage_stats"] is True
    assert evaluation["report"]["seed"] == 2
    assert evaluation["vllm_log"] == "local"
    assert evaluation["completions"] == "{}\n" * 600
    assert evaluation["grades"] == {"results": [{}] * 600}
    if mode == "adapter":
        expected = evaluator["finetune"]["checkpoint"].split("huggingface.co/")[1].replace("/tree/", "@")
        assert proof["adapter_sha256"] == hashlib.sha256(b"weights").hexdigest()
    else:
        expected = evaluator["finetune"]["eval_command"].split("--base-model ")[1].split()[0]
        assert "adapter_sha256" not in proof
    assert proof["MODEL"] == evaluation["report"]["model"] == expected
    with pytest.raises(FileExistsError):
        rehearse.main(mode, str(out), 2)


@pytest.mark.parametrize("name", ["ADAPTER_SHA256", "CONFIG_SHA256", "ITEMS_SHA256"])
def test_mismatched_artifact_fails_without_evidence(evaluator, tmp_path, monkeypatch, name):
    monkeypatch.setattr(rehearse, name, "bad")
    out = tmp_path / "rejected.json"
    with pytest.raises(RuntimeError, match="differ|disagree"):
        rehearse.main("adapter", str(out))
    assert not out.exists()


def test_inherited_hub_token_is_refused(evaluator, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-only")
    with pytest.raises(RuntimeError, match="credentials"):
        rehearse.main("base", str(tmp_path / "rejected.json"))


@pytest.mark.parametrize("steps", [1, 2])
def test_training_smoke(checkout, monkeypatch, tmp_path, steps):
    code, manifest = checkout
    recipe_path = code / manifest["run"]["config"]
    before = recipe_path.read_bytes()
    output = Path(yaml.safe_load(before)["output_dir"])
    assert not output.is_absolute() and ".." not in output.parts
    installed = tmp_path / "installed"
    monkeypatch.setitem(sys.modules, "halo.cli", SimpleNamespace(REPO_ROOT=installed))
    monkeypatch.setattr(rehearse, "train", SimpleNamespace(remote=rehearse.train.local))
    expected_args = manifest["run"]["command"].removeprefix("halo ")
    cli = tmp_path / "halo"
    cli.write_text(
        f"""#!/bin/sh
set -eu
test ! -e "$HF_HOME"
test "$*" = "{expected_args} --max_steps=2"
test -f "$3"
cd "{installed / output}"
mkdir checkpoint-2
echo '{{"global_step":{steps},"epoch":0.1,"log_history":[{{"loss":1}}]}}' > checkpoint-2/trainer_state.json
echo smoke > checkpoint-2/adapter_model.safetensors
"""
    )
    cli.chmod(0o755)
    out = tmp_path / "train.json"
    if steps == 1:
        with pytest.raises(RuntimeError, match="two-step"):
            rehearse.main("train", str(out))
        assert not out.exists()
    else:
        rehearse.main("train", str(out))
        result = json.loads(out.read_text())
        assert result["command"] == [*manifest["run"]["command"].split(), "--max_steps=2"]
        assert result["checkpoints"][0]["training_log"] == [{"loss": 1}]
        assert result["checkpoints"][0]["steps"] == 2
    assert recipe_path.read_bytes() == before
    assert not (installed / output).is_symlink()
