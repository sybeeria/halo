"""Rehearse the public CAD release on a fresh H200 with no Hub credentials."""

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import modal

from competition.venue import cad_app

ADAPTER_SHA256 = "1e8b7eac3f7fb3d5abf83a512f4a7261681269373aa5d24a8a7064b25ddf1002"
CONFIG_SHA256 = "6f4b9f0467f39872310e4badba9cdd2a3021819fa55371c2ff75b4c08a4e60d9"
ITEMS_SHA256 = "38a46aa5e1b3fd21fe12654b00d1ae44214d92b00d4100975a6a97e43fe52f67"
MANIFEST = Path("competition/submission.yaml")
app = modal.App("halo-cad-rehearsal")
resources = {"gpu": cad_app.GPU, "cpu": 4, "memory": 32768, "timeout": 30 * 60, "startup_timeout": 600, "retries": 0}


def _image(image):
    if not modal.is_local():
        return image
    helper = "competition/venue/cad_app.py"
    return image.add_local_file(cad_app.ROOT / helper, f"/root/{helper}").add_local_file(
        cad_app.ROOT / MANIFEST, str(cad_app.CODE / MANIFEST)
    )


serve_image = _image(cad_app.serve_image)
if modal.is_local():
    serve_image = serve_image.add_local_dir(cad_app.ROOT / "competition/configs", cad_app.CODE / "competition/configs")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _dataset(url):
    match = re.fullmatch(r"https://huggingface\.co/datasets/([\w.-]+/[\w.-]+)/blob/([a-f0-9]{40})/(.+)", url)
    if not match:
        raise ValueError(f"Expected a commit-pinned dataset URL, got {url}")
    return f"hf://datasets/{match[1]}@{match[2]}/{match[3]}"


def _preflight(root):
    subprocess.run(["df", "-h", str(root)], check=True)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"], text=True
    ).strip()
    if cad_app.GPU not in gpu or "\n" in gpu or int(gpu.split(",")[-1]) < 120_000:
        raise RuntimeError(f"Expected one free H200, got {gpu}")
    ram = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
    if ram < 24 * 1024**2 or shutil.disk_usage(root).free < 35 * 1024**3:
        raise RuntimeError("Need 24 GiB free RAM and 35 GiB free scratch")
    return gpu


def _prepare(root, training):
    import yaml  # noqa: PLC0415

    if any(os.environ.get(key) for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN")):
        raise RuntimeError("Remove Hub credentials before rehearsing")
    # The grader drops to nobody before it imports the CAD runtime.
    root.chmod(0o711)
    home = root / "home"
    home.mkdir(mode=0o700)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "HUGGING", "CAD_", "MODAL_"))}
    for name in ("TRANSFORMERS_CACHE", "VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCH_HOME", "CUDA_CACHE_PATH"):
        env.pop(name, None)
    env.update(
        HOME=str(home),
        XDG_CACHE_HOME=str(home / ".cache"),
        TMPDIR=str(root),
        HF_HOME=str(home / "hf"),
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        CAD_RUNTIME_DIR=str(root / "runtime"),
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
    )
    if Path(env["HF_HOME"]).exists():
        raise RuntimeError("Expected a fresh Hub cache")
    code = cad_app.CODE
    manifest = yaml.safe_load((code / MANIFEST).read_text())
    run, ft = manifest["run"], manifest["finetune"]
    config = code / run["config"]
    recipe = yaml.safe_load(config.read_text())
    if (
        (run["hardware"], run["gpus"]) != (cad_app.GPU, 1)
        or run["command"] != ft["command"]
        or run["config"] != ft["recipe"]
        or recipe["seed"] != manifest["result"]["seed"]
        or recipe["dataset"] != _dataset(ft["dataset"])
        or recipe["model_name_or_path"] != manifest["extra"]["model"]
        or not re.fullmatch("[0-9a-f]{40}", recipe["model_revision"])
    ):
        raise ValueError("Training recipe, manifest and H200 launch disagree")
    proof = {
        "started_at": datetime.now(UTC).isoformat(),
        "image": cad_app.TRAIN_IMAGE if training else cad_app.SERVE_IMAGE,
        "gpu_free_mib": _preflight(root),
        "modal_call": modal.current_function_call_id(),
        "hf_token": "HF_TOKEN" in env,
        "empty_hf_home": not Path(env["HF_HOME"]).exists(),
        "vllm_no_usage_stats": env["VLLM_NO_USAGE_STATS"] == "1",
        "base_model": f"{recipe['model_name_or_path']}@{recipe['model_revision']}",
        "manifest_sha256": _digest(code / MANIFEST),
        "recipe_sha256": _digest(config),
        "runner_sha256": _digest(Path(__file__)),
        "venue_sha256": _digest(Path(cad_app.__file__)),
        "source_sha256": {str(p.relative_to(code)): _digest(p) for p in sorted(code.rglob("*")) if p.is_file()},
    }
    return manifest, recipe, env, proof


@app.function(image=serve_image, **resources)
def evaluate(mode: str, seed: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="cad-release-") as directory:
        root = Path(directory)
        manifest, _, env, proof = _prepare(root, False)
        ft, base = manifest["finetune"], proof["base_model"]
        adapter = re.fullmatch(r"https://huggingface\.co/([\w.-]+/[\w.-]+)/tree/([a-f0-9]{40})", ft["checkpoint"])
        if not adapter or mode not in {"adapter", "base"} or seed not in range(1, manifest["result"]["repeats"] + 1):
            raise ValueError("Expected a pinned adapter, base or adapter mode and a release seed")
        model = base if mode == "base" else f"{adapter[1]}@{adapter[2]}"
        env.update(MODEL=model, SEED=str(seed))
        command = ft["eval_command"]
        dataset = _dataset(ft["eval_data"])
        if shlex.split(command) != [
            "bash",
            "competition/eval/eval.sh",
            "--model",
            "$MODEL",
            "--base-model",
            base,
            "--eval-data",
            dataset,
            "--seed",
            "$SEED",
        ]:
            raise ValueError("Check eval_command against the model and dataset pins")
        measured = cad_app.run(["bash", "-euc", command], cwd=cad_app.CODE, measure_gpu=True, env=env)
        [output] = root.glob(f"cad-eval-seed{seed}-*")
        report = json.loads((output / "report.json").read_text())
        served = report["served"]
        proof.update(command=command, MODEL=model, SEED=str(seed))
        if (
            report["seed"] != seed
            or report["model"] != model
            or report["eval_data"] != dataset
            or report["items_sha256"] != ITEMS_SHA256
            or report["samples_per_item"] != 1
            or report["sandbox_self_check"]["passed"] is not True
            or served["mode"] != "managed"
        ):
            raise RuntimeError("Evaluation evidence disagrees with the release command")
        for key, expected in (("model", model), ("loaded_base", base), ("tokenizer", base)):
            item = served[key]
            if f"{item['source']}@{item['revision_sha']}" != expected:
                raise RuntimeError(f"Unexpected {key} identity {item}")
        if mode == "adapter":
            source = Path(served["served_source"])
            if source != Path(served["model_card"]["root"]) or not source.is_relative_to(env["HF_HOME"]):
                raise RuntimeError("vLLM did not serve the fresh Hub adapter")
            proof["adapter_sha256"] = _digest(source / "adapter_model.safetensors")
            proof["adapter_config_sha256"] = _digest(source / "adapter_config.json")
            if (proof["adapter_sha256"], proof["adapter_config_sha256"]) != (ADAPTER_SHA256, CONFIG_SHA256):
                raise RuntimeError("Served adapter files differ from the released weights or config")
        completions = (output / "completions.jsonl").read_text()
        grades = json.loads((output / "grades.json").read_text())
        if (report["items"], report["replies"], len(completions.splitlines()), len(grades["results"])) != (600,) * 4:
            raise RuntimeError("Incomplete release evaluation")
        return {
            "provenance": proof,
            "evaluation": {
                "modal_eval": measured,
                "report": report,
                "completions": completions,
                "grades": grades,
                "vllm_log": (output / "vllm.log").read_text(),
            },
        }


@app.function(image=_image(cad_app.train_image), **resources)
def train() -> dict:
    from halo.cli import REPO_ROOT  # noqa: PLC0415

    with tempfile.TemporaryDirectory(prefix="cad-release-") as directory:
        root = Path(directory)
        manifest, recipe, env, proof = _prepare(root, True)
        run = manifest["run"]
        command = shlex.split(run["command"])
        if command != ["halo", "launch", "sft", run["config"], "-n", "1", "--report_to=none"]:
            raise ValueError("Expected the single-GPU CAD SFT command")
        command.append("--max_steps=2")
        proof.update(command=run["command"], seed=recipe["seed"], dataset=recipe["dataset"])
        # Halo changes cwd to the installed repo. Keep the recipe unchanged and the save outside it.
        output = Path(recipe["output_dir"])
        if output.is_absolute() or ".." in output.parts or output == Path("."):
            raise ValueError("Unsafe recipe output_dir")
        link = REPO_ROOT / output
        link.parent.mkdir(parents=True, exist_ok=True)
        destination = root / "checkpoints"
        destination.mkdir()
        link.symlink_to(destination, target_is_directory=True)
        try:
            measured = cad_app.run(command, cwd=cad_app.CODE, measure_gpu=True, env=env)
        finally:
            link.unlink()
        [checkpoint] = destination.glob("checkpoint-*")
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        if (
            state["global_step"] != 2
            or not state["log_history"]
            or not (checkpoint / "adapter_model.safetensors").stat().st_size
        ):
            raise RuntimeError("Expected a two-step training log and saved LoRA weights")
        proof["smoke_adapter_sha256"] = _digest(checkpoint / "adapter_model.safetensors")
        saved = {"path": str(checkpoint), "steps": 2, "epoch": state["epoch"], "training_log": state["log_history"]}
        return {"command": command, "checkpoints": [saved], **measured, "provenance": proof}


@app.local_entrypoint()
def main(mode: str, out: str, seed: int = 1) -> None:
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    if mode == "train":
        result = train.remote()
    elif mode in {"adapter", "base"}:
        result = evaluate.remote(mode, seed)
    else:
        raise ValueError("Choose train, adapter or base")
    with target.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
