"""Run CAD SFT and vLLM evaluation in separate, single-GPU Halo containers."""

# ruff: noqa: T201

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import modal

TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SERVE_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
CODE = Path("/code")
CACHE = Path("/mnt/halo-hf")
GPU = "H200"

app = modal.App(os.environ.get("HALO_CAD_MODAL_APP", "halo-cad"))
volume = modal.Volume.from_name("halo-hf-cache", version=2)
hf_secret = modal.Secret.from_name("halo-hf", required_keys=["HF_TOKEN"])
environment = {
    "HF_HOME": str(CACHE),
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
}

train_image = (
    modal.Image.from_registry(TRAIN_IMAGE)
    .entrypoint([])
    .env({**environment, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)
serve_image = (
    modal.Image.from_registry(SERVE_IMAGE)
    .entrypoint([])
    # Modal 2025.06 needs python on PATH and its dependencies visible to Halo sitecustomize.
    .run_commands(
        'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env({**environment, "VLLM_SERVER_DEV_MODE": "0"})
)

general_image = serve_image.pip_install("pyarrow==24.0.0")

if modal.is_local():
    ROOT = Path(__file__).resolve().parents[2]
    cad = ROOT / "competition/cad"
    train_image = train_image.add_local_dir(cad, CODE / "competition/cad", ignore=["__pycache__"])
    train_image = train_image.add_local_dir(ROOT / "competition/configs", CODE / "competition/configs")
    train_image = train_image.add_local_dir(ROOT / "competition/sft", CODE / "competition/sft")
    serve_image = serve_image.add_local_dir(cad, CODE / "competition/cad", ignore=["__pycache__"])
    general_image = general_image.add_local_dir(cad, CODE / "competition/cad", ignore=["__pycache__"])
    general_image = general_image.add_local_dir(ROOT / "competition/sft", CODE / "competition/sft")
    for name in ("eval.sh", "cad_eval.py", "general_screen.py"):
        path = Path("competition/eval") / name
        serve_image = serve_image.add_local_file(ROOT / path, str(CODE / path))
        general_image = general_image.add_local_file(ROOT / path, str(CODE / path))

resources = {
    "gpu": GPU,
    "cpu": 4.0,
    "memory": 32768,
    "volumes": {str(CACHE): volume},
    "timeout": 12 * 60,
    "startup_timeout": 5 * 60,
    "scaledown_window": 2,
    "max_containers": 1,
    "retries": 0,
}


def run(command, *, cwd, measure_gpu=False, env=None):
    print("$", *command, flush=True)
    started = time.monotonic()
    with tempfile.TemporaryFile(mode="w+") as samples:
        monitor = None
        if measure_gpu:
            monitor = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "--loop-ms=200"],
                stdout=samples,
            )
        try:
            subprocess.run(command, cwd=cwd, check=True, env=env)
            seconds = time.monotonic() - started
        finally:
            peak = None
            if monitor:
                monitor.terminate()
                monitor.wait()
                samples.seek(0)
                peak = max((int(line) for row in samples if (line := row.strip()).isdigit()), default=None)
                print(f"GPU peak sampled MiB={peak} (200 ms NVML samples)", flush=True)
    return {"seconds": seconds, "gpu_peak_sampled_mib": peak}


@app.function(image=general_image, **{**resources, "timeout": 25 * 60})
def distill_math(seed: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="halo-cad-distill-") as directory:
        output = Path(directory)
        measurement = run(
            [sys.executable, "-m", "competition.sft.distill", "--seed", str(seed), "--out", str(output)],
            cwd=CODE,
            measure_gpu=True,
        )
        return {"receipt": json.loads((output / "distill.json").read_text()), **measurement}


@app.function(image=train_image, cpu=4, memory=8192, timeout=10 * 60)
def render_sft(config: str, rows: bytes, distilled: bytes, allow_gold_math: bool) -> dict:
    import yaml  # noqa: PLC0415

    sys.path.insert(0, str(CODE))
    from competition.sft.render import render  # noqa: PLC0415

    recipe = yaml.safe_load((CODE / "competition/configs" / config).read_text())
    with tempfile.TemporaryDirectory(prefix="halo-cad-render-") as directory:
        output = Path(directory) / "train_messages.jsonl"
        receipt = render(rows, output, recipe, distilled=distilled, allow_gold_math=allow_gold_math)
        return {"receipt": receipt, "messages": output.read_bytes()}


@app.function(image=train_image, secrets=[hf_secret], **{**resources, "timeout": 90 * 60})
def train_hub(config: str, max_steps: int) -> dict:
    import yaml  # noqa: PLC0415

    from halo.cli import REPO_ROOT  # noqa: PLC0415

    recipe_path = Path("competition/configs") / config
    recipe = yaml.safe_load((CODE / recipe_path).read_text())
    output_dir = Path(recipe["output_dir"])
    if output_dir.is_absolute() or ".." in output_dir.parts or output_dir == Path("."):
        raise ValueError("Hub recipe output_dir must be relative to the Halo repository root")
    command = ["halo", "launch", "sft", str(recipe_path), "-n", "1", "--report_to=none"]
    if max_steps:
        command.append(f"--max_steps={max_steps}")
    env = {**os.environ, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "0"}
    run(["df", "-h", str(CACHE), "/tmp"], cwd=CODE)
    run(["nvidia-smi", "--query-gpu=name,memory.free,memory.total", "--format=csv"], cwd=CODE)
    job = CACHE / "cad-runs" / f"hub-{uuid.uuid4().hex[:10]}"
    job.mkdir(parents=True)
    destination = job / output_dir
    destination.mkdir(parents=True)
    # The Halo CLI changes to its installed repository root before invoking the trainer.
    launcher_output = REPO_ROOT / output_dir
    launcher_output.parent.mkdir(parents=True, exist_ok=True)
    launcher_output.symlink_to(destination, target_is_directory=True)
    try:
        measurement = run(command, cwd=CODE, measure_gpu=True, env=env)
        saved = []
        for path in destination.glob("checkpoint-*"):
            state = json.loads((path / "trainer_state.json").read_text())
            if not (path / "adapter_model.safetensors").is_file():
                raise RuntimeError(f"Missing PEFT adapter in {path}")
            saved.append({
                "path": str(path), "steps": state["global_step"], "epoch": state["epoch"],
                "training_log": state["log_history"],
            })
        saved.sort(key=lambda checkpoint: checkpoint["steps"])
        if max_steps:
            if [row["steps"] for row in saved] != [max_steps]:
                raise RuntimeError(f"Expected a checkpoint at step {max_steps}, got {saved}")
        else:
            epochs = float(recipe["num_train_epochs"])
            expected_epochs = list(range(1, int(epochs) + 1))
            if epochs != int(epochs):
                expected_epochs.append(epochs)
            expected_epochs = expected_epochs[-int(recipe["save_total_limit"]):]
            if [row["epoch"] for row in saved] != expected_epochs:
                raise RuntimeError(f"Expected checkpoints at epochs {expected_epochs}")
        return {"command": command, "checkpoints": saved, **measurement}
    finally:
        launcher_output.unlink()
        if max_steps:
            shutil.rmtree(job)
        volume.commit()


@app.function(image=serve_image, secrets=[hf_secret], **resources)
def evaluate(model: str, base_model: str, rows: str, dataset: str, seed: int, samples: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="halo-cad-eval-") as directory:
        temporary = Path(directory)
        requested_dataset = dataset
        if rows:
            source = temporary / "input.jsonl"
            source.write_text(rows)
            dataset = str(source)
        output = temporary / "output"
        args = [
            "bash",
            "competition/eval/eval.sh",
            "--model",
            model,
            "--eval-data",
            dataset,
            "--seed",
            str(seed),
            "--out",
            str(output),
            "--n-samples",
            str(samples),
        ]
        if base_model:
            args.extend(["--base-model", base_model])
        measurement = run(args, cwd=CODE, measure_gpu=True)
        report = json.loads((output / "report.json").read_text())
        report["eval_data"] = requested_dataset
        return {
            "modal_eval": measurement,
            "report": report,
            "completions": (output / "completions.jsonl").read_text(),
            "grades": json.loads((output / "grades.json").read_text()),
            "vllm_log": (output / "vllm.log").read_text(),
        }


@app.function(image=general_image, **resources)
def evaluate_general(model: str, base_model: str, rows: str, seed: int, no_system_prompt: bool) -> dict:
    with tempfile.TemporaryDirectory(prefix="halo-general-eval-") as directory:
        temporary = Path(directory)
        source = temporary / "input.jsonl"
        output = temporary / "output"
        command = [
            sys.executable,
            "-m",
            "competition.eval.general_screen",
            "--model",
            model,
            "--base-model",
            base_model,
            "--seed",
            str(seed),
            "--out",
            str(output),
        ]
        if no_system_prompt:
            command.append("--no-system-prompt")
        if rows:
            source.write_text(rows)
            command.extend(["--eval-data", str(source)])
        measurement = run(
            command,
            cwd=CODE,
            measure_gpu=True,
        )
        return {
            "modal_eval": measurement,
            "report": json.loads((output / "general.json").read_text()),
            "vllm_log": (output / "vllm.log").read_text(),
        }


@app.local_entrypoint()
def main(
    mode: str,
    config: str = "cad-sft-ministral3-8b-lora-v3b.yaml",
    train_data: str = "",
    eval_data: str = "",
    model: str = "",
    base_model: str = "",
    seed: int = 42,
    n_samples: int = 1,
    out: str = "",
    max_steps: int = 0,
    distill_data: str = "",
    no_system_prompt: bool = False,
    allow_gold_math: bool = False,
) -> None:
    if mode == "distill":
        if not out:
            raise ValueError("distill requires --out")
        result = distill_math.remote(seed)
        output = Path(out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in result["receipt"].items() if key != "rows"}), flush=True)
        return
    if mode in {"render", "train-hub"}:
        if Path(config).name != config or not (ROOT / "competition/configs" / config).is_file():
            raise ValueError("config must name a YAML file in competition/configs")
        if mode == "render":
            if not train_data or not out:
                raise ValueError("render requires --train-data and --out")
            rendered = render_sft.remote(
                config,
                Path(train_data).read_bytes(),
                Path(distill_data).read_bytes() if distill_data else b"",
                allow_gold_math,
            )
            output = Path(out)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(rendered["messages"])
            receipt = rendered["receipt"]
            output.with_suffix(output.suffix + ".sha256").write_text(f"{receipt['sha256']}  {output.name}\n")
            output.with_suffix(output.suffix + ".receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
            print(json.dumps({
                key: value for key, value in receipt.items()
                if not key.endswith("_indices") and key != "tool_call_proof"
            }), flush=True)
        else:
            if max_steps < 0:
                raise ValueError("--max-steps must be non-negative")
            result = train_hub.remote(config, max_steps)
            print(json.dumps({
                **result,
                "checkpoints": [
                    {key: value for key, value in checkpoint.items() if key != "training_log"}
                    for checkpoint in result["checkpoints"]
                ],
            }), flush=True)
            if out:
                Path(out).write_text(json.dumps(result, indent=2) + "\n")
        return
    if mode not in {"eval", "general"}:
        raise ValueError("mode must be distill, render, train-hub, eval or general")
    if not model:
        raise ValueError("eval and general require --model")
    if mode == "eval" and not eval_data:
        raise ValueError("eval requires --eval-data")
    if n_samples < 1:
        raise ValueError("--n-samples must be at least one")
    result = {}
    if mode == "eval":
        source = Path(eval_data)
        result["evaluation"] = evaluate.remote(
            model,
            base_model,
            source.read_text() if source.is_file() else "",
            eval_data,
            seed,
            n_samples,
        )
        print(json.dumps(result["evaluation"]["report"], indent=2), flush=True)
    else:
        result["evaluation"] = evaluate_general.remote(
            model, base_model or model, Path(eval_data).read_text() if eval_data else "", seed, no_system_prompt
        )
    if out:
        Path(out).write_text(json.dumps(result, indent=2) + "\n")
