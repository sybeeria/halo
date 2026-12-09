"""Run CAD SFT and vLLM evaluation in separate, single-GPU Halo containers."""

# ruff: noqa: T201

import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import UTC, datetime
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


ULTRACHAT = "HuggingFaceH4/ultrachat_200k"
ULTRACHAT_REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
ULTRACHAT_SPLIT = "train_sft"
GENERAL_ROWS = 664


def write_messages(path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def prepare_stage_a(recipe, temporary, cad_rows, source_rows):
    from datasets import load_dataset  # noqa: PLC0415 - Halo training image dependency
    from transformers import AutoTokenizer  # noqa: PLC0415 - Halo training image dependency

    from halo.data.chat_render import render_conversation, tokenize_rendered  # noqa: PLC0415 - Halo training only

    if len(cad_rows) != 6000 or len(recipe["dataset"]) != 2:
        raise ValueError("Stage A requires 6,000 CAD rows and a two-file dataset list")
    tokenizer = AutoTokenizer.from_pretrained(recipe["model_name_or_path"], revision=recipe["model_revision"])

    def token_count(row):
        text = render_conversation(tokenizer, row["messages"], row, conversation_field=recipe["conversation_field"])
        return len(tokenize_rendered(tokenizer, text, truncation=False, padding=False)["input_ids"])

    limit = recipe["max_length"]
    cad_lengths = [token_count(row) for row in cad_rows]
    cad_longest = max(cad_lengths)
    print(f"CAD rendered lengths: rows={len(cad_rows)} longest={cad_longest} max_length={limit}", flush=True)
    if cad_longest > limit:
        raise ValueError("Stage A max_length would truncate at least one CAD row")

    general = load_dataset(
        ULTRACHAT, revision=ULTRACHAT_REVISION, split=ULTRACHAT_SPLIT, token=False,
        cache_dir=str(temporary / "datasets"),
    )
    if len(general) != 207865:
        raise ValueError("Pinned UltraChat split has an unexpected row count")
    candidates = random.Random(recipe["seed"]).sample(range(len(general)), len(general))
    selected, selected_indices, lengths = [], [], []
    skipped_long = 0
    for index in candidates:
        row = {"messages": general[index]["messages"]}
        length = token_count(row)
        if length > limit:
            skipped_long += 1
            continue
        selected.append(row)
        selected_indices.append(index)
        lengths.append(length)
        if len(selected) == GENERAL_ROWS:
            break
    if len(selected) != GENERAL_ROWS:
        raise RuntimeError("UltraChat sample exhausted before reaching the configured row count")

    sources = [temporary / Path(value).name for value in recipe["dataset"]]
    for path, rows in zip(sources, (cad_rows, selected), strict=True):
        write_messages(path, rows)
    recipe["dataset"] = [str(path) for path in sources]
    metadata = {
        "seed": recipe["seed"],
        "cad_rows": len(cad_rows),
        "cad_data_sha256": hashlib.sha256(source_rows.encode()).hexdigest(),
        "cad_longest_tokens": cad_longest,
        "general_dataset": ULTRACHAT,
        "general_revision": ULTRACHAT_REVISION,
        "general_split": ULTRACHAT_SPLIT,
        "general_source_rows": len(general),
        "general_rows": len(selected),
        "general_candidate_rows_over_limit": skipped_long,
        "general_longest_tokens": max(lengths),
        "general_fraction": len(selected) / (len(cad_rows) + len(selected)),
        "general_indices": selected_indices,
        "general_messages_sha256": hashlib.sha256(sources[1].read_bytes()).hexdigest(),
        "max_length": limit,
    }
    print("Stage A data:", json.dumps({key: v for key, v in metadata.items() if key != "general_indices"}), flush=True)
    return metadata


@app.function(image=train_image, **{**resources, "timeout": 90 * 60})
def train(config: str, rows: str, steps: int) -> dict:
    """Persist the final adapter and the merged checkpoint."""
    import yaml  # noqa: PLC0415 - available in the Halo training image

    sys.path.insert(0, str(CODE))
    config_path = CODE / "competition/configs" / config
    recipe = yaml.safe_load(config_path.read_text())
    items = [json.loads(line) for line in rows.splitlines() if line.strip()]
    if len(items) < (16 if steps else 1):
        raise ValueError("The smoke needs 16 CAD training rows; normal training needs at least one.")
    if steps:
        items = items[:16]
    from competition.cad.prompt import sft_messages  # noqa: PLC0415 - checkout mounted at /code

    date = datetime.now(UTC).strftime("%Y%m%d")
    run_name = f"stageA-{date}-seed{recipe['seed']}-{uuid.uuid4().hex[:10]}"
    job = CACHE / "cad-runs" / run_name
    job.mkdir(parents=True)
    output = job / "adapter"
    workspace = Path("/workspace")
    started = time.monotonic()
    print(f"CAD training rows={len(items)} model={recipe['model_name_or_path']} job={job}", flush=True)
    run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], cwd=workspace)
    run(["df", "-h", str(CACHE), "/tmp"], cwd=workspace)
    measurements = {"adapter": str(output), "job": str(job), "base_model": recipe["model_name_or_path"]}
    try:
        with tempfile.TemporaryDirectory(prefix="halo-cad-train-") as directory:
            temporary = Path(directory)
            cad_rows = [{"messages": sft_messages(item)} for item in items]
            if steps:
                data = temporary / "cad-sft-train.jsonl"
                write_messages(data, cad_rows)
                recipe["dataset"] = str(data)
            else:
                measurements["data"] = prepare_stage_a(recipe, temporary, cad_rows, rows)
            resolved_config = temporary / "run.yaml"
            resolved_config.write_text(yaml.safe_dump(recipe, sort_keys=False))
            (job / "resolved-config.yaml").write_text(resolved_config.read_text())
            if not steps:
                (job / "data.json").write_text(json.dumps(measurements["data"], indent=2) + "\n")
            args = [f"--output_dir={output}", "--report_to=none"]
            if steps:
                args.extend(
                    [
                        f"--max_steps={steps}",
                        "--save_strategy=steps",
                        f"--save_steps={steps}",
                        "--per_device_train_batch_size=2",
                        "--gradient_accumulation_steps=4",
                        "--packing=false",
                        "--warmup_steps=0",
                        "--dataloader_num_workers=0",
                        "--enable_efficiency_metrics=true",
                    ]
                )
            measurements["train"] = run(
                ["halo", "launch", "sft", str(resolved_config), "-n", "1", *args], cwd=workspace, measure_gpu=True
            )
        expected_steps = steps or (
            (len(items) + measurements["data"]["general_rows"])
            // (recipe["per_device_train_batch_size"] * recipe["gradient_accumulation_steps"])
            * int(recipe["num_train_epochs"])
        )
        saved = output / f"checkpoint-{expected_steps}"
        state = json.loads((saved / "trainer_state.json").read_text())
        if state["global_step"] != expected_steps or not (saved / "adapter_model.safetensors").is_file():
            raise RuntimeError(f"Missing PEFT adapter at optimizer step {expected_steps}")
        measurements["adapter"] = str(saved)
        measurements["steps"] = state["global_step"]
        measurements["epoch"] = state["epoch"]
        measurements["training_log"] = state["log_history"]
        (job / "training.json").write_text(json.dumps(measurements, indent=2) + "\n")
        volume.commit()
        merged = job / "merged"
        measurements["merge"] = run(
            [
                sys.executable,
                "-m",
                "scripts.after_training.merge_peft_adapters",
                "--adapter_dir",
                str(saved),
                "--output_dir",
                str(merged),
                "--base_revision",
                recipe["model_revision"],
                "--device_map",
                "auto",
            ],
            cwd=workspace,
            measure_gpu=True,
        )
        if not (merged / "config.json").is_file() or not list(merged.glob("*.safetensors")):
            raise RuntimeError("Merge did not publish a Transformers checkpoint")
        measurements["merged"] = str(merged)
        measurements["wall_seconds"] = time.monotonic() - started
        (job / "training.json").write_text(json.dumps(measurements, indent=2) + "\n")
        volume.commit()
    except BaseException:
        if "steps" not in measurements:
            shutil.rmtree(job)
        volume.commit()
        raise
    return measurements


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
def render_sft(config: str, rows: bytes, distilled: bytes) -> dict:
    import yaml  # noqa: PLC0415

    sys.path.insert(0, str(CODE))
    from competition.sft.render import render  # noqa: PLC0415

    recipe = yaml.safe_load((CODE / "competition/configs" / config).read_text())
    with tempfile.TemporaryDirectory(prefix="halo-cad-render-") as directory:
        output = Path(directory) / "train_messages.jsonl"
        receipt = render(rows, output, recipe, distilled=distilled)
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
def evaluate_general(model: str, base_model: str, rows: str, seed: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="halo-general-eval-") as directory:
        temporary = Path(directory)
        source = temporary / "input.jsonl"
        output = temporary / "output"
        command = [
            sys.executable,
            "competition/eval/general_screen.py",
            "--model",
            model,
            "--base-model",
            base_model,
            "--seed",
            str(seed),
            "--out",
            str(output),
        ]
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
    config: str = "cad-sft-ministral3-8b-lora.yaml",
    train_data: str = "",
    eval_data: str = "",
    model: str = "",
    base_model: str = "",
    seed: int = 42,
    n_samples: int = 1,
    out: str = "",
    max_steps: int = 0,
    distill_data: str = "",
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
        if mode == "train-hub" and config == "cad-sft-ministral3-8b-lora.yaml":
            config = "cad-sft-ministral3-8b-lora-hub.yaml"
        if Path(config).name != config or not (ROOT / "competition/configs" / config).is_file():
            raise ValueError("config must name a YAML file in competition/configs")
        if mode == "render":
            if not train_data or not out:
                raise ValueError("render requires --train-data and --out")
            rendered = render_sft.remote(
                config, Path(train_data).read_bytes(), Path(distill_data).read_bytes() if distill_data else b""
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
    if mode not in {"smoke", "smoke-train", "train", "eval", "general"}:
        raise ValueError("mode must be distill, render, train-hub, smoke, smoke-train, train, eval or general")
    if mode in {"eval", "smoke"} and not eval_data:
        raise ValueError("eval and smoke require --eval-data")
    if mode in {"eval", "general"} and not model:
        raise ValueError("eval and general require --model")
    if n_samples < 1:
        raise ValueError("--n-samples must be at least one")
    result = {}
    if mode in {"train", "smoke", "smoke-train"}:
        if Path(config).name != config or not (ROOT / "competition/configs" / config).is_file():
            raise ValueError("config must name a YAML file in competition/configs")
        result["training"] = train.remote(config, Path(train_data).read_text(), 0 if mode == "train" else 2)
        base_model = result["training"]["base_model"]
        model = result["training"].get("merged", model)
        print(json.dumps({"training": {
            k: v for k, v in result["training"].items() if k not in {"training_log", "data"}
        }}, indent=2), flush=True)
        if out:
            Path(out).write_text(json.dumps(result, indent=2) + "\n")
    if mode in {"eval", "smoke"}:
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
    if mode == "general":
        result["evaluation"] = evaluate_general.remote(
            model, base_model or model, Path(eval_data).read_text() if eval_data else "", seed
        )
    if out:
        Path(out).write_text(json.dumps(result, indent=2) + "\n")
