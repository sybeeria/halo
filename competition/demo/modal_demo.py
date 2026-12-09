"""Authenticated, scale-to-zero inference and sandboxed CAD for the demo."""

# ruff: noqa: T201

import contextlib
import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import modal

APP_NAME = "halo-cad-demo"
BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BASE_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"
CACHE = Path("/mnt/halo-hf")
HUB_ADAPTER = "sybeeria/halo-cad-ministral3-8b-lora@1f0f0c54ced318eb021be5c35f878bbd27689a1f"
ADAPTER = str(CACHE / "cad-runs/hub-4dda596506/checkpoints/cad-sft-ministral3-8b-lora-v3b/checkpoint-1267")
GPU = "A100-40GB"
IDLE_SECONDS = 120
MODEL_NAME = "halo-cad-lora"
VLLM_URL = "http://127.0.0.1:8765/v1"
CODE = Path("/code")
CAD_RUNTIME = "/opt/halo-cad"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("halo-hf-cache", version=2).with_mount_options(read_only=True)
hf_secret = modal.Secret.from_name("halo-hf", required_keys=["HF_TOKEN"])
demo_secret = modal.Secret.from_name(APP_NAME, required_keys=["HALO_CAD_DEMO_KEY"])
quota = modal.Dict.from_name(f"{APP_NAME}-quota", create_if_missing=True)

cpu_image = modal.Image.debian_slim(python_version="3.12")
gateway_image = cpu_image.pip_install("fastapi==0.115.14")
cad_image = modal.Image.from_registry("ubuntu:24.04", add_python="3.12").apt_install(
    "curl", "util-linux", "libexpat1", "libseccomp2", "libstdc++6", "libgomp1", "libglib2.0-0t64", "libgl1"
)
gpu_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env(
        {
            "HF_HOME": "/tmp/halo-demo-hf",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "VLLM_SERVER_DEV_MODE": "0",
            "VLLM_NO_USAGE_STATS": "1",
            "DO_NOT_TRACK": "1",
        }
    )
)
if modal.is_local():
    ROOT = Path(__file__).resolve().parents[2]
    gateway_image = gateway_image.add_local_file(
        ROOT / "competition/demo/protocol.py", str(CODE / "competition/demo/protocol.py")
    )
    cad_image = (
        cad_image.add_local_dir(ROOT / "competition/cad", CODE / "competition/cad", ignore=["__pycache__"], copy=True)
        .run_commands(
            f"bash {CODE}/competition/cad/bootstrap.sh --target {CAD_RUNTIME} > {CAD_RUNTIME}.env",
        )
        .add_local_file(ROOT / "competition/demo/export_brep.py", str(CODE / "competition/demo/export_brep.py"))
    )
    gpu_image = gpu_image.add_local_file(
        ROOT / "competition/eval/cad_eval.py", str(CODE / "competition/eval/cad_eval.py")
    ).add_local_file(ROOT / "competition/cad/prompt.py", str(CODE / "competition/cad/prompt.py"))


@app.cls(
    image=gpu_image,
    gpu=GPU,
    cpu=4,
    memory=16_384,
    volumes={str(CACHE): volume},
    secrets=[hf_secret],
    min_containers=0,
    max_containers=1,
    scaledown_window=IDLE_SECONDS,
    timeout=110,
    startup_timeout=180,
    retries=0,
)
class Model:
    @modal.enter()
    def start(self):
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        sys.path.insert(0, str(CODE))
        from competition.eval.cad_eval import wait_for_model, write_chat_template  # noqa: PLC0415

        started = time.monotonic()
        self.requests = 0
        base = CACHE / "hub" / f"models--{BASE.replace('/', '--')}" / "snapshots" / BASE_REVISION
        if not (base / "model.safetensors.index.json").is_file():
            raise RuntimeError("The pinned base-model snapshot is missing from halo-hf-cache.")
        adapter = ADAPTER
        if not adapter.startswith("/"):
            repo, _, revision = adapter.partition("@")
            adapter = snapshot_download(
                repo,
                revision=revision,
                token=os.environ["HF_TOKEN"],
                allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
            )
        if not (Path(adapter) / "adapter_model.safetensors").is_file():
            raise RuntimeError("The LoRA adapter weights are missing.")

        template = Path("/tmp/halo-demo-chat-template.jinja")
        template_digest = write_chat_template(base, None, template)
        config = json.loads((Path(adapter) / "adapter_config.json").read_text())
        command = [
            "vllm",
            "serve",
            str(base),
            "--host",
            "127.0.0.1",
            "--port",
            "8765",
            "--served-model-name",
            "halo-cad-base",
            "--tokenizer",
            str(base),
            "--tokenizer-mode",
            "hf",
            "--config-format",
            "hf",
            "--load-format",
            "hf",
            "--chat-template",
            str(template),
            "--generation-config",
            "vllm",
            "--max-model-len",
            "4096",
            "--max-num-seqs",
            "1",
            "--gpu-memory-utilization",
            "0.80",
            "--dtype",
            "bfloat16",
            "--enforce-eager",
            "--language-model-only",
            "--disable-log-stats",
            "--enable-lora",
            "--max-lora-rank",
            str(max(8, config["r"])),
            "--lora-modules",
            json.dumps({"name": MODEL_NAME, "path": adapter, "base_model_name": "halo-cad-base"}),
        ]
        env = {key: value for key, value in os.environ.items() if key != "HF_TOKEN"}
        self.process = subprocess.Popen(command, env=env, start_new_session=True)
        try:
            wait_for_model(VLLM_URL, MODEL_NAME, None, self.process)
            self.startup_seconds = time.monotonic() - started
            print(f"vLLM ready in {self.startup_seconds:.2f}s; chat template sha256={template_digest}", flush=True)
            subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
                check=True,
            )
        except BaseException:
            self.stop()
            raise

    @modal.exit()
    def stop(self):
        process = getattr(self, "process", None)
        if process is None:
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()

    @modal.method()
    def complete(self, spec, seed):
        from competition.cad.prompt import build_messages, extract_code  # noqa: PLC0415
        from competition.eval.cad_eval import DECODING, request_json  # noqa: PLC0415

        cold = self.requests == 0
        self.requests += 1
        started = time.monotonic()
        body = {
            **DECODING,
            "model": MODEL_NAME,
            "messages": build_messages({"spec": spec}),
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if seed is not None:
            body["seed"] = seed
        response = request_json(f"{VLLM_URL}/chat/completions", None, body, timeout=100)
        if response["model"] != MODEL_NAME:
            raise RuntimeError("vLLM returned a completion from an unexpected model.")
        reply = response["choices"][0]["message"]["content"] or ""
        return {
            "code": extract_code(reply),
            "timing": {
                "cold": cold,
                "model_startup_s": round(self.startup_seconds, 3) if cold else 0,
                "generation_s": round(time.monotonic() - started, 3),
                "completion_tokens": response["usage"]["completion_tokens"],
            },
        }


@app.function(image=cad_image, cpu=1, memory=4608, max_containers=1, timeout=80, retries=0, block_network=True)
def build_cad(code):
    sys.path.insert(0, str(CODE))
    from competition.cad.grade import _environment, _execute, _nobody, _runtime_paths  # noqa: PLC0415

    for line in Path(f"{CAD_RUNTIME}.env").read_text().splitlines():
        key, _, value = line.removeprefix("export ").partition("=")
        os.environ[key] = value

    outcome, brep = _execute(code, 60)
    if outcome != "ok":
        return {"error": outcome}
    uid, gid = _nobody()
    paths = _runtime_paths()
    exporter = CODE / "competition/demo/export_brep.py"
    command = [sys.executable, "-I", "-B", "-S", str(exporter), str(uid), str(gid), str(CODE), *paths]
    with tempfile.TemporaryFile() as output:
        try:
            process = subprocess.run(
                command,
                input=brep,
                stdout=output,
                stderr=subprocess.DEVNULL,
                env=_environment(paths),
                timeout=17,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"error": "timeout"}
        if process.returncode:
            return {"error": "export_failed"}
        output.seek(0)
        return json.load(output)


@app.function(image=gateway_image, secrets=[demo_secret], cpu=0.125, memory=256, max_containers=1, timeout=295)
@modal.asgi_app()
def gateway():
    from fastapi import FastAPI, Request  # noqa: PLC0415
    from fastapi.responses import JSONResponse  # noqa: PLC0415

    sys.path.insert(0, str(CODE))
    from competition.demo.protocol import MAX_BODY_BYTES, reserve_request, validate_request  # noqa: PLC0415

    web = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    expected = f"Bearer {os.environ['HALO_CAD_DEMO_KEY']}".encode()

    @web.post("/")
    async def generate(request: Request):
        supplied = request.headers.get("authorization", "").encode("utf-8")
        if not secrets.compare_digest(supplied, expected):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        try:
            body = bytearray()
            async for chunk in request.stream():
                if len(body) + len(chunk) > MAX_BODY_BYTES:
                    return JSONResponse({"error": "Request body is too large."}, status_code=413)
                body.extend(chunk)
            spec, seed = validate_request(json.loads(body))
        except (ValueError, RecursionError) as error:
            message = (
                "Send a valid JSON request."
                if isinstance(error, (json.JSONDecodeError, RecursionError))
                else str(error)
            )
            return JSONResponse({"error": message}, status_code=422)

        if not reserve_request(quota, datetime.now(UTC).date().isoformat()):
            return JSONResponse(
                {"error": "The daily request limit has been reached. Try again after midnight UTC."}, 429
            )

        try:
            result = await Model().complete.remote.aio(spec, seed)
            if result["code"] is None:
                return {**result, "error": "no_code"}
            started = time.monotonic()
            artifacts = await build_cad.remote.aio(result["code"])
            result["timing"]["cad_s"] = round(time.monotonic() - started, 3)
            return {**result, **artifacts}
        except Exception as error:
            print(f"Demo service error: {type(error).__name__}", flush=True)
            return JSONResponse({"error": "The CAD service is temporarily unavailable. Please try again."}, 503)

    return web
