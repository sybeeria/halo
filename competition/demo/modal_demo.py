"""Authenticated, scale-to-zero inference and sandboxed CAD for the demo.

Deploy with the pinned public Hub snapshots or set CAD_DEMO_SOURCE=volume
to use the read-only training cache. Only the gateway needs the halo-cad-demo secret.
"""

# ruff: noqa: T201

import contextlib
import hashlib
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
BASE_PATH = CACHE / "hub" / f"models--{BASE.replace('/', '--')}" / "snapshots" / BASE_REVISION
ADAPTER = "sybeeria/halo-cad-ministral3-8b-lora"
ADAPTER_REVISION = "1f0f0c54ced318eb021be5c35f878bbd27689a1f"
ADAPTER_SHA256 = "1e8b7eac3f7fb3d5abf83a512f4a7261681269373aa5d24a8a7064b25ddf1002"
VOLUME_ADAPTER = CACHE / "cad-runs/hub-4dda596506/checkpoints/cad-sft-ministral3-8b-lora-v3b/checkpoint-1267"
HUB_ADAPTER = CACHE / "adapter" / ADAPTER_REVISION
MODEL_SOURCE = os.getenv("CAD_DEMO_SOURCE", "hub")
GPU = "A100-40GB"
IDLE_SECONDS = 120
MODEL_NAME = "halo-cad-lora"
VLLM_URL = "http://127.0.0.1:8765/v1"
CODE = Path("/code")
CAD_RUNTIME = "/opt/halo-cad"

app = modal.App(APP_NAME)
demo_secret = modal.Secret.from_name(APP_NAME, required_keys=["HALO_CAD_DEMO_KEY"])
quota = modal.Dict.from_name(f"{APP_NAME}-quota", create_if_missing=True)


def cache_public_models():
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    snapshot_download(
        ADAPTER,
        revision=ADAPTER_REVISION,
        token=False,
        local_dir=HUB_ADAPTER,
        allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
    )
    snapshot_download(BASE, revision=BASE_REVISION, token=False, local_dir=BASE_PATH)


def verify_adapter(path):
    with (path / "adapter_model.safetensors").open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    if digest != ADAPTER_SHA256:
        raise RuntimeError(
            f"Adapter SHA-256 {digest} differs from the pinned release. Restore {ADAPTER}@{ADAPTER_REVISION}."
        )


cpu_image = modal.Image.debian_slim(python_version="3.12")
worker_image = cpu_image
gateway_image = cpu_image.pip_install("fastapi==0.115.14")
ui_image = cpu_image.pip_install("gradio==6.15.1").env({"GRADIO_ANALYTICS_ENABLED": "False"})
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
            "CAD_DEMO_SOURCE": MODEL_SOURCE,
            "HF_HOME": "/tmp/halo-demo-hf",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "VLLM_SERVER_DEV_MODE": "0",
            "VLLM_NO_USAGE_STATS": "1",
            "DO_NOT_TRACK": "1",
        }
    )
)
if MODEL_SOURCE == "volume":
    volume = modal.Volume.from_name("halo-hf-cache", version=2).with_mount_options(read_only=True)
    model_volumes = {str(CACHE): volume}
    adapter_path = VOLUME_ADAPTER
elif MODEL_SOURCE == "hub":
    # Download once at image build time, outside the cold request timeout.
    gpu_image = gpu_image.run_function(cache_public_models)
    model_volumes = {}
    adapter_path = HUB_ADAPTER
else:
    raise ValueError("Set CAD_DEMO_SOURCE to hub or volume.")

if modal.is_local():
    ROOT = Path(__file__).resolve().parents[2]
    protocol_path = "competition/demo/protocol.py"
    worker_image = cpu_image.add_local_file(ROOT / protocol_path, str(CODE / protocol_path))
    gateway_image = gateway_image.add_local_file(ROOT / protocol_path, str(CODE / protocol_path))
    ui_image = ui_image.pip_install_from_requirements(ROOT / "competition/demo/space/requirements.txt")
    for path in (protocol_path, "competition/demo/space/app.py", "competition/demo/space/examples.py"):
        ui_image = ui_image.add_local_file(ROOT / path, str(CODE / path))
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
    volumes=model_volumes,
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
        sys.path.insert(0, str(CODE))
        from competition.eval.cad_eval import wait_for_model, write_chat_template  # noqa: PLC0415

        started = time.monotonic()
        self.requests = 0
        base = BASE_PATH
        if not (base / "model.safetensors.index.json").is_file():
            raise RuntimeError(f"Restore the pinned base snapshot {BASE}@{BASE_REVISION}.")
        verify_adapter(adapter_path)
        print(f"Verified {MODEL_SOURCE} adapter sha256={ADAPTER_SHA256}", flush=True)

        template = Path("/tmp/halo-demo-chat-template.jinja")
        template_digest = write_chat_template(base, None, template)
        config = json.loads((adapter_path / "adapter_config.json").read_text())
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
            json.dumps({"name": MODEL_NAME, "path": str(adapter_path), "base_model_name": "halo-cad-base"}),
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
        # Training programs are at most 270 tokens; the cap keeps a runaway reply inside the request timeout.
        body = {
            **DECODING,
            "max_tokens": 1024,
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


# One container with Modal's default of one input at a time owns all quota writes
# and serializes GPU plus CAD work across the scripted endpoint and Gradio.
@app.function(image=worker_image, cpu=0.125, memory=256, max_containers=1, timeout=290, retries=0)
def generate_part(payload):
    sys.path.insert(0, str(CODE))
    from competition.demo.protocol import reserve_request, unused_dimensions, validate_request  # noqa: PLC0415

    try:
        spec, seed = validate_request(payload)
    except ValueError as error:
        return 422, {"error": str(error)}

    if not reserve_request(quota, datetime.now(UTC).date().isoformat()):
        return 429, {"error": "Daily limit reached. Watch the recorded example or try again after midnight UTC."}
    result = Model().complete.remote(spec, seed)
    if result["code"] is None:
        return 200, {**result, "error": "no_code"}
    started = time.monotonic()
    artifacts = build_cad.remote(result["code"])
    result["timing"]["cad_s"] = round(time.monotonic() - started, 3)
    if "error" not in artifacts:
        result["unused_dimensions"] = unused_dimensions(result["code"])
    return 200, {**result, **artifacts}


async def run_part(payload):
    try:
        return await generate_part.remote.aio(payload)
    except Exception as error:
        print(f"Demo service error: {type(error).__name__}", flush=True)
        return 503, {"error": "The CAD service is temporarily unavailable. Please try again."}


@app.function(image=gateway_image, secrets=[demo_secret], cpu=0.125, memory=256, max_containers=1, timeout=295)
@modal.asgi_app()
def gateway():
    from fastapi import FastAPI, Request  # noqa: PLC0415
    from fastapi.responses import JSONResponse  # noqa: PLC0415

    sys.path.insert(0, str(CODE))
    from competition.demo.protocol import MAX_BODY_BYTES  # noqa: PLC0415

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
            payload = json.loads(body)
        except (ValueError, RecursionError):
            return JSONResponse({"error": "Send a valid JSON request."}, status_code=422)

        status, result = await run_part(payload)
        return JSONResponse(result, status_code=status)

    return web


@app.function(image=ui_image, cpu=0.25, memory=768, max_containers=1, timeout=295)
@modal.concurrent(max_inputs=16)
@modal.asgi_app()
def ui():
    import gradio as gr  # noqa: PLC0415
    from fastapi import FastAPI  # noqa: PLC0415

    sys.path.insert(0, str(CODE))
    from competition.demo.protocol import MAX_BODY_BYTES  # noqa: PLC0415
    from competition.demo.space.app import create_demo  # noqa: PLC0415

    async def request_part(spec, seed):
        _, result = await run_part({"spec": spec, "seed": seed})
        return result

    web = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    # Gradio uses separate HTTP requests for queue events, file downloads and assets.
    # Generation is serialized by the Gradio queue and the shared Modal worker.
    return gr.mount_gradio_app(
        web,
        create_demo(request_part),
        path="/",
        show_error=False,
        ssr_mode=False,
        footer_links=[],
        enable_monitoring=False,
        max_file_size=MAX_BODY_BYTES,
        mcp_server=False,
    )
