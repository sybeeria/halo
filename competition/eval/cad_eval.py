"""Sample an OpenAI-compatible vLLM server and score CAD replies."""

# ruff: noqa: T201

import argparse
import contextlib
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAD = ROOT / "competition/cad"
DECODING = {"temperature": 0.7, "top_p": 0.95, "top_k": 0, "max_tokens": 1536}
SERVER_READY_SECONDS = 30 * 60
REVISIONS = {
    "mistralai/Ministral-3-8B-Instruct-2512-BF16": "fb3313d27dd71163eb24636a1845883489b542f2",
}


def args_for_eval():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local checkpoint directory or Hub repo[@revision]")
    parser.add_argument(
        "--eval-data", required=True, help="Local JSONL or hf://datasets/org/repo@<40-character commit>/file.jsonl"
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, help="Output directory (default: a new temp directory named for the seed)")
    parser.add_argument("--n-samples", type=int, default=1)
    parser.add_argument("--base-model", help="Tokenizer or LoRA base directory, or Hub repo[@revision]")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("CAD_VLLM_BASE_URL"),
        help="Existing OpenAI endpoint (with /v1); otherwise start a local server",
    )
    parser.add_argument("--server-model", help="Model name registered at an existing endpoint; defaults to --model")
    args = parser.parse_args()
    if args.n_samples < 1:
        parser.error("--n-samples must be at least one")
    return args


def read_items(source):
    if source.startswith("hf://"):
        match = re.fullmatch(r"hf://datasets/([\w.-]+/[\w.-]+)@([0-9a-f]{40})/([\w./-]+\.jsonl)", source)
        if not match:
            raise ValueError("Hub eval files require hf://datasets/org/repo@<40-character commit>/file.jsonl")
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        repo, revision, filename = match.groups()
        if any(part in {"", ".", ".."} for part in filename.split("/")):
            raise ValueError(f"Invalid Hub eval filename: {filename}")
        source = hf_hub_download(
            repo, filename, repo_type="dataset", revision=revision, token=os.getenv("HF_TOKEN") or False
        )
    path = Path(source)
    if not path.is_file():
        raise ValueError(f"Expected a local JSONL or a commit-pinned Hub eval file: {source}")
    with path.open(encoding="utf-8") as stream:
        items = [json.loads(line) for line in stream if line.strip()]
    if not items:
        raise ValueError(f"No eval rows in {source}")
    seen = set()
    required = {"id", "family", "split", "spec", "reference_code", "params", "ref_stats"}
    for item in items:
        if required - item.keys():
            raise ValueError(f"CAD eval row missing keys: {sorted(required - item.keys())}")
        if item["id"] in seen:
            raise ValueError(f"Duplicate CAD eval item id: {item['id']}")
        seen.add(item["id"])
    return items


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", errors="backslashreplace") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def model_spec(value):
    path = Path(value)
    if path.is_dir():
        return str(path.resolve()), None
    hub_url = re.fullmatch(r"https://huggingface\.co/([^/@]+/[^/@]+?)(?:/tree/([^/]+))?/?", value)
    if hub_url:
        return hub_url[1], hub_url[2]
    model, separator, revision = value.partition("@")
    if separator and not revision:
        raise ValueError(f"Missing Hub revision in {value!r}")
    return model, revision or None


def local_digest(path):
    digest = hashlib.sha256()
    for file in sorted(path.rglob("*")):
        if not file.is_file() or ".git" in file.relative_to(path).parts:
            continue
        with file.open("rb") as stream:
            content = hashlib.file_digest(stream, "sha256").hexdigest()
        digest.update(json.dumps([file.relative_to(path).as_posix(), content]).encode() + b"\n")
    return digest.hexdigest()


def resolve_model(value):
    model, pin = model_spec(value)
    path = Path(model)
    if path.is_dir():
        return {"source": model, "revision_sha": None, "local_sha256": local_digest(path)}
    from huggingface_hub import HfApi  # noqa: PLC0415

    info = HfApi().model_info(model, revision=pin or REVISIONS.get(model), token=False)
    if not isinstance(info.sha, str) or not re.fullmatch(r"[0-9a-f]{40}", info.sha):
        raise ValueError(f"Hub did not return a commit SHA for {value!r}")
    return {"source": info.id or model, "revision_sha": info.sha}


def adapter_config(model, revision):
    path = Path(model)
    if path.is_dir():
        source = path / "adapter_config.json"
        return json.loads(source.read_text()) if source.is_file() else None
    from huggingface_hub import hf_hub_download  # noqa: PLC0415
    from huggingface_hub.errors import EntryNotFoundError  # noqa: PLC0415

    try:
        source = hf_hub_download(model, "adapter_config.json", revision=revision, token=False)
    except EntryNotFoundError:
        return None
    return json.loads(Path(source).read_text())


def write_chat_template(tokenizer, revision, path):
    local = Path(tokenizer)
    if not local.is_dir():
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        local = Path(
            snapshot_download(
                tokenizer,
                revision=revision,
                allow_patterns=["chat_template.jinja", "tokenizer_config.json"],
                token=False,
            )
        )
    source = local / "chat_template.jinja"
    template = (
        source.read_text(encoding="utf-8")
        if source.is_file()
        else json.loads((local / "tokenizer_config.json").read_text())["chat_template"]
    )
    if not isinstance(template, str) or not template:
        raise ValueError(f"Expected one nonempty chat template for {tokenizer}")
    encoded = template.encode("utf-8")
    path.write_bytes(encoded)
    return hashlib.sha256(encoded).hexdigest()


def launch_command(args):
    resolved = {}

    def resolve(value):
        if value not in resolved:
            resolved[value] = resolve_model(value)
        return resolved[value]

    model = resolve(args.model)
    adapter = adapter_config(model["source"], model["revision_sha"])
    if adapter:
        declared = adapter["base_model_name_or_path"]
        adapter_revision = adapter.get("revision")
        default_base = f"{declared}@{adapter_revision}" if adapter_revision else declared
        base = resolve(args.base_model or default_base)
        if base["source"] != model_spec(declared)[0]:
            raise ValueError(f"LoRA base {base['source']!r} does not match adapter base {declared!r}")
        tokenizer = base
    else:
        base = model
        tokenizer = resolve(args.base_model) if args.base_model else model

    template = args.out / "chat_template.jinja"
    digest = write_chat_template(tokenizer["source"], tokenizer["revision_sha"], template)
    nonce = secrets.token_hex(8)
    base_name = f"cad-model-{nonce}"
    name = f"cad-adapter-{nonce}" if adapter else base_name
    port = os.environ.get("CAD_VLLM_PORT")
    if port is None:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = str(listener.getsockname()[1])
    command = [
        "vllm",
        "serve",
        base["source"],
        "--host",
        "127.0.0.1",
        "--port",
        port,
        "--served-model-name",
        base_name,
        "--tokenizer",
        tokenizer["source"],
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
        "16",
        "--gpu-memory-utilization",
        "0.80",
        "--dtype",
        "bfloat16",
        "--seed",
        str(args.seed),
    ]
    if getattr(args, "tool_call_parser", None):
        command.extend(["--enable-auto-tool-choice", "--tool-call-parser", args.tool_call_parser])
    if tokenizer["revision_sha"]:
        command.extend(["--tokenizer-revision", tokenizer["revision_sha"]])
    if base["revision_sha"]:
        command.extend(["--revision", base["revision_sha"]])
    served_source = model["source"]
    if adapter:
        if model["revision_sha"]:
            from huggingface_hub import snapshot_download  # noqa: PLC0415

            served_source = snapshot_download(model["source"], revision=model["revision_sha"], token=False)
        command.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                "64",
                "--lora-modules",
                json.dumps({"name": name, "path": served_source, "base_model_name": base_name}),
            ]
        )
    identity = {
        "mode": "managed",
        "id": name,
        "model": model,
        "loaded_base": base,
        "tokenizer": tokenizer,
        "served_source": served_source,
        "chat_template_sha256": digest,
    }
    return command, f"http://127.0.0.1:{port}/v1", identity


def request_json(url, api_key, body=None, timeout=180):
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    if body is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(body).encode()
    request = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def listed_model(url, name, api_key):
    models = request_json(f"{url}/models", api_key, timeout=5)["data"]
    cards = [card for card in models if card["id"] == name]
    if len(cards) != 1:
        raise RuntimeError(f"Expected one model with id {name!r} at {url}: {models}")
    return cards[0]


def wait_for_model(url, name, api_key, process):
    deadline = time.monotonic() + SERVER_READY_SECONDS
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM exited with status {process.returncode}; see vllm.log")
        try:
            return listed_model(url, name, api_key)
        except (urllib.error.URLError, TimeoutError) as error:
            if isinstance(error, urllib.error.HTTPError) and error.code in {401, 403, 404}:
                raise
            time.sleep(1)
    raise TimeoutError(f"Server at {url} did not become ready within {SERVER_READY_SECONDS} seconds")


def external_identity(args, url, api_key):
    expected, pin = model_spec(args.model)
    name = args.server_model or expected
    card = listed_model(url, name, api_key)
    root = (card.get("root") or "").rstrip("/")
    served, revision = root or name, None
    snapshot = re.search(r"(?:^|/)models--([^/]+)--([^/]+)/snapshots/([0-9a-f]{40})$", served)
    pinned_root = re.fullmatch(r"([^@]+)@([0-9a-f]{40})", served)
    if snapshot:
        owner, repo, revision = snapshot.groups()
        if not expected.startswith("/"):
            served = f"{owner}/{repo}"
    elif pinned_root:
        served, revision = pinned_root.groups()
    if served != expected:
        raise RuntimeError(f"Endpoint id {name!r} reports {served!r}, expected {expected!r}")
    if pin:
        expected_sha = pin if re.fullmatch(r"[0-9a-f]{40}", pin) else resolve_model(args.model)["revision_sha"]
        if revision != expected_sha:
            raise RuntimeError(f"Endpoint id {name!r} did not report the required commit for {args.model!r}")
    return {
        "mode": "external",
        "id": name,
        "model": {"source": served, "revision_sha": revision},
        "model_card": card,
        "chat_template_sha256": None,
    }


@contextlib.contextmanager
def server(args):
    if args.base_url:
        url = args.base_url.rstrip("/")
        api_key = os.environ.get("CAD_VLLM_API_KEY")
        yield url, api_key, external_identity(args, url, api_key)
        return
    if args.server_model:
        raise ValueError("--server-model requires an external --base-url")
    if not shutil.which("vllm"):
        raise RuntimeError("vllm is required to start the server. Use the Halo vLLM image or set CAD_VLLM_BASE_URL.")
    command, url, identity = launch_command(args)
    print(shlex.join(command), flush=True)
    env = {
        **os.environ,
        "VLLM_SERVER_DEV_MODE": "0",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
    }
    with (args.out / "vllm.log").open("w") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            identity["model_card"] = wait_for_model(url, identity["id"], None, process)
            yield url, None, identity
        except BaseException:
            log.flush()
            lines = (args.out / "vllm.log").read_text(errors="replace").splitlines()
            print("\n".join(lines[-65:]), file=sys.stderr)
            raise
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def decode(items, messages_for, args, url, name, key, *, tools_for=None):
    def sample(task):
        item_id, messages, index, tools = task
        seed_material = json.dumps([args.seed, item_id, index], separators=(",", ":")).encode()
        seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:4], "big")
        payload = {
            "model": name,
            "messages": messages,
            **DECODING,
            "n": 1,
            "seed": seed,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        endpoint = f"{url}/chat/completions"
        try:
            response = request_json(endpoint, key, payload)
        except (OSError, HTTPException, ValueError):
            response = request_json(endpoint, key, payload)
        if response.get("model") != name:
            raise RuntimeError(f"Completion response model {response.get('model')!r} did not match {name!r}")
        choice = response["choices"][0]
        message = choice["message"]
        row = {"id": item_id, "reply": message.get("content") or ""}
        if tools:
            row["tool_calls"] = message.get("tool_calls") or []
        return row, choice["finish_reason"]

    requests = [
        (item["id"], messages_for(item), index, tools_for(item) if tools_for else None)
        for item in items
        for index in range(args.n_samples)
    ]
    with ThreadPoolExecutor(max_workers=16) as pool:
        responses = list(pool.map(sample, requests))
    return [row for row, _ in responses], Counter(reason for _, reason in responses)


def bootstrap_env():
    result = subprocess.run(
        ["bash", str(CAD / "bootstrap.sh")],
        cwd=ROOT,
        env={**os.environ, "CAD_BOOTSTRAP_PYTHON": sys.executable},
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    variables = {}
    for line in result.stdout.splitlines():
        line = line.strip().removeprefix("export ").strip()
        if not line.startswith(("CAD_PYTHONPATH=", "CAD_LD_LIBRARY_PATH=")):
            continue
        for assignment in shlex.split(line):
            key, _, value = assignment.partition("=")
            if key in {"CAD_PYTHONPATH", "CAD_LD_LIBRARY_PATH"}:
                variables[key] = value
    if set(variables) != {"CAD_PYTHONPATH", "CAD_LD_LIBRARY_PATH"}:
        raise RuntimeError(f"Missing CAD environment assignments from bootstrap: {result.stdout}")
    env = {**os.environ, **variables}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [variables["CAD_PYTHONPATH"], env.get("PYTHONPATH")]))
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, [variables["CAD_LD_LIBRARY_PATH"], env.get("LD_LIBRARY_PATH")])
    )
    return env


def grade(items_path, completions_path, grades_path, env):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "competition.cad.grade",
            "--items",
            str(items_path),
            "--completions",
            str(completions_path),
            "--out",
            str(grades_path),
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    return json.loads(grades_path.read_text())["results"]


def summarize(items, grades, samples):
    replies = defaultdict(list)
    for result in grades:
        replies[result["id"]].append(result)
    if set(replies) != {item["id"] for item in items} or any(len(group) != samples for group in replies.values()):
        raise ValueError("Grader results do not match the eval item ids and requested sample counts")

    def summarize_group(group):
        firsts = [replies[item["id"]][0] for item in group]
        all_results = [row for item in group for row in replies[item["id"]]]
        return {
            "items": len(group),
            "replies": len(all_results),
            "pass_at_1": sum(row["passed"] for row in firsts) / len(firsts),
            "mean_score": sum(row["score"] for row in all_results) / len(all_results),
            "error_classes": dict(
                Counter(row["error_class"] for row in all_results if not row["passed"] and row.get("error_class"))
            ),
        }

    def group_by(key):
        groups = defaultdict(list)
        for item in items:
            groups[item[key]].append(item)
        return {label: summarize_group(group) for label, group in sorted(groups.items())}

    return {**summarize_group(items), "by_family": group_by("family"), "by_split": group_by("split")}


def main():
    started = time.monotonic()
    args = args_for_eval()
    if args.out is None:
        temp_root = Path(tempfile.gettempdir()).resolve()
        if temp_root.is_relative_to(ROOT):
            temp_root = ROOT.parent
        args.out = Path(tempfile.mkdtemp(prefix=f"cad-eval-seed{args.seed}-", dir=temp_root))
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"CAD eval output: {args.out}", flush=True)
    sys.path.insert(0, str(ROOT))
    from competition.cad.prompt import build_messages, fenced  # noqa: PLC0415

    items = read_items(args.eval_data)
    os.environ.pop("HF_TOKEN", None)
    items_path = args.out / "items.jsonl"
    completions_path = args.out / "completions.jsonl"
    grades_path = args.out / "grades.json"
    write_jsonl(items_path, items)
    bootstrap_start = time.monotonic()
    env = bootstrap_env()
    bootstrap_seconds = time.monotonic() - bootstrap_start
    item = items[0]
    with tempfile.TemporaryDirectory(prefix="sandbox-check-", dir=args.out) as directory:
        check_dir = Path(directory)
        check_items = check_dir / "items.jsonl"
        check_replies = check_dir / "completions.jsonl"
        write_jsonl(check_items, [item])
        write_jsonl(check_replies, [{"id": item["id"], "reply": fenced(item["reference_code"])}])
        [self_check] = grade(check_items, check_replies, check_dir / "grades.json", env)
    if not self_check["passed"]:
        raise RuntimeError(f"CAD sandbox self-check failed for {item['id']}: {self_check['error_class']}")
    print(f"CAD sandbox self-check passed for {item['id']}", flush=True)
    startup = time.monotonic()
    with server(args) as (url, key, identity):
        generation = time.monotonic()
        completions, finish_reasons = decode(items, build_messages, args, url, identity["id"], key)
        decode_seconds = time.monotonic() - generation
    write_jsonl(completions_path, completions)
    grading = time.monotonic()
    grades = grade(items_path, completions_path, grades_path, env)
    grading_seconds = time.monotonic() - grading

    report = {
        "model": args.model,
        "base_model": args.base_model,
        "served": identity,
        "seed": args.seed,
        "eval_data": args.eval_data,
        "items_sha256": hashlib.sha256(items_path.read_bytes()).hexdigest(),
        "samples_per_item": args.n_samples,
        "decoding": {**DECODING, "enable_thinking": False, "chat_template_sha256": identity["chat_template_sha256"]},
        "finish_reasons": dict(finish_reasons),
        "wall_seconds": {
            "bootstrap": bootstrap_seconds,
            "startup": generation - startup,
            "generation": decode_seconds,
            "grading": grading_seconds,
            "total": time.monotonic() - started,
        },
        "outputs_per_minute": 60 * len(completions) / decode_seconds,
        "grading": "cad",
        "sandbox_self_check": self_check,
        **summarize(items, grades, args.n_samples),
    }
    report_path = args.out / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
