"""Private, resumable CAD evaluation. This app has no public endpoints."""

# ruff: noqa: T201
import json
import os
import subprocess
import sys
import tempfile
import time
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import modal

from competition.venue.cad_app import CACHE, CODE, TRAIN_IMAGE, resources, serve_image
from competition.venue.cad_worker import Rebuilder, inspection_image

app = modal.App("halo-cad-private-study")
cpu_image = inspection_image(
    modal.Image.from_registry(TRAIN_IMAGE)
    .entrypoint([])
    .env({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"})
)
cpu = {"image": cpu_image, "cpu": 1, "memory": 4608, "block_network": True, "retries": 0, "scaledown_window": 5}
Editor = app.cls(**cpu, timeout=95, max_containers=1)(Rebuilder)


@app.function(**cpu, timeout=1800, max_containers=20)
def inspect_codes(codes):
    sys.path.insert(0, str(CODE))
    from competition.demo.build import runtime  # noqa: PLC0415

    with runtime() as build:
        return [build(code) for code in codes]


@app.function(**cpu, timeout=1800, max_containers=20)
def compare_codes(pairs):
    sys.path.insert(0, str(CODE))
    from competition.cad.grade import grade_many  # noqa: PLC0415

    for line in Path("/opt/halo-cad.env").read_text().splitlines():
        key, _, value = line.removeprefix("export ").partition("=")
        os.environ[key] = value
    return grade_many(pairs, workers=1)


gpu = {**resources, "timeout": 4200}
gpu.pop("retries")  # Modal streams do not accept this option, even when set to zero.


@app.function(image=serve_image, **gpu)
def sample(model, base, batches):
    sys.path.insert(0, str(CODE))
    from competition.eval.cad_eval import DECODING, decode, server  # noqa: PLC0415

    subprocess.run(["df", "-h", str(CACHE), "/tmp"], check=True)
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True)
    print(gpu, flush=True)
    if "H200" not in gpu or len(gpu.splitlines()) != 1:
        raise RuntimeError("Expected a single H200")
    with tempfile.TemporaryDirectory() as root:
        args = SimpleNamespace(
            model=model, base_model=base, base_url=None, server_model=None, out=Path(root), seed=1, n_samples=1
        )
        with server(args) as (url, key, identity):
            for seed, requests in batches:
                args.seed = seed
                for _, rows in groupby(requests, lambda row: row["n"]):
                    group = list(rows)
                    args.n_samples = group[0]["n"]
                    for start in range(0, len(group), 20):
                        chunk = group[start : start + 20]
                        begin = time.monotonic()
                        replies, stops = decode(chunk, lambda r: r["messages"], args, url, identity["id"], key)
                        seconds = round(time.monotonic() - begin, 2)
                        print(seed, start, len(replies), dict(stops), seconds, flush=True)
                        yield {
                            "seed": seed,
                            "replies": replies,
                            "finish": dict(stops),
                            "decode_s": seconds,
                            "gpu": gpu.strip(),
                            "decoding": DECODING,
                            "template_sha256": identity["chat_template_sha256"],
                            "model": identity["model"],
                            "base": identity["loaded_base"],
                        }


def run_samples(path, model, batches):
    from competition.eval.study import BASE, MODELS, canonical, digest, flatten, write_once  # noqa: PLC0415

    path.mkdir(parents=True, exist_ok=True)
    pending = []
    for seed, requests in batches:
        write_once(
            path / f"{seed}-input.json", {"model": MODELS[model], "requests_sha256": digest(canonical(requests))}
        )
        if not (path / f"{seed}.json").exists() and requests:
            pending.append((seed, requests))
    if pending:
        current = {seed: [] for seed, _ in pending}
        counts = {seed: len(flatten(requests)) for seed, requests in pending}
        for chunk in sample.remote_gen(MODELS[model], BASE if model == "b1" else None, pending):
            seed = chunk["seed"]
            current[seed].append(chunk)
            if sum(len(part["replies"]) for part in current[seed]) == counts[seed]:
                write_once(path / f"{seed}.json", current[seed])
                print(f"Recorded {path.name} seed {seed}", flush=True)
    return {
        seed: [row for chunk in json.loads((path / f"{seed}.json").read_bytes()) for row in chunk["replies"]]
        if requests
        else []
        for seed, requests in batches
    }


def mapped(handle, items, width=40):
    batches = [items[i : i + width] for i in range(0, len(items), width)]
    if not batches:
        return []
    return [output for chunk in handle.map(batches, order_outputs=True) for output in chunk]


def inspect_distinct(codes):
    unique = list(dict.fromkeys(codes))
    outputs = dict(zip(unique, mapped(inspect_codes, unique), strict=True))
    return [outputs[code] for code in codes]


def score(selected, refs):
    from competition.eval.study import canonical, digest  # noqa: PLC0415

    keys, pairs = [], []
    for ident in refs:
        for label, entry in selected[ident].items():
            keys.append((ident, label))
            pairs.append((entry["reply"], refs[ident]))
    unique = {digest(canonical(pair)): pair for pair in pairs}
    labels = dict(zip(unique, mapped(compare_codes, list(unique.values()), 25), strict=True))
    scored = {ident: {} for ident in refs}
    for (ident, label), pair in zip(keys, pairs, strict=True):
        scored[ident][label] = labels[digest(canonical(pair))]
    return scored


def catalog(originals, repairs):
    records = {ident: {str(i): row for i, row in enumerate(entries)} for ident, entries in originals.items()}
    for key, entry in repairs.items():
        ident, _ = key.rsplit(":repair:", 1)
        records[ident][key] = entry[0]
    return records


def inspect_batch(path, requests, responses):
    from competition.eval.study import assess, canonical, digest, write_once  # noqa: PLC0415

    proof = digest(canonical([requests, responses]))
    if not path.exists():
        write_once(path, {"input": proof, "records": assess(requests, responses, inspect_distinct)})
    saved = json.loads(path.read_bytes())
    if saved["input"] != proof:
        raise ValueError("Inspection inputs changed")
    return saved["records"]


@app.local_entrypoint()
def main(data: str, output: str, stage: str = "all", model: str = "both"):
    from competition.eval.study import (  # noqa: PLC0415
        MODELS,
        SEEDS,
        canonical,
        corrections,
        digest,
        initial,
        prompts,
        references,
        select,
        write_once,
    )

    items = prompts(Path(data))
    tasks = initial(items)
    if stage not in ("decode", "measure", "repair", "select", "all") or model not in (*MODELS, "both"):
        raise ValueError("Use stage decode, measure, repair, select or all and model b1, base or both.")
    for name in MODELS if model == "both" else (model,):
        root = Path(output) / name
        batches = [(s, tasks) for s in SEEDS]
        replies = run_samples(root / "first", name, batches)
        if stage == "decode":
            continue
        originals = {s: inspect_batch(root / f"original-{s}.json", tasks, replies[s]) for s in SEEDS}
        pending = [(s, corrections(items, originals[s])) for s in SEEDS]
        print(name, "repair counts", [len(rows) for _, rows in pending], flush=True)
        if stage == "measure":
            continue
        revisions = run_samples(root / "repairs", name, pending)
        if stage == "repair":
            continue
        for seed, requests in pending:
            fixes = inspect_batch(root / f"repair-{seed}.json", requests, revisions[seed])
            selection = select(items, originals[seed], fixes)
            write_once(root / f"selection-{seed}.json", selection)
            signature = digest(canonical(selection))
            print(name, seed, "selection SHA-256", signature, flush=True)
            grades = root / f"grades-{seed}.json"
            if stage == "all" and not grades.exists():
                records = catalog(originals[seed], fixes)
                scores = score(records, references(Path(data), items))
                write_once(grades, {"selection": signature, "scores": scores})
