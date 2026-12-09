"""Generate GSM8K training replies from the pinned, unmodified base model."""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

from competition.sft.render import DISTILLED_ROWS, GENERAL_SYSTEM, GSM8K, GSM8K_REVISION

BATCH_SIZE = 32
DECODING = {"temperature": 0.7, "top_p": 0.95, "max_tokens": 1024}


def generate(args):
    from huggingface_hub import hf_hub_download  # noqa: PLC0415
    from pyarrow.parquet import read_table  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
    from cad_eval import REVISIONS, request_json, server  # noqa: PLC0415
    from general_screen import final_number  # noqa: PLC0415

    args.model = args.base_model = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
    args.model = args.base_model = f"{args.model}@{REVISIONS[args.model]}"
    args.base_url = args.server_model = None
    train_path = hf_hub_download(
        GSM8K, "main/train-00000-of-00001.parquet", repo_type="dataset", revision=GSM8K_REVISION, token=False
    )
    source = read_table(train_path).to_pylist()
    if len(source) != 7473:
        raise ValueError("Pinned GSM8K train split has an unexpected row count")

    selected, seen = [], set()
    attempted = 0
    sample_outcomes = Counter()
    accepted_on = Counter()
    order = list(range(len(source)))
    random.Random(args.seed).shuffle(order)
    candidates = iter(order)

    with server(args) as (url, key, identity):

        def sample(task):
            index, messages, gold, attempt = task
            seed_bytes = f"{args.seed}:gsm8k-train:{index}:{attempt}".encode()
            seed = int.from_bytes(hashlib.sha256(seed_bytes).digest()[:4], "big")
            response = request_json(
                f"{url}/chat/completions",
                key,
                {
                    "model": identity["id"],
                    "messages": messages,
                    **DECODING,
                    "seed": seed,
                    "n": 1,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            if response.get("model") != identity["id"]:
                raise RuntimeError("Distillation response came from an unexpected model")
            choice = response["choices"][0]
            reply = choice["message"]["content"] or ""
            if choice["finish_reason"] != "stop":
                return choice["finish_reason"], reply
            actual = final_number(reply)
            if actual is None:
                return "unparsed", reply
            return ("correct" if actual == gold else "incorrect"), reply

        with ThreadPoolExecutor(max_workers=16) as pool:
            while len(selected) < DISTILLED_ROWS:
                batch = []
                for index in candidates:
                    row = source[index]
                    question_key = " ".join(row["question"].casefold().split())
                    if question_key in seen:
                        continue
                    seen.add(question_key)
                    gold = final_number(row["answer"].rsplit("####", 1)[1])
                    if gold is None:
                        raise ValueError(f"No gold number in GSM8K train row {index}")
                    messages = [GENERAL_SYSTEM, {"role": "user", "content": row["question"]}]
                    batch.append((index, messages, gold))
                    if len(batch) == min(BATCH_SIZE, DISTILLED_ROWS - len(selected)):
                        break
                if not batch:
                    raise RuntimeError("GSM8K train questions exhausted before reaching the selection target")
                attempted += len(batch)
                accepted = {}
                pending = batch
                for attempt in (1, 2):
                    tasks = [(*row, attempt) for row in pending]
                    retry = []
                    for row, (outcome, reply) in zip(pending, pool.map(sample, tasks), strict=True):
                        sample_outcomes[outcome] += 1
                        if outcome == "correct":
                            index, messages, gold = row
                            accepted[index] = {
                                "source_index": index,
                                "gold": str(gold),
                                "attempt": attempt,
                                "messages": [*messages, {"role": "assistant", "content": reply}],
                            }
                            accepted_on[attempt] += 1
                        else:
                            retry.append(row)
                    pending = retry
                selected.extend(accepted[index] for index, _, _ in batch if index in accepted)
                if attempted // 100 != (attempted - len(batch)) // 100:
                    print(f"Distillation: {len(selected)} retained from {attempted} questions", flush=True)  # noqa: T201

    replies = [row["messages"][-1]["content"] for row in selected]
    return {
        "source": GSM8K,
        "revision": GSM8K_REVISION,
        "split": "main/train",
        "source_sha256": hashlib.sha256(Path(train_path).read_bytes()).hexdigest(),
        "model": args.model,
        "served": identity,
        "seed": args.seed,
        "decoding": DECODING,
        "attempted_questions": attempted,
        "accepted_questions": len(selected),
        "question_acceptance_rate": len(selected) / attempted,
        "sample_outcomes": dict(sample_outcomes),
        "accepted_on_attempt": dict(accepted_on),
        "reply_median_words": median(len(reply.split()) for reply in replies),
        "reply_annotations": sum("<<" in reply and ">>" in reply for reply in replies),
        "rows": selected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    receipt = generate(args)
    (args.out / "distill.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
