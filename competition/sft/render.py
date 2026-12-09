"""Render deterministic CAD and general-skills SFT training files."""

import argparse
import hashlib
import json
import random
from itertools import islice
from pathlib import Path

from competition.cad.prompt import sft_messages

ULTRACHAT = "HuggingFaceH4/ultrachat_200k"
ULTRACHAT_REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
ULTRACHAT_SPLIT = "train_sft"
GENERAL_ROWS = 664
GENERAL_SYSTEM = {"role": "system", "content": "You are a helpful assistant."}
PILOT_SEED = 42
GSM8K = "openai/gsm8k"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
MATH_ROWS = 600
GOLD_MATH_DATASET = (
    "hf://datasets/sybeeria/halo-cad-sft@e9de33ddbda53c65c66a5150859fed798c8c3dec"
    "/ablation-mix1/train_messages.jsonl"
)
DISTILLED_ROWS = 1000
TOOL_ROWS = {"single_call": 800, "multi_call": 150, "no_call": 16}


def render(source, output, recipe, *, distilled=b"", allow_gold_math=False):
    uses_tools = recipe.get("tools_field") == "tools"
    if allow_gold_math and recipe["dataset"] != GOLD_MATH_DATASET:
        raise ValueError("--allow-gold-math is only available for the Mix 1 and Mix 2 ablations")
    if uses_tools and not distilled and not allow_gold_math:
        raise ValueError("This recipe requires a GSM8K distillation receipt (--distill-data)")

    from datasets import load_dataset  # noqa: PLC0415
    from huggingface_hub import hf_hub_download  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo.data.pipeline.text_rows import tokenize_training_row  # noqa: PLC0415
    from halo.data.turn_markers import resolve_eos_token_ids  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(
        recipe["model_name_or_path"], revision=recipe["model_revision"], token=False
    )

    render_kwargs = {"conversation_field": recipe["conversation_field"], "tools_field": recipe.get("tools_field")}
    eos_ids = resolve_eos_token_ids(tokenizer)

    def token_count(row):
        encoded = tokenize_training_row(row, tokenizer, eos_ids, **render_kwargs)
        return len(encoded["input_ids"])

    cad_rows = [{"messages": sft_messages(json.loads(line))} for line in source.splitlines() if line.strip()]
    cad_max = max(token_count(row) for row in cad_rows)
    limit = recipe["max_length"]
    if cad_max > limit:
        raise ValueError(f"CAD row is {cad_max} tokens, exceeding the {limit}-token limit")

    general = load_dataset(ULTRACHAT, revision=ULTRACHAT_REVISION, split=ULTRACHAT_SPLIT, token=False)
    if len(general) != 207865:
        raise ValueError("Pinned UltraChat split has an unexpected row count")
    candidates = random.Random(PILOT_SEED).sample(range(len(general)), len(general))
    # The pilot's implicit Ministral prompt contained the date. Freeze it only during selection.
    template = tokenizer.chat_template
    date_expression = 'strftime_now("%Y-%m-%d")'
    if date_expression not in template:
        raise ValueError("Expected the pinned Ministral template's date expression")
    tokenizer.chat_template = template.replace(date_expression, '"2026-12-09"')
    indices = []
    try:
        for index in candidates:
            if token_count({"messages": general[index]["messages"]}) <= limit:
                indices.append(index)
                if len(indices) == GENERAL_ROWS:
                    break
    finally:
        tokenizer.chat_template = template
    if len(indices) != GENERAL_ROWS:
        raise ValueError(f"Expected {GENERAL_ROWS} UltraChat rows, got {len(indices)}")

    selected, general_max = [], 0
    for index in indices:
        messages = general[index]["messages"]
        if any(message["role"] == "system" for message in messages):
            raise ValueError(f"Unexpected UltraChat system turn in row {index}")
        row = {"messages": [GENERAL_SYSTEM, *messages]}
        tokens = token_count(row)
        if tokens > limit:
            raise ValueError(f"UltraChat row {index} is {tokens} tokens with its explicit system prompt")
        general_max = max(general_max, tokens)
        selected.append(row)

    mix = {}
    if uses_tools:
        if distilled:
            receipt = json.loads(distilled)["receipt"]
            expected = {
                "source": GSM8K,
                "revision": GSM8K_REVISION,
                "split": "main/train",
                "model": f"{recipe['model_name_or_path']}@{recipe['model_revision']}",
                "accepted_questions": DISTILLED_ROWS,
            }
            if any(receipt[key] != value for key, value in expected.items()):
                raise ValueError("Distilled math receipt does not match the pinned SFT recipe")
            math_indices = [row["source_index"] for row in receipt["rows"]]
            math_rows = [{"messages": row["messages"]} for row in receipt["rows"]]
            if len(math_indices) != DISTILLED_ROWS or len(set(math_indices)) != DISTILLED_ROWS:
                raise ValueError(f"Expected {DISTILLED_ROWS} distinct distilled GSM8K rows")
        else:
            math_path = hf_hub_download(
                GSM8K,
                "main/train-00000-of-00001.parquet",
                repo_type="dataset",
                revision=GSM8K_REVISION,
                token=False,
            )
            math = load_dataset("parquet", data_files=math_path, split="train")
            if len(math) != 7473:
                raise ValueError("Pinned GSM8K main train split has an unexpected row count")
            math_indices = random.Random(PILOT_SEED).sample(range(len(math)), MATH_ROWS)
            math_rows = [
                {
                    "messages": [
                        GENERAL_SYSTEM,
                        {"role": "user", "content": math[index]["question"]},
                        {"role": "assistant", "content": math[index]["answer"]},
                    ]
                }
                for index in math_indices
            ]
        math_max = max(map(token_count, math_rows))
        if math_max > limit:
            raise ValueError(f"GSM8K row is {math_max} tokens, exceeding the {limit}-token limit")
        tools, tool_indices, tool_max = select_tools(token_count, limit)
        selected.extend(math_rows)
        general_max = max(general_max, math_max, tool_max)
        mix = {
            "ultrachat_rows": GENERAL_ROWS,
            "math_rows": len(math_rows),
            "math_indices": math_indices,
            "math_max_tokens": math_max,
            "tool_rows": {kind: len(indices) for kind, indices in tool_indices.items()},
            "tool_indices": tool_indices,
            "tool_max_tokens": tool_max,
        }

    if distilled:
        if not mix:
            raise ValueError("Distilled math requires the CAD and general-skills mix")
        mix["distill_sha256"] = hashlib.sha256(distilled).hexdigest()

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = [*cad_rows, *selected]
    if mix:
        # The JSONL loader infers columns from its first chunk. Give it the tool schemas before nulls.
        rows = [*tools, *({"tools": None, **row} for row in rows)]
    with output.open("wb") as stream:
        for row in rows:
            stream.write((json.dumps(row, sort_keys=True) + "\n").encode("utf-8"))
    if mix:
        mix["tool_call_proof"] = prove_tool_labels(output, tokenizer, recipe, eos_ids)
    sha = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix + ".sha256").write_text(f"{sha}  {output.name}\n", encoding="utf-8")
    return {
        "rows": len(rows),
        "cad_rows": len(cad_rows),
        "cad_sha256": hashlib.sha256(source).hexdigest(),
        "cad_max_tokens": cad_max,
        "general_rows": len(rows) - len(cad_rows),
        "general_max_tokens": general_max,
        "general_indices": indices,
        "sha256": sha,
        **mix,
    }


def select_tools(token_count, limit):
    from competition.sft import toolace  # noqa: PLC0415

    source = toolace.load_rows()
    if len(source) != 11300:
        raise ValueError("Pinned ToolACE file has an unexpected row count")
    groups = {kind: [] for kind in TOOL_ROWS}
    indices = {kind: [] for kind in TOOL_ROWS}
    seen = set()
    tool_max = 0
    for index in random.Random(PILOT_SEED).sample(range(len(source)), len(source)):
        converted = toolace.convert(source[index], GENERAL_SYSTEM)
        if converted is None:
            continue
        kind, row = converted
        question = " ".join(row["messages"][1]["content"].casefold().split())
        if len(groups[kind]) == TOOL_ROWS[kind] or question in seen:
            continue
        tokens = token_count(row)
        if tokens > limit:
            continue
        tool_max = max(tool_max, tokens)
        groups[kind].append(row)
        indices[kind].append(index)
        seen.add(question)
        if all(len(groups[category]) == count for category, count in TOOL_ROWS.items()):
            return [row for group in groups.values() for row in group], indices, tool_max
    raise ValueError(f"Could not fill ToolACE quotas: { {kind: len(rows) for kind, rows in groups.items()} }")


def prove_tool_labels(output, tokenizer, recipe, eos_ids):
    from datasets import load_dataset  # noqa: PLC0415

    from halo.data.collators.padded import DataCollatorForCompletionOnlyLM  # noqa: PLC0415
    from halo.data.pipeline.text_rows import render_row_conversation, tokenize_training_row  # noqa: PLC0415

    render_kwargs = {"conversation_field": recipe["conversation_field"], "tools_field": recipe["tools_field"]}
    with output.open(encoding="utf-8") as stream:
        tools = [json.loads(line) for line in islice(stream, sum(TOOL_ROWS.values()))]
    loaded = load_dataset("json", data_files=str(output), split="train")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    collator = DataCollatorForCompletionOnlyLM(
        recipe["assistant_message_template"],
        tokenizer=tokenizer,
        eos_token_ids=eos_ids,
    )
    proof = {}
    # Check the actual JSONL loader and labels, including both calls in a parallel turn.
    offsets = (0, TOOL_ROWS["single_call"], TOOL_ROWS["single_call"] + TOOL_ROWS["multi_call"])
    for (kind, count), start in zip(TOOL_ROWS.items(), offsets, strict=True):
        example = min(range(start, start + count), key=lambda i: len(json.dumps(tools[i])))
        for index in range(start, start + count):
            original = tools[index]
            row = loaded[index]
            text = render_row_conversation(row, tokenizer, **render_kwargs)
            if text != render_row_conversation(original, tokenizer, **render_kwargs):
                raise ValueError(f"JSONL round trip changed a ToolACE tool schema or message at row {index}")
            if index != example:
                continue
            encoded = tokenize_training_row(row, tokenizer, eos_ids, **render_kwargs)
            batch = collator([encoded])
            ids = batch["input_ids"][0].tolist()
            labels = batch["labels"][0].tolist()
            marker_id = tokenizer.convert_tokens_to_ids(recipe["assistant_message_template"])
            marker_position = ids.index(marker_id)
            if labels != [-100] * marker_position + ids[marker_position:]:
                supervised = [i for i, label in enumerate(labels) if label != -100]
                raise ValueError(
                    f"Unexpected completion labels for {kind}: expected positions "
                    f"{marker_position} to {len(ids) - 1}, got {supervised}"
                )
            assistant_start = marker_position + 1
            assistant = tokenizer.decode(ids[assistant_start:], skip_special_tokens=False)
            prefix_id = tokenizer.convert_tokens_to_ids("[TOOL_CALLS]")
            args_id = tokenizer.convert_tokens_to_ids("[ARGS]")
            calls = len(original["messages"][-1].get("tool_calls", []))
            if labels.count(prefix_id) != calls or labels.count(args_id) != calls:
                raise ValueError(f"Expected {calls} supervised tool-call prefixes and argument markers for {kind}")
            proof[kind] = {
                "row": index,
                "rendered": text,
                "assistant_decoded": assistant,
                "masked_prompt_count": marker_position,
                "completion_marker_id": marker_id,
                "assistant_ids": ids[assistant_start:],
                "assistant_labels": labels[assistant_start:],
                "tool_calls_token_id": prefix_id,
                "args_token_id": args_id,
            }
    return proof


def main():
    import yaml  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("competition/configs/cad-sft-ministral3-8b-lora-v3b.yaml"))
    parser.add_argument("--distill-data", type=Path)
    parser.add_argument("--allow-gold-math", action="store_true", help="Use gold GSM8K for the Mix 1 and Mix 2 ablations")
    args = parser.parse_args()
    print(  # noqa: T201
        json.dumps(
            render(
                args.train_data.read_bytes(),
                args.out,
                yaml.safe_load(args.config.read_text()),
                distilled=args.distill_data.read_bytes() if args.distill_data else b"",
                allow_gold_math=args.allow_gold_math,
            )
        )
    )


if __name__ == "__main__":
    main()
