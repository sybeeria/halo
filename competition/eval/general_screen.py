"""Run four pinned general-skill screens on one model through vLLM."""

# ruff: noqa: T201
import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter
from decimal import Decimal, DecimalException
from pathlib import Path

SAMPLE_SEED = 1
SOURCES = {
    "arc_challenge": (
        "allenai/ai2_arc",
        "210d026faf9955653af8916fad021475a3f00453",
        ("ARC-Challenge/test-00000-of-00001.parquet",),
    ),
    "gsm8k": (
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        ("main/test-00000-of-00001.parquet",),
    ),
    "tool_calling": (
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        ("BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json"),
    ),
    "ifeval": ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", ("ifeval_input_data.jsonl",)),
}
SIZES = {"arc_challenge": 50, "gsm8k": 100, "tool_calling": 40, "ifeval": 40}
IFEVAL_TYPES = {
    "length_constraints:number_words",
    "detectable_format:json_format",
    "change_case:english_lowercase",
    "punctuation:no_comma",
    "keywords:existence",
    "keywords:forbidden_words",
    "keywords:frequency",
}
NUMBER = re.compile(
    r"(?<![\w.])[+\-−]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?:[eE][+-]?\d+)?(?:/\d+)?(?![\w])"
)
JSON_TYPES = {"integer": (int,), "number": (int, float), "boolean": (bool,), "string": (str,)}


def source_rows(category):
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    repo, revision, names = SOURCES[category]
    for name in names:
        path = hf_hub_download(repo, name, revision=revision, repo_type="dataset", token=False)
        if name.endswith(".parquet"):
            from pyarrow.parquet import read_table  # noqa: PLC0415

            yield read_table(path).to_pylist()
        else:
            yield [json.loads(line) for line in Path(path).read_bytes().splitlines() if line.strip()]


def sample(rows, count):
    return [rows[index] for index in sorted(random.Random(SAMPLE_SEED).sample(range(len(rows)), count))]


def strict_json(text):
    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    def unique_keys(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON keys")
        return result

    return json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_keys)


def tool_candidates(prompts, answers):
    by_id = {row["id"]: row["ground_truth"] for row in answers}
    for row in prompts:
        options, expected, turns = row["function"], by_id[row["id"]], row["question"]
        if len(options) != 1 or len(expected) != 1 or len(turns) != 1 or len(turns[0]) != 1:
            continue
        function = options[0]
        name = function["name"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name) or set(expected[0]) != {name}:
            continue
        schema = function["parameters"]
        if any(
            spec["type"] not in {"integer", "number", "float", "string", "boolean"}
            for spec in schema["properties"].values()
        ):
            continue
        properties = {
            key: {**spec, "type": "number" if spec["type"] == "float" else spec["type"]}
            for key, spec in schema["properties"].items()
        }
        arguments = expected[0][name]
        if not set(schema.get("required", [])) <= arguments.keys() <= properties.keys():
            continue
        yield {
            "id": f"bfcl-{row['id']}",
            "prompt": turns[0][0]["content"],
            "tool": {
                **function,
                "parameters": {**schema, "type": "object", "properties": properties},
            },
            "expected": {"name": name, "arguments": arguments},
        }


def load_samples(arc_path=None):
    (arc,) = source_rows("arc_challenge")
    arc = sample(arc, SIZES["arc_challenge"])
    if arc_path:
        archived = [json.loads(line) for line in arc_path.read_bytes().splitlines() if line.strip()]
        if [{key: row[key] for key in ref} for row, ref in zip(archived, arc, strict=True)] != arc:
            raise ValueError("The ARC input does not match the pinned pilot sample")
    (gsm,) = source_rows("gsm8k")
    gsm = [{"id": f"gsm8k-{i}", **row} for i, row in enumerate(gsm)]
    prompts, answers = source_rows("tool_calling")
    (ifeval,) = source_rows("ifeval")
    ifeval = [
        {**row, "id": f"ifeval-{row['key']}"} for row in ifeval if set(row["instruction_id_list"]) <= IFEVAL_TYPES
    ]
    rows = {
        "arc_challenge": arc,
        "gsm8k": sample(gsm, SIZES["gsm8k"]),
        "tool_calling": sample(list(tool_candidates(prompts, answers)), SIZES["tool_calling"]),
        "ifeval": sample(ifeval, SIZES["ifeval"]),
    }
    for category, cases in rows.items():
        if len({case["id"] for case in cases}) != SIZES[category]:
            raise ValueError(f"Unexpected item count or duplicate ids in {category}")
    return rows


def messages_for(category, row, *, no_system_prompt=False):
    system = "You are a helpful assistant."
    if category == "arc_challenge":
        system = "Answer multiple-choice science questions."
        options = "\n".join(
            f"{label}. {text}" for label, text in zip(row["choices"]["label"], row["choices"]["text"], strict=True)
        )
        prompt = (
            f"{row['question']}\n\n{options}\n\n"
            "Choose the best answer. End your reply with 'Answer: ' followed by exactly one of the option labels."
        )
    elif category == "gsm8k":
        system = "Solve the math problem and end your response with 'Answer: ' followed by a number."
        prompt = row["question"]
    else:
        prompt = row["prompt"]
        if category == "tool_calling":
            system = "Use the provided tool to fulfill the user's request."
    messages = [] if no_system_prompt else [{"role": "system", "content": system}]
    return [*messages, {"role": "user", "content": prompt}]


def arc_result(row, text):
    last = text.strip().splitlines()[-1].strip() if text.strip() else ""
    labels = row["choices"]["label"]
    strict = re.fullmatch(r"Answer: ([A-Z0-9])", last)
    match = re.fullmatch(
        r"(?:(?:the )?(?:(?:correct|final) )?answer\s*(?::|is)\s*)?[([]?([A-Z0-9])[)\].]?(?:\s*[.):–—\-]\s*.*)?",
        re.sub(r"[*_`]", "", last).strip(),
        re.IGNORECASE,
    )
    parsed = match[1].upper() if match and match[1].upper() in labels else None
    if parsed is None:
        bare = re.sub(r"^(?:the )?(?:(?:correct|final) )?answer\s*(?::|is)\s*", "", last, flags=re.I)
        bare = bare.strip("*_` ").casefold().rstrip(".")
        matching = [
            label
            for label, option in zip(labels, row["choices"]["text"], strict=True)
            if option.strip().casefold().rstrip(".") == bare
        ]
        if len(matching) == 1:
            parsed = matching[0]
    return {
        "expected": row["answerKey"],
        "parsed": parsed,
        "format_ok": bool(strict and strict[1] in labels),
        "correct": parsed == row["answerKey"],
    }


def final_number(text):
    marked = re.split(r"(?:\b(?:final\s+)?answer\s*[:=]|####)", text, flags=re.IGNORECASE)[-1]
    matches = NUMBER.findall(marked)
    if not matches:
        return None
    number = matches[-1].replace(",", "").replace("−", "-")
    numerator, _, denominator = number.partition("/")
    try:
        value = Decimal(numerator)
        return value / Decimal(denominator) if denominator else value
    except DecimalException:
        return None


def tool_result(row, reply):
    expected = row["expected"]
    parsed = None
    correct = False
    calls = reply.get("tool_calls", [])
    if len(calls) == 1 and calls[0].get("type") == "function":
        function = calls[0]["function"]
        try:
            arguments = strict_json(function["arguments"])
        except ValueError:
            arguments = None
        parsed = {"name": function["name"], "arguments": arguments}
        if parsed["name"] == expected["name"] and isinstance(arguments, dict):
            allowed = expected["arguments"]
            schema = row["tool"]["parameters"]
            required = set(schema.get("required", []))
            correct = (
                required <= arguments.keys() <= allowed.keys()
                and all(
                    type(value) in JSON_TYPES[schema["properties"][key]["type"]] for key, value in arguments.items()
                )
                and all(
                    (
                        any(
                            (
                                type(arguments[key]) is type(value)
                                or {type(arguments[key]), type(value)} == {int, float}
                            )
                            and arguments[key] == value
                            for value in values
                        )
                        if key in arguments
                        else "" in values
                    )
                    for key, values in allowed.items()
                )
            )
    return {"expected": expected, "parsed": parsed, "correct": correct}


def comparison(relation, actual, target):
    return {"less than": actual < target, "at least": actual >= target}[relation]


def keyword_count(text, keyword):
    return len(re.findall(rf"(?<!\w){re.escape(keyword)}(?!\w)", text, flags=re.IGNORECASE))


def instruction_passes(kind, options, text):
    if not text.strip():
        return False
    if kind == "length_constraints:number_words":
        return comparison(options["relation"], len(re.findall(r"\w+", text)), options["num_words"])
    if kind == "detectable_format:json_format":
        try:
            return isinstance(strict_json(text), (dict, list))
        except ValueError:
            return False
    if kind == "change_case:english_lowercase":
        return text.islower()
    if kind == "punctuation:no_comma":
        return "," not in text
    if kind == "keywords:existence":
        return all(keyword_count(text, keyword) for keyword in options["keywords"])
    if kind == "keywords:forbidden_words":
        return not any(keyword_count(text, keyword) for keyword in options["forbidden_words"])
    if kind == "keywords:frequency":
        return comparison(options["relation"], keyword_count(text, options["keyword"]), options["frequency"])
    raise ValueError(f"Unsupported IFEval instruction: {kind}")


def score(category, row, reply):
    text = reply["reply"]
    if category == "arc_challenge":
        return arc_result(row, text)
    if category == "gsm8k":
        expected = final_number(row["answer"].rsplit("####", 1)[1])
        actual = final_number(text)
        return {
            "correct": expected is not None and actual == expected,
            "expected": str(expected),
            "parsed": str(actual) if actual is not None else None,
        }
    if category == "tool_calling":
        return tool_result(row, reply)
    checks = [
        {"instruction": kind, "passed": instruction_passes(kind, options, text)}
        for kind, options in zip(row["instruction_id_list"], row["kwargs"], strict=True)
    ]
    return {"correct": all(check["passed"] for check in checks), "checks": checks}


def main():
    from competition.eval.cad_eval import DECODING, decode, server  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-model")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--eval-data", type=Path, help="Optional original ARC sample to cross-check")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-system-prompt", action="store_true", help="Omit the explicit system message")
    args = parser.parse_args()
    args.base_url = None
    args.server_model = None
    args.n_samples = 1
    args.tool_call_parser = "mistral"
    args.out.mkdir(parents=True, exist_ok=True)
    samples = load_samples(args.eval_data)
    began = time.monotonic()
    categories = {}
    with server(args) as (url, key, identity):
        generation = time.monotonic()
        for category, rows in samples.items():

            def tools(row):
                return [{"type": "function", "function": row["tool"]}]

            replies, finish = decode(
                rows,
                lambda row, category=category: messages_for(category, row, no_system_prompt=args.no_system_prompt),
                args,
                url,
                identity["id"],
                key,
                tools_for=tools if category == "tool_calling" else None,
            )
            results = [{**reply, **score(category, row, reply)} for row, reply in zip(rows, replies, strict=True)]
            correct = sum(result["correct"] for result in results)
            accuracy = correct / len(results)
            repo, revision, files = SOURCES[category]
            categories[category] = {
                "dataset": repo,
                "revision": revision,
                "files": files,
                "sample_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                "items": len(results),
                "correct": correct,
                "accuracy": accuracy,
                "standard_error": math.sqrt(accuracy * (1 - accuracy) / len(results)),
                "finish_reasons": dict(finish),
                "results": results,
            }
            if category == "arc_challenge":
                categories[category]["format_errors"] = sum(not result["format_ok"] for result in results)
            if category == "ifeval":
                categories[category]["instruction_counts"] = dict(
                    Counter(check["instruction"] for result in results for check in result["checks"])
                )
    report = {
        "model": args.model,
        "base_model": args.base_model,
        "seed": args.seed,
        "sample_seed": SAMPLE_SEED,
        "no_system_prompt": args.no_system_prompt,
        "served": identity,
        "decoding": {**DECODING, "enable_thinking": False},
        "wall_seconds": {"startup": generation - began, "total": time.monotonic() - began},
        "categories": categories,
    }
    (args.out / "general.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                category: {key: value for key, value in result.items() if key != "results"}
                for category, result in categories.items()
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    if __package__ is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    main()
