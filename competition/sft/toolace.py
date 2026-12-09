"""Convert ToolACE single-turn examples to OpenAI tool schemas and turns."""

import ast
import json
import re

from huggingface_hub import hf_hub_download

REPO = "Team-ACE/ToolACE"
REVISION = "6bda777c88d21e5a204703c1ee45597a8fa4f734"
TOOL_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")
NO_CALL = re.compile(
    r"(?i)(?:none of the|I (?:need|cannot|can.t|don.t have)|the (?:provided|available) "
    r"(?:tools|functions)|no (?:available|provided) (?:function|tool))\b"
)


def schema_types(value):
    """Translate Python type names in ToolACE's schemas to their JSON Schema spellings."""
    if isinstance(value, list):
        return [schema_types(item) for item in value]
    if isinstance(value, dict):
        return {
            key: {"dict": "object", "list": "array", "float": "number", "int": "integer", "bool": "boolean"}.get(
                item, item
            )
            if key == "type" and isinstance(item, str)
            else schema_types(item)
            for key, item in value.items()
        }
    return value


def argument_value(node):
    # ToolACE mixes Python calls with JSON values in their keyword arguments.
    for part in ast.walk(node):
        if isinstance(part, ast.Name) and part.id in {"true", "false", "null"}:
            part.id = {"true": "True", "false": "False", "null": "None"}[part.id]
    return ast.literal_eval(ast.unparse(node))


def convert(row, system):
    turns = row["conversations"]
    if [turn["from"] for turn in turns] != ["user", "assistant"]:
        return None
    _, separator, raw_tools = row["system"].partition("invoke:\n")
    if not separator:
        return None
    try:
        functions, _ = json.JSONDecoder().raw_decode(raw_tools.lstrip())
    except ValueError:
        return None
    if not isinstance(functions, list) or not functions:
        return None
    if any(not TOOL_NAME.fullmatch(tool["name"]) for tool in functions):
        return None
    specifications = {tool["name"]: schema_types(tool["parameters"]) for tool in functions}
    if len(specifications) != len(functions) or any(
        not isinstance(schema, dict) or schema.get("type") != "object" for schema in specifications.values()
    ):
        return None
    tools = [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": specifications[tool["name"]],
            },
        }
        for tool in functions
    ]
    answer = turns[1]["value"].strip()
    if NO_CALL.match(answer) and not any(mark in answer for mark in ("[", "{", "```")):
        assistant = {"role": "assistant", "content": answer}
        kind = "no_call"
    else:
        try:
            expression = ast.parse(answer, mode="eval").body
            if not isinstance(expression, ast.List) or not expression.elts:
                return None
            calls = []
            for call in expression.elts:
                if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.args:
                    return None
                name = call.func.id
                if name not in specifications or any(keyword.arg is None for keyword in call.keywords):
                    return None
                args = {keyword.arg: argument_value(keyword.value) for keyword in call.keywords}
                schema = specifications[name]
                if (
                    len(args) != len(call.keywords)
                    or args.keys() - schema.get("properties", {}).keys()
                    or set(schema.get("required") or ()) - args.keys()
                ):
                    return None
                calls.append(
                    {
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False, allow_nan=False)},
                    }
                )
        except (SyntaxError, TypeError, ValueError):
            return None
        assistant = {"role": "assistant", "content": "", "tool_calls": calls}
        kind = "single_call" if len(calls) == 1 else "multi_call"
    return kind, {"messages": [system, {"role": "user", "content": turns[0]["value"]}, assistant], "tools": tools}


def load_rows():
    path = hf_hub_download(REPO, "data.json", repo_type="dataset", revision=REVISION, token=False)
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)
