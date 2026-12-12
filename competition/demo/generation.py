"""Generate one program with the same decoding in private preview and the hosted editor."""

import time


def generate(url, model_name, spec, seed, messages, cold, startup_seconds):
    from competition.cad.prompt import build_messages, extract_code  # noqa: PLC0415
    from competition.eval.cad_eval import DECODING, request_json  # noqa: PLC0415

    started = time.monotonic()
    # Training programs are at most 270 tokens; the cap keeps a runaway reply inside the request timeout.
    body = {
        **DECODING,
        "max_tokens": 1024,
        "model": model_name,
        "messages": messages or build_messages({"spec": spec}),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if seed is not None:
        body["seed"] = seed
    response = request_json(f"{url}/chat/completions", None, body, timeout=100)
    if response["model"] != model_name:
        raise RuntimeError("vLLM returned a completion from an unexpected model.")
    reply = response["choices"][0]["message"]["content"] or ""
    return {
        "code": extract_code(reply),
        "timing": {
            "cold": cold,
            "model_startup_s": round(startup_seconds, 3) if cold else 0,
            "generation_s": round(time.monotonic() - started, 3),
            "completion_tokens": response["usage"]["completion_tokens"],
        },
    }
