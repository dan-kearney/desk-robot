"""Decisions: quick yes/no answers about a camera picture, from OpenAI's Decisions API
(https://developers.openai.com/api/docs/guides/decisions).

The Decisions API takes a picture (or text) and a list of questions and answers each with a number instead of
words: a predicate gets the probability that it's true, a choice gets one of its labels. It's fast (0.3-0.8 s for a
camera frame) and cheap (a 640x480 frame is about 640 input tokens, $0.10 per million, and output is free), so it can
look every few seconds. Focus mode (focus.py) asks it whether you're on your phone.

The key is OPENAI_API_KEY in server/.env, separate from LLM_API_KEY (the language model he talks with). The SDK
pinned in requirements.txt has no method for this endpoint, so it's a plain POST through the client (its timeout and
error types still apply).

Without OPENAI_API_KEY, the same questions go to the language model he talks with (LLM_API_KEY, any provider in
config.py), asked to reply with each probability as a number. Slower (1-2 s a look, against under 1) and the numbers
are its own estimate rather than a measured one, but the looks are 3 s apart and watch/focus mode only act on
several in a row, so it holds up. Only predicates are asked that way (nothing here asks a choice). Without either
key nothing here runs, and focus mode and "tell me when" aren't offered.
"""

from __future__ import annotations

import base64
import json
import os
import re

import openai

from . import config

_client: openai.OpenAI | None = None
_model_client: openai.OpenAI | None = None


def backend() -> str:
    """Who answers: "decisions" (OpenAI's Decisions API), "model" (the language model he talks with), or ""."""
    if os.environ.get("OPENAI_API_KEY"):
        return "decisions"
    if os.environ.get("LLM_API_KEY"):
        return "model"
    return ""


def available() -> bool:
    return bool(backend())


def who() -> str:
    """Who answers, for messages: "OpenAI", or the language model's provider."""
    if backend() == "decisions":
        return "OpenAI"
    url = config.LLM_BASE_URL
    return ("Anthropic" if "anthropic.com" in url else "OpenRouter" if "openrouter.ai" in url else
            "OpenAI" if "openai.com" in url else "the language model")


def key_name() -> str:
    return "OPENAI_API_KEY" if backend() == "decisions" else "LLM_API_KEY"


def _get_client() -> openai.OpenAI:
    global _client
    if _client is None:
        _client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "missing"), base_url=config.DECISIONS_BASE_URL,
                                timeout=config.DECISIONS_TIMEOUT, max_retries=0)   # a late answer is a stale one
    return _client


def predicate(name: str, instructions: str) -> dict:
    return {"type": "predicate", "name": name, "instructions": instructions}


def ask(questions: list[dict], jpeg: bytes | None = None, text: str = "") -> dict[str, dict]:
    """Ask about a picture and/or some text. Blocking (run it in an executor). Returns {question name: answer}, an
    answer being the API's own: {"type": "predicate", "probability": 0.93}, or {"type": "refusal", ...} for one it
    wouldn't answer. Raises the openai errors (no key, no internet, a bad request)."""
    content: list[dict] = []
    if text:
        content.append({"type": "input_text", "text": text})
    if jpeg:
        content.append({"type": "input_image",
                        "image_url": "data:image/jpeg;base64," + base64.standard_b64encode(jpeg).decode()})
    if backend() == "model":
        return _ask_model(questions, jpeg, text)
    body = {"model": config.DECISIONS_MODEL, "input": [{"role": "user", "content": content}], "questions": questions}
    reply = _get_client().post("/decisions", body=body, cast_to=object)
    return named_answers(reply)


# ── Without the Decisions API: the language model he talks with ──────────────────────────────────────────────────

_MODEL_SYSTEM = (
    "You judge pictures from a desk robot's camera. For each yes/no question you are given, estimate the probability, "
    "from 0 to 1, that the answer is yes, from what the picture actually shows (when you can't tell from the picture, "
    "say so with a low number, not 0.5). Reply with one JSON object and nothing else: each question's name and its "
    "probability, like {\"on_phone\": 0.05}.")
_JSON = re.compile(r"\{.*\}", re.S)


def _get_model_client() -> openai.OpenAI:
    global _model_client
    if _model_client is None:
        _model_client = openai.OpenAI(api_key=os.environ.get("LLM_API_KEY", "missing"), base_url=config.LLM_BASE_URL,
                                      timeout=config.DECISIONS_MODEL_TIMEOUT, max_retries=0)
    return _model_client


def _ask_model(questions: list[dict], jpeg: bytes | None, text: str) -> dict[str, dict]:
    """The same questions to the chat model, as {name: probability} in JSON. Answers come back in the Decisions API's
    shape; a question it gave no usable number for is left out (probability() then says None, as for a refusal)."""
    from .thinking import reasoning_switch    # thinking off: a quick look, not a puzzle
    asked = [q for q in questions if q.get("type") == "predicate"]
    lines = "\n".join(f"{q['name']}: {q['instructions']}" for q in asked)
    content: list[dict] = [{"type": "text", "text": (text + "\n\n" if text else "") + "Questions:\n" + lines}]
    if jpeg:
        content.append({"type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + base64.standard_b64encode(jpeg).decode()}})
    reply = _get_model_client().chat.completions.create(
        model=config.DECISIONS_LLM_MODEL or config.MODEL, max_tokens=200,
        messages=[{"role": "system", "content": _MODEL_SYSTEM}, {"role": "user", "content": content}],
        extra_body=reasoning_switch())
    return model_answers(reply.choices[0].message.content if reply.choices else "", asked)


def model_answers(reply: str | None, questions: list[dict]) -> dict[str, dict]:
    """The chat model's JSON reply -> answers like the Decisions API's, for the questions asked."""
    m = _JSON.search(reply or "")
    try:
        data = json.loads(m.group(0)) if m else {}
    except ValueError:
        data = {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, dict] = {}
    for q in questions:
        p = data.get(q["name"])
        if isinstance(p, str):
            try:
                p = float(p)
            except ValueError:
                continue
        if isinstance(p, (int, float)) and not isinstance(p, bool) and p == p:    # p == p: not NaN
            out[q["name"]] = {"type": "predicate", "name": q["name"], "probability": min(1.0, max(0.0, float(p)))}
    return out


def named_answers(reply: object) -> dict[str, dict]:
    """The reply's answers by question name (they come back in the order asked, each with its name)."""
    answers = reply.get("answers") if isinstance(reply, dict) else None
    return {a["name"]: a for a in answers or [] if isinstance(a, dict) and isinstance(a.get("name"), str)}


def probability(answers: dict[str, dict], name: str) -> float | None:
    """A predicate's probability, or None if it was refused or missing."""
    a = answers.get(name)
    p = a.get("probability") if a and a.get("type") == "predicate" else None
    return float(p) if isinstance(p, (int, float)) and not isinstance(p, bool) else None
