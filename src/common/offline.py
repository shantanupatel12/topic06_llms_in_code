"""Deterministic simulator so control flow runs without a key.

Everything it produces is SIMULATED. It is not evidence about any model.
"""
from __future__ import annotations

import hashlib
import json
import random
import re

from src.common import config
from src.common.tokenizer import n_tokens

CODE_RE = re.compile(r"build code for release (\d+) is ([A-Z]+-\d+)")
CITY_RE = re.compile(r"\b(Chennai|Bhopal|London|Paris|Tokyo|Delhi|Mumbai)\b")
FX_RE = re.compile(r"(\d+(?:\.\d+)?) (USD|EUR) (?:in|to) (INR|USD)")


def _h(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16)


def embed(text: str) -> list[float]:
    vector = [0.0] * 256
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        vector[_h(word) % 256] += 1.0
    return vector


def _planned_calls(goal: str) -> list[tuple[str, dict]]:
    calls = [("get_weather", {"city": c}) for c in dict.fromkeys(CITY_RE.findall(goal))]
    calls += [("fx", {"amount": float(a), "frm": f, "to": t}) for a, f, t in FX_RE.findall(goal)]
    return calls


def _answer(prompt: str) -> str:
    for item in json.loads((config.DATA_DIR / "eval_set.json").read_text()):
        if item["q"] in prompt:
            return item["a"]
    return "I do not know."


def respond(messages: list[dict], model: str, params: dict):
    from src.common.llm import Reply, ToolCall

    text = "\n".join(str(m.get("content") or "") for m in messages)
    last = str(messages[-1].get("content") or "")
    system = str(messages[0].get("content") or "") if messages[0]["role"] == "system" else ""
    calls: list[ToolCall] = []
    if params.get("tools"):
        if messages[-1]["role"] == "tool":
            content = "Results: " + " ".join(m["content"] for m in messages if m["role"] == "tool")
        else:
            content = ""
            calls = [ToolCall(f"call_{i}", n, json.dumps(a))
                     for i, (n, a) in enumerate(_planned_calls(last))]
    elif "EXTRACT" in system:
        found = [m.group(0) for m in CODE_RE.finditer(last.split("\nQ:")[0])]
        content = "\n".join(f"The internal {f}." for f in found) or "NONE"
    elif "Answer only from the provided text" in system:
        body = last.split("\n\nQ:")[0]
        hits = [m for m in CODE_RE.finditer(body) if m.group(1) == "7"]
        lost = hits and n_tokens(body) > 20000 and 0.3 < hits[0].start() / len(body) < 0.7
        content = hits[0].group(2) if hits and not lost else "Not stated."
    elif "HANDPARSE" in system:
        plan = [{"name": n, "arguments": a} for n, a in _planned_calls(last)]
        content = json.dumps({"calls": plan})
        if _h(last) % 5 == 0:
            content = "Sure! " + content
    elif "three risks" in last:
        options = ["goal drift, tool misuse, data leakage", "tool misuse, runaway cost, data leakage",
                   "prompt injection, goal drift, runaway cost"]
        content = options[0] if params.get("temperature", 0) == 0 else random.choice(options)
    elif "How many apples" in last:
        content = "410"
        if params.get("temperature", 0) > 1 and random.random() < 0.2:
            content = "400"
    else:
        content = _answer(text)
    prompt_tokens = sum(n_tokens(str(m.get("content") or "")) + 4 for m in messages) + 3
    return Reply(content, prompt_tokens, max(n_tokens(content), 1), model, calls)
