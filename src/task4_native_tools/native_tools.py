"""Task 4: native tool calling with parallel calls, compared with hand-parsed JSON."""
from __future__ import annotations

import inspect
import json
from typing import Any, Callable

from src.common import llm
from src.common.tracing import Trace, save_json

RATES = {("USD", "INR"): 83.2, ("EUR", "USD"): 1.08}


def get_weather(city: str) -> str:
    """Stub data: the brief's fixed reading, not a live weather service."""
    return json.dumps({"city": city, "c": 21, "cond": "clear"})


def fx(amount: float, frm: str, to: str) -> str:
    """Unknown pairs are an error; silently using a rate of 1.0 would be a wrong answer."""
    rate = RATES.get((frm.upper(), to.upper()))
    if rate is None:
        return json.dumps({"error": f"no rate for {frm}->{to}"})
    return json.dumps({"result": round(amount * rate, 2), "rate": rate})


REGISTRY: dict[str, Callable[..., str]] = {"get_weather": get_weather, "fx": fx}


def _spec(name: str, description: str, properties: dict) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": list(properties), "additionalProperties": False}}}


SPECS = [
    _spec("get_weather", "Current weather for a city", {"city": {"type": "string"}}),
    _spec("fx", "Convert currency", {"amount": {"type": "number"}, "frm": {"type": "string"},
                                     "to": {"type": "string"}}),
]


def execute(name: str, arguments: str | dict) -> str:
    """Never raises: every tool_call_id must receive a result, even a failed one."""
    if name not in REGISTRY:
        return json.dumps({"error": f"unknown tool {name}"})
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else arguments
        inspect.signature(REGISTRY[name]).bind(**args)
        return REGISTRY[name](**args)
    except (ValueError, TypeError, AttributeError) as err:
        return json.dumps({"error": f"bad arguments: {err}"})


def native_chat(goal: str, max_rounds: int = 5, trace: Trace | None = None) -> dict:
    messages: list[dict[str, Any]] = [{"role": "user", "content": goal}]
    tokens, executed, widest = 0, [], 0
    for round_no in range(1, max_rounds + 1):
        reply = llm.chat(messages, tools=SPECS)
        tokens += reply.prompt_tokens + reply.completion_tokens
        messages.append(reply.as_message())
        if trace:
            trace.log("assistant", round=round_no, message=messages[-1])
        if not reply.tool_calls:
            return {"answer": reply.content, "tokens": tokens, "calls": executed,
                    "max_parallel": widest, "stopped": "answered"}
        widest = max(widest, len(reply.tool_calls))
        for call in reply.tool_calls:
            result = execute(call.name, call.arguments)
            executed.append(call.name)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
            if trace:
                trace.log("tool_result", tool_call_id=call.id, name=call.name, content=result)
    return {"answer": "round limit reached", "tokens": tokens, "calls": executed,
            "max_parallel": widest, "stopped": "round_limit"}


HAND_PROMPT = ('HANDPARSE. Tools: get_weather(city), fx(amount, frm, to). Reply with JSON only: '
               '{"calls": [{"name": ..., "arguments": {...}}]}')


def hand_parsed_chat(goal: str) -> dict:
    """The baseline: ask for JSON in text and parse it ourselves."""
    messages = [{"role": "system", "content": HAND_PROMPT}, {"role": "user", "content": goal}]
    reply = llm.chat(messages)
    tokens = reply.prompt_tokens + reply.completion_tokens
    try:
        calls = json.loads(reply.content)["calls"]
        results = [execute(c["name"], c["arguments"]) for c in calls]
    except (ValueError, KeyError, TypeError):
        return {"tokens": tokens, "calls": [], "parsed": False}
    messages += [{"role": "assistant", "content": reply.content},
                 {"role": "user", "content": f"Tool results: {results}. Answer the request."}]
    final = llm.chat(messages)
    return {"tokens": tokens + final.prompt_tokens + final.completion_tokens,
            "calls": [c["name"] for c in calls], "parsed": True}


GOALS = [
    ("Weather in Chennai, and what is 250 USD in INR?", ["get_weather", "fx"]),
    ("Weather in Bhopal and London?", ["get_weather", "get_weather"]),
    ("Convert 40 EUR to USD and tell me the weather in Paris.", ["fx", "get_weather"]),
    ("What is 99 USD in INR?", ["fx"]),
    ("Weather in Tokyo?", ["get_weather"]),
    ("Give me the weather in Delhi and 10 USD in INR.", ["get_weather", "fx"]),
    ("I need 500 USD in INR and 20 EUR in USD.", ["fx", "fx"]),
    ("Weather in Mumbai, Chennai and Delhi please.", ["get_weather"] * 3),
    ("How much is 75 EUR in USD?", ["fx"]),
    ("Is it clear in London? Also convert 5 USD to INR.", ["get_weather", "fx"]),
]


def code_lines(*functions: Callable) -> int:
    return sum(1 for f in functions for line in inspect.getsource(f).splitlines() if line.strip())


def run() -> dict:
    trace = Trace("task4_native_tools")
    rows, widest = [], 0
    for goal, expected in GOALS:
        native = native_chat(goal, trace=trace)
        hand = hand_parsed_chat(goal)
        widest = max(widest, native["max_parallel"])
        rows.append({"goal": goal,
                     "native_ok": sorted(native["calls"]) == sorted(expected),
                     "hand_ok": sorted(hand["calls"]) == sorted(expected),
                     "native_tokens": native["tokens"], "hand_tokens": hand["tokens"]})
        trace.log("comparison", **rows[-1])
    total = len(rows)
    output = {"rows": rows, "parallel_call_observed": widest >= 2, "max_parallel": widest,
              "native": {"reliability": sum(r["native_ok"] for r in rows) / total,
                         "tokens": sum(r["native_tokens"] for r in rows),
                         "code_lines": code_lines(native_chat)},
              "hand_parsed": {"reliability": sum(r["hand_ok"] for r in rows) / total,
                              "tokens": sum(r["hand_tokens"] for r in rows),
                              "code_lines": code_lines(hand_parsed_chat)}}
    save_json("task4_native_tools.json", output)
    trace.save()
    return {k: v for k, v in output.items() if k != "rows"}


if __name__ == "__main__":
    print(run())
