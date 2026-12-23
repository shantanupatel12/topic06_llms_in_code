"""Task 1: predict tokens and cost before the call, compare with reported usage."""
from __future__ import annotations

import json

from src.common import config, llm
from src.common.tokenizer import n_tokens
from src.common.tracing import Trace, save_json


def count(messages: list[dict]) -> int:
    """OpenAI chat framing: 3 per message, plus role and content, plus 3 to prime the reply."""
    return sum(3 + n_tokens(m["role"]) + n_tokens(m["content"]) for m in messages) + 3


def estimate_usd(messages: list[dict], model: str, max_out: int = 300) -> float:
    """Upper-bound estimate: assumes the reply uses all of max_out."""
    return config.cost_usd(model, count(messages), max_out)


def call_and_compare(messages: list[dict], model: str | None = None) -> dict:
    predicted = count(messages)
    model = model or config.small_model()
    bound = estimate_usd(messages, model)
    reply = llm.chat(messages, model, max_tokens=300)
    actual = reply.prompt_tokens
    return {"predicted": predicted, "actual": actual,
            "error_pct": round(abs(predicted - actual) / actual * 100, 2),
            "estimated_max_usd": bound, "actual_usd": reply.usd}


def run() -> dict:
    trace = Trace("task1_tokens")
    prompts = json.loads((config.DATA_DIR / "prompts.json").read_text(encoding="utf-8"))
    rows = []
    for index, prompt in enumerate(prompts):
        messages = [{"role": "user", "content": prompt["content"]}]
        if prompt.get("system"):
            messages.insert(0, {"role": "system", "content": prompt["system"]})
        row = {"prompt": index + 1, "kind": prompt["kind"], **call_and_compare(messages)}
        rows.append(row)
        trace.log("measured", **row)
    mean = round(sum(r["error_pct"] for r in rows) / len(rows), 3)
    result = {"rows": rows, "mean_error_pct": mean, "max_error_pct": max(r["error_pct"] for r in rows),
              "within_2pct": mean <= 2}
    save_json("task1_tokens.json", result)
    trace.save()
    return {k: v for k, v in result.items() if k != "rows"}


if __name__ == "__main__":
    print(run())
