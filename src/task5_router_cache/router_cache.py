"""Task 5: exact-match cache plus small/large routing, measured against an all-large baseline."""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

from src.common import config, llm
from src.common.tracing import Trace, save_json

HARD = re.compile(r"\b(prove|plan|refactor|why)\b", re.I)


def route(messages: list[dict]) -> str:
    text = messages[-1]["content"]
    return config.large_model() if len(text) > 800 or HARD.search(text) else config.small_model()


def cache_key(model: str, messages: list[dict], temperature: float = 0) -> str:
    """The model and temperature are part of the key, so answers never cross settings."""
    raw = json.dumps([model, temperature, messages], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


class CachedRouter:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.data: dict[str, str] = (json.loads(path.read_text(encoding="utf-8"))
                                     if path and path.exists() else {})
        self.usd, self.hits, self.misses = 0.0, 0, 0

    def ask(self, messages: list[dict]) -> tuple[str, str, bool]:
        model = route(messages)
        key = cache_key(model, messages)
        if key in self.data:
            self.hits += 1
            return self.data[key], model, True
        reply = llm.chat(messages, model, max_tokens=300)
        self.misses += 1
        self.usd += reply.usd  # real usage, not an estimate
        self.data[key] = reply.content
        if self.path:
            self.path.write_text(json.dumps(self.data), encoding="utf-8")
        return reply.content, model, False


def correct(expected: str, answer: str) -> bool:
    return bool(re.search(rf"(?<![\w.]){re.escape(expected)}(?!\w|\.\d)", answer.replace(",", ""), re.I))


def messages_for(question: str) -> list[dict]:
    return [{"role": "system", "content": "Answer briefly and give the final answer clearly."},
            {"role": "user", "content": question}]


def workload(items: list[dict], size: int = 100) -> list[dict]:
    """Every item once, then skewed repeats, in a fixed shuffled order."""
    rng = random.Random(7)
    weights = [1 / (i + 1) for i in range(len(items))]
    requests = items + rng.choices(items, weights=weights, k=size - len(items))
    rng.shuffle(requests)
    return requests


def run() -> dict:
    trace = Trace("task5_router_cache")
    items = json.loads((config.DATA_DIR / "eval_set.json").read_text(encoding="utf-8"))
    requests = workload(items)

    base_usd, base_ok = 0.0, 0
    for item in requests:
        reply = llm.chat(messages_for(item["q"]), config.large_model(), max_tokens=300)
        base_usd += reply.usd
        base_ok += correct(item["a"], reply.content)

    router, routed_ok, per_model = CachedRouter(), 0, {}
    for number, item in enumerate(requests, 1):
        answer, model, hit = router.ask(messages_for(item["q"]))
        ok = correct(item["a"], answer)
        routed_ok += ok
        per_model[model] = per_model.get(model, 0) + 1
        trace.log("request", n=number, q=item["q"], model=model, cache_hit=hit, correct=ok)

    total = len(requests)
    before, after = base_ok / total, routed_ok / total
    saving = (base_usd - router.usd) / base_usd if base_usd else 0.0
    output = {"requests": total, "unique_questions": len(items), "hits": router.hits,
              "misses": router.misses, "hit_rate": router.hits / total, "per_model": per_model,
              "baseline": {"usd": base_usd, "accuracy": before},
              "routed": {"usd": router.usd, "accuracy": after},
              "saving_pct": round(saving * 100, 1), "accuracy_held": after >= before}
    save_json("task5_router_cache.json", output)
    trace.save()
    return output


if __name__ == "__main__":
    print(run())
