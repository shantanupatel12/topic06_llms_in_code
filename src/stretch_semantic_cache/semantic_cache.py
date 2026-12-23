"""Stretch: embedding-similarity cache and its false-hit rate."""
from __future__ import annotations

import json
import math

from src.common import config, llm
from src.common.tracing import Trace, save_json

THRESHOLDS = (0.80, 0.90, 0.95, 0.98)


def cosine(a: list[float], b: list[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


def evaluate(pairs: list[dict], similarities: list[float], threshold: float) -> dict:
    """A false hit is a hit whose cached answer is wrong for the new query."""
    hits = [p for p, s in zip(pairs, similarities) if s >= threshold]
    false = sum(not p["same_answer"] for p in hits)
    return {"threshold": threshold, "pairs": len(pairs), "hits": len(hits), "false_hits": false,
            "false_hit_rate": false / len(hits) if hits else 0.0}


def run() -> dict:
    trace = Trace("stretch_semantic_cache")
    pairs = json.loads((config.DATA_DIR / "near_duplicates.json").read_text(encoding="utf-8"))
    vectors = llm.embed([p[k] for p in pairs for k in ("cached", "new")])
    similarities = [cosine(vectors[i], vectors[i + 1]) for i in range(0, len(vectors), 2)]
    for pair, similarity in zip(pairs, similarities):
        trace.log("pair", similarity=round(similarity, 4), **pair)
    rows = [evaluate(pairs, similarities, t) for t in THRESHOLDS]
    save_json("stretch_semantic_cache.json", rows)
    trace.save()
    return {str(r["threshold"]): r["false_hit_rate"] for r in rows}


if __name__ == "__main__":
    print(run())
