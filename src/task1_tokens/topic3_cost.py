"""Recompute the Topic 3 benchmark cost from its real usage log.

Input: data/topic3_usage.csv with header model,prompt_tokens,completion_tokens
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from src.common import config
from src.common.tracing import save_json


def recompute(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("the usage file has no rows")
    prompt = sum(int(r["prompt_tokens"]) for r in rows)
    completion = sum(int(r["completion_tokens"]) for r in rows)
    usd = sum(config.cost_usd(r["model"], int(r["prompt_tokens"]), int(r["completion_tokens"]))
              for r in rows)
    return {"calls": len(rows), "prompt_tokens": prompt, "completion_tokens": completion, "usd": usd}


if __name__ == "__main__":
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else config.DATA_DIR / "topic3_usage.csv"
    if not source.exists():
        sys.exit(f"{source} not found. Export the usage from your Topic 3 benchmark first.")
    result = recompute(source)
    save_json("task1_topic3_cost.json", result)
    print(result)
