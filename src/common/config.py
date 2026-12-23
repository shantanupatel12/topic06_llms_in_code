"""Paths, models and prices."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR, OUTPUT_DIR, TRACE_DIR = ROOT / "data", ROOT / "outputs", ROOT / "traces"

# USD per 1M tokens (input, output), as given in the brief. Check current pricing before quoting.
PRICES = {"gpt-4o-mini": (0.15, 0.60), "gpt-4o": (2.50, 10.00)}
EMBED_MODEL = "text-embedding-3-small"


def provider() -> str:
    value = os.getenv("LLM_PROVIDER", "offline").lower()
    if value not in {"openai", "offline"}:
        raise ValueError("LLM_PROVIDER must be 'openai' or 'offline'")
    return value


def small_model() -> str:
    return os.getenv("SMALL_MODEL", "gpt-4o-mini")


def large_model() -> str:
    return os.getenv("LARGE_MODEL", "gpt-4o")


def cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    if model not in PRICES:
        raise KeyError(f"add a price for {model!r} to PRICES")
    price_in, price_out = PRICES[model]
    return (prompt_tokens * price_in + completion_tokens * price_out) / 1e6
