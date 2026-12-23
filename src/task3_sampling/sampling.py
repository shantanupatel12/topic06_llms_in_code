"""Task 3: unique-output rate and accuracy across temperature and top_p."""
from __future__ import annotations

import random
import re
from collections import Counter

from src.common import llm
from src.common.tracing import Trace, save_json

OPEN_PROMPT = "List exactly three risks of autonomous agents, as a comma-separated line."
MATH_PROMPT = ("A farm packs 17 crates with 23 apples each and has 19 loose apples. "
               "How many apples are there? Reply with the number only.")
ANSWER = "410"


def sweep(runs: int = 20, trace: Trace | None = None) -> list[dict]:
    random.seed(7)
    rows = []
    for temperature in (0.0, 0.7, 1.2):
        for top_p in (1.0, 0.3):
            def ask(prompt: str) -> str:
                return llm.chat([{"role": "user", "content": prompt}],
                                temperature=temperature, top_p=top_p).content.strip()

            opens = [ask(OPEN_PROMPT) for _ in range(runs)]
            maths = [ask(MATH_PROMPT) for _ in range(runs)]
            counts = Counter(opens)
            correct = sum(re.sub(r"\D", "", m) == ANSWER for m in maths)
            rows.append({"temperature": temperature, "top_p": top_p, "runs": runs,
                         "unique": len(counts), "unique_rate": len(counts) / runs,
                         "modal_share": max(counts.values()) / runs, "accuracy": correct / runs})
            if trace:
                trace.log("setting", outputs=opens, math_outputs=maths, **rows[-1])
    return rows


def recommend(rows: list[dict]) -> str:
    best = min(rows, key=lambda r: (-r["accuracy"], r["unique_rate"], r["temperature"], r["top_p"]))
    return (f"For agent decisions use temperature {best['temperature']} with top_p {best['top_p']}: "
            f"in this sweep it gave {best['accuracy']:.0%} accuracy and {best['unique']} unique "
            f"output(s) in {best['runs']} runs (most common share {best['modal_share']:.0%}). "
            "Low randomness makes tool choices easier to reproduce and debug, though the API does "
            "not guarantee identical outputs even at temperature 0.")


def run() -> dict:
    trace = Trace("task3_sampling")
    rows = sweep(trace=trace)
    output = {"rows": rows, "recommendation": recommend(rows)}
    save_json("task3_sampling.json", output)
    trace.save()
    return {"settings": len(rows), "recommendation": output["recommendation"]}


if __name__ == "__main__":
    print(run())
