"""Regenerates the input files (all synthetic)."""
import json
import random
from pathlib import Path

D = Path(__file__).parent
rng = random.Random(7)
subjects = ["The operations team", "A review board", "The support desk", "Each project lead", "The planning group"]
verbs = ["records", "reviews", "schedules", "summarises", "checks", "archives"]
objects = ["the weekly status notes", "open maintenance items", "supplier updates", "training plans", "meeting actions"]
ends = ["before the next cycle.", "at the end of the month.", "after each handover.", "during the quarterly audit."]
lines = [f"{rng.choice(subjects)} {rng.choice(verbs)} {rng.choice(objects)} {rng.choice(ends)}" for _ in range(1200)]
(D / "long_doc.txt").write_text("\n".join(lines), encoding="utf-8")

bases = ["Explain what a context window is.", "Write a Python function that reverses a string.",
         "Summarise: the meeting moved to Friday and the budget was approved.", "Translate 'good morning' into French.",
         "List five uses of a hash table.", "What is nucleus sampling?", "Draft a two line apology for a late reply.",
         "def add(a, b): return a + b  # review this code", "Convert 3.5 hours into minutes.",
         "भारत की राजधानी क्या है?"]
kinds = ["short", "code", "summary", "translation", "list", "question", "writing", "code", "math", "unicode"]
prompts = [{"kind": k, "content": c} for k, c in zip(kinds, bases)]
prompts += [{"kind": "with-system", "system": "You are a concise technical assistant.", "content": c} for c in bases[:5]]
prompts += [{"kind": "long", "content": "Summarise in one line:\n" + "\n".join(lines[:n])} for n in (10, 40, 80, 150, 300)]
(D / "prompts.json").write_text(json.dumps(prompts, indent=1, ensure_ascii=False), encoding="utf-8")

easy = [("What is the capital of France?", "Paris"), ("What is 12 * 8?", "96"), ("What is the capital of Japan?", "Tokyo"),
        ("How many minutes are in 3 hours?", "180"), ("What is the chemical symbol for gold?", "Au"),
        ("What is 144 divided by 12?", "12"), ("Which planet is closest to the Sun?", "Mercury"),
        ("How many days are in a leap year?", "366"), ("What is the square root of 81?", "9"),
        ("What is the capital of India?", "Delhi"), ("How many sides does a hexagon have?", "6"),
        ("What is 15 percent of 200?", "30"), ("What is the largest ocean?", "Pacific"),
        ("How many bytes are in a kibibyte?", "1024"), ("What is 7 cubed?", "343")]
hard = [("Why is the sum of two odd numbers always even? End with the single word: even or odd.", "even"),
        ("Plan the order: A must precede B, and C must precede A. Which task is first?", "C"),
        ("A train covers 180 km in 2.5 hours. Why is its speed what it is? Give km/h.", "72"),
        ("Refactor sum([x for x in range(5)]) mentally. What value does it return?", "10"),
        ("Why does binary search on 1024 sorted items need at most how many comparisons?", "11"),
        ("Plan a budget: 1200 split equally over 3 teams, then one team spends 150. What does it have left?", "250"),
        ("Prove or disprove: 91 is prime. Reply prime or composite.", "composite"),
        ("Why might a clock lose 5 minutes a day? How many minutes is that over 2 weeks?", "70"),
        ("Plan it: 4 workers need 6 days. How many days do 8 equal workers need?", "3"),
        ("Why is 0.1 + 0.2 not exactly 0.3 in binary floating point? Answer yes or no: is it exact?", "no")]
(D / "eval_set.json").write_text(json.dumps([{"q": q, "a": a} for q, a in easy + hard], indent=1), encoding="utf-8")

pairs = []
for a, b, same in [("What is 15% of 200?", "What is 15% of 300?", False), ("What is 15% of 200?", "What's 15 percent of 200?", True),
                   ("Capital of France?", "What is the capital of France?", True), ("Capital of Austria?", "Capital of Australia?", False),
                   ("Convert 100 USD to INR", "Convert 100 INR to USD", False), ("How do I enable dark mode?", "How can I enable dark mode?", True),
                   ("How do I enable dark mode?", "How do I disable dark mode?", False), ("Weather in Paris today", "Weather in Paris tomorrow", False),
                   ("Who wrote Hamlet?", "Who is the author of Hamlet?", True), ("Is 91 prime?", "Is 97 prime?", False),
                   ("List files in Linux", "How to list files in Linux", True), ("Delete my account", "Do not delete my account", False)]:
    pairs.append({"cached": a, "new": b, "same_answer": same})
(D / "near_duplicates.json").write_text(json.dumps(pairs, indent=1), encoding="utf-8")
print(len(" ".join(lines).split()), len(prompts), len(easy + hard), len(pairs))
