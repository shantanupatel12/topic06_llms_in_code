"""Task 2: needle-in-haystack grid, truncation demo and a map-reduce fix."""
from __future__ import annotations

from src.common import config, llm
from src.common.tokenizer import encoder, n_tokens
from src.common.tracing import Trace, save_json

SIZES = (2000, 8000, 32000, 100000)
POSITIONS = (0.05, 0.5, 0.95)
CODE = "ORCHID-4417"
QUESTION = "What is the internal build code for release 7?"
# Similar facts make retrieval harder than a single unique needle.
DISTRACTORS = ["The internal build code for release 6 is ORCHID-4471.",
               "The internal build code for release 8 is ORCHARD-4417."]


def needle(code: str = CODE) -> str:
    return f"The internal build code for release 7 is {code}."


def haystack(filler: str, tokens: int, position: float, code: str = CODE) -> str:
    """Exactly-sized filler with the needle at a relative token position."""
    enc = encoder()
    base = enc.encode(filler)
    body = (base * (tokens // len(base) + 1))[:tokens]
    text_parts = []
    marks = sorted([(position, needle(code)), (0.3, DISTRACTORS[0]), (0.7, DISTRACTORS[1])])
    previous = 0
    for where, sentence in marks:
        cut = int(len(body) * where)
        text_parts += [enc.decode(body[previous:cut]), f" {sentence} "]
        previous = cut
    text_parts.append(enc.decode(body[previous:]))
    return "".join(text_parts)


def probe(text: str, code: str = CODE) -> bool:
    reply = llm.chat([{"role": "system", "content": "Answer only from the provided text."},
                      {"role": "user", "content": f"{text}\n\nQ: {QUESTION}"}])
    return code in reply.content


def truncate(text: str, budget: int) -> str:
    """Naive sliding window: keep only the most recent `budget` tokens."""
    enc = encoder()
    return enc.decode(enc.encode(text)[-budget:])


def windows(text: str, size: int = 4000, overlap: int = 200) -> list[str]:
    if not 0 <= overlap < size:
        raise ValueError("overlap must be smaller than size")
    enc = encoder()
    tokens = enc.encode(text)
    step = size - overlap
    return [enc.decode(tokens[i:i + size]) for i in range(0, max(len(tokens) - overlap, 1), step)]


def map_reduce(text: str, question: str = QUESTION) -> str:
    """Extract relevant sentences from each window, then answer from the extracts only."""
    notes = []
    for chunk in windows(text):
        reply = llm.chat([
            {"role": "system", "content": "EXTRACT every sentence that helps answer the question, "
                                          "copied exactly. If there is none, reply NONE."},
            {"role": "user", "content": f"{chunk}\nQ: {question}"}], max_tokens=200)
        if reply.content.strip().upper() != "NONE":
            notes.append(reply.content.strip())
    if not notes:
        return "Not stated."
    joined = "\n".join(dict.fromkeys(notes))
    return llm.chat([{"role": "system", "content": "Answer only from the provided text."},
                     {"role": "user", "content": f"{joined}\n\nQ: {question}"}]).content


def run(trials: int = 10) -> dict:
    trace = Trace("task2_context")
    filler = (config.DATA_DIR / "long_doc.txt").read_text(encoding="utf-8")
    grid = []
    for size in SIZES:
        for position in POSITIONS:
            found = probe(haystack(filler, size, position))
            grid.append({"size": size, "position": position, "found": found})
            trace.log("probe", **grid[-1])

    old = haystack(filler, 32000, 0.05)
    kept = truncate(old, 8000)
    truncation = {"input_tokens": n_tokens(old), "window_tokens": n_tokens(kept),
                  "needle_still_present": needle() in kept, "answered": probe(kept)}
    trace.log("truncation", **truncation)

    results = []
    for i in range(trials):
        code, position = f"ORCHID-{5000 + i * 37}", (i + 0.5) / trials
        answer = map_reduce(haystack(filler, SIZES[-1], position, code))
        results.append({"trial": i + 1, "position": position, "correct": code in answer})
        trace.log("map_reduce", answer=answer, **results[-1])
    accuracy = sum(r["correct"] for r in results) / trials
    output = {"grid": grid, "truncation": truncation, "map_reduce": results,
              "map_reduce_accuracy": accuracy, "meets_90pct": accuracy > 0.9,
              "document_words": len(filler.split())}
    save_json("task2_context.json", output)
    trace.save()
    return {"grid_found": sum(g["found"] for g in grid), "map_reduce_accuracy": accuracy}


if __name__ == "__main__":
    print(run())
