"""Build docs/Topic6_Project_Report.pdf. Result numbers are read from outputs/ only."""
from __future__ import annotations

import json
from datetime import date
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from src.common import config

ST = getSampleStyleSheet()
NAVY = colors.HexColor("#1F3A5F")
for name in ("Title", "Heading1", "Heading2"):
    ST[name].textColor = NAVY
S: list = []


def h(text, level=1):
    S.append(Paragraph(text, ST[f"Heading{level}"]))


def p(text):
    S.append(Paragraph(text, ST["BodyText"]))


def table(rows, widths):
    data = [[Paragraph(escape(str(c)), ST["BodyText"]) for c in row] for row in rows]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F2")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    t.spaceBefore, t.spaceAfter = 6, 8
    S.append(t)


def load(name):
    path = config.OUTPUT_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def bar_chart(name, labels, values, ylabel):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(labels, values, color="#1F3A5F")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    path = config.OUTPUT_DIR / f"{name}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    S.append(Image(str(path), width=14 * cm, height=7 * cm))


def results():
    h("5. Results")
    files = {k: load(f"{k}.json") for k in ("task1_tokens", "task2_context", "task3_sampling",
             "task4_native_tools", "task5_router_cache", "stretch_semantic_cache")}
    present = [f for f in files.values() if f]
    if not present:
        p("<b>No measured results yet.</b> Run <font face='Courier'>python run_all.py --provider "
          "openai</font>, then <font face='Courier'>python make_report.py</font>. Tables, charts "
          "and interpretation are then filled in from outputs/.")
        return
    if any(f["meta"]["provider"] == "offline" for f in present):
        p("<font color='red'><b>SIMULATED RESULTS.</b> The offline simulator produced these "
          "numbers. They test the code and say nothing about any real model.</font>")

    if files["task1_tokens"]:
        d = files["task1_tokens"]["data"]
        h("Task 1: token accounting", 2)
        table([["#", "Kind", "Predicted", "Actual", "Error %"]] +
              [[r["prompt"], r["kind"], r["predicted"], r["actual"], r["error_pct"]] for r in d["rows"]],
              [1.2, 4, 3, 3, 3])
        p(f"Mean error {d['mean_error_pct']}%, maximum {d['max_error_pct']}%. Target of 2% mean "
          f"{'met' if d['within_2pct'] else 'NOT met'}.")
        cost = load("task1_topic3_cost.json")
        if cost:
            c = cost["data"]
            p(f"Topic 3 benchmark from real usage: {c['calls']} calls, USD {c['usd']:.5f}.")
        else:
            p("Topic 3 benchmark cost: not computed (needs the Topic 3 usage log).")
    if files["task2_context"]:
        d = files["task2_context"]["data"]
        h("Task 2: context window", 2)
        found = {(g["size"], g["position"]): g["found"] for g in d["grid"]}
        sizes = sorted({s for s, _ in found})
        positions = sorted({q for _, q in found})
        table([["Tokens"] + [f"Position {q}" for q in positions]] +
              [[s] + ["found" if found[s, q] else "missed" for q in positions] for s in sizes],
              [3, 3.5, 3.5, 3.5])
        missed = sum(not v for v in found.values())
        t = d["truncation"]
        p(f"{missed} of {len(found)} direct probes missed" +
          (". No collapse was observed at these sizes, so lost-in-the-middle was not reproduced."
           if not missed else ".") +
          f" Truncation: {t['input_tokens']} tokens cut to {t['window_tokens']}; needle still "
          f"present: {t['needle_still_present']}. Map-reduce accuracy at the largest size: "
          f"{d['map_reduce_accuracy']:.0%} over {len(d['map_reduce'])} trials (target above 90% "
          f"{'met' if d['meets_90pct'] else 'NOT met'}).")
    if files["task3_sampling"]:
        d = files["task3_sampling"]["data"]
        h("Task 3: sampling", 2)
        table([["Temp", "top_p", "Unique", "Modal share", "Accuracy"]] +
              [[r["temperature"], r["top_p"], f"{r['unique']}/{r['runs']}", f"{r['modal_share']:.0%}",
                f"{r['accuracy']:.0%}"] for r in d["rows"]], [2.5, 2.5, 2.5, 3, 3])
        bar_chart("task3_unique", [f"T{r['temperature']} p{r['top_p']}" for r in d["rows"]],
                  [r["unique_rate"] for r in d["rows"]], "unique-output rate")
        p(escape(d["recommendation"]))
    if files["task4_native_tools"]:
        d = files["task4_native_tools"]["data"]
        h("Task 4: native calling vs hand-parsed JSON", 2)
        table([["Measure", "Native", "Hand-parsed"]] +
              [["Correct tool calls", f"{d['native']['reliability']:.0%}", f"{d['hand_parsed']['reliability']:.0%}"],
               ["Total tokens", d["native"]["tokens"], d["hand_parsed"]["tokens"]],
               ["Lines in the loop function", d["native"]["code_lines"], d["hand_parsed"]["code_lines"]]],
              [6, 4, 4])
        p(f"Parallel calls observed: {d['parallel_call_observed']} (largest batch "
          f"{d['max_parallel']}). Token counts are reported usage; native ones include "
          "the tool definitions. Line counts cover only the loop functions.")
    if files["task5_router_cache"]:
        d = files["task5_router_cache"]["data"]
        h("Task 5: caching and routing", 2)
        table([["Measure", "All large, no cache", "Router + cache"],
               ["Spend (USD)", f"{d['baseline']['usd']:.6f}", f"{d['routed']['usd']:.6f}"],
               ["Accuracy", f"{d['baseline']['accuracy']:.0%}", f"{d['routed']['accuracy']:.0%}"]], [5, 5, 5])
        p(f"{d['requests']} requests, {d['hits']} cache hits ({d['hit_rate']:.0%}). Spend change: "
          f"{d['saving_pct']}% saved. " + ("Accuracy was held." if d["accuracy_held"] else
          "<b>Accuracy fell, so this saving has a quality cost.</b>"))
        bar_chart("task5_spend", ["baseline", "router + cache"],
                  [d["baseline"]["usd"], d["routed"]["usd"]], "USD")
    if files["stretch_semantic_cache"]:
        h("Stretch: semantic cache", 2)
        table([["Threshold", "Hits", "False hits", "False-hit rate"]] +
              [[r["threshold"], f"{r['hits']}/{r['pairs']}", r["false_hits"], f"{r['false_hit_rate']:.0%}"]
               for r in files["stretch_semantic_cache"]["data"]], [3.5, 3.5, 3.5, 3.5])
        p("A threshold with no hits shows 0% false hits only because it never answers from cache.")


def footer(canvas, doc):
    canvas.setFont("Helvetica", 8)
    canvas.drawString(2 * cm, 1.2 * cm, "Topic 6: LLMs in Code")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")


def build():
    S.clear()
    S.extend([Spacer(1, 5 * cm), Paragraph("LLMs in Code", ST["Title"]),
              Paragraph("Tokens, context, sampling, native tool calling and cost control", ST["Heading2"]),
              Spacer(1, cm)])
    p(f"Detailed project report. Topic 6 hands-on assessment. Generated {date.today():%d %B %Y}.")
    S.append(PageBreak())
    h("1. Overview")
    p("Five experiments measure how a language model behaves when called from code, plus a "
      "semantic-cache stretch task. Each experiment writes its numbers to outputs/ and its step "
      "history to traces/.")
    h("2. Architecture and structure")
    S.append(Preformatted("run_all.py\n  -> src/task*  (experiments)\n       -> src/common/llm.py  "
                          "-> OpenAI API or offline simulator\n       -> outputs/*.json and "
                          "traces/*.json\nmake_report.py -> reads outputs/ -> this PDF", ST["Code"]))
    table([["Folder in src/", "File", "Marks", "Purpose"],
           ["task1_tokens", "tokens.py, topic3_cost.py", 15, "Predict tokens and cost"],
           ["task2_context", "context.py", 20, "Needle grid, truncation, map-reduce"],
           ["task3_sampling", "sampling.py", 15, "Temperature and top_p sweep"],
           ["task4_native_tools", "native_tools.py", 25, "Parallel tool calls"],
           ["task5_router_cache", "router_cache.py", 25, "Cache and model routing"],
           ["stretch_semantic_cache", "semantic_cache.py", "+5", "False-hit rate"]], [4.5, 4.5, 1.5, 5.5])
    p("The brief's marks table lists Reporting at 10 and Cost at 15, while its task heading lists "
      "Task 5 at 25. The task headings are shown above.")
    h("3. Method")
    for title, text in [
        ("Token accounting", "tiktoken o200k_base over role and content, plus chat framing tokens. "
         "Twenty prompts cover short, long, code, system-message and non-English text."),
        ("Context", "A synthetic document of over 10,000 words is repeated to 2k, 8k, 32k and 100k "
         "tokens, with a needle at 5%, 50% or 95% and two similar distractor facts. Truncation keeps "
         "only the latest tokens. Map-reduce extracts from 4,000-token overlapping windows, then "
         "answers from the extracts."),
        ("Sampling", "Twenty runs per setting of an open prompt and an arithmetic prompt."),
        ("Tool calling", "Ten goals run through native calling and through a hand-parsed baseline."),
        ("Cost", "100 requests drawn from 25 questions with skewed repeats. The baseline sends all "
         "to the large model without a cache. Costs use reported usage and the brief's prices.")]:
        h(title, 2)
        p(text)
    h("4. Agent loop, memory and guardrails")
    table([["Element", "Implementation"],
           ["Goal", "Answer a user request, using tools when needed"],
           ["Actions", "get_weather (stub data) and fx (fixed rates)"],
           ["Memory", "The message list, including tool results keyed by tool_call_id"],
           ["Termination", "An answer without tool calls, or 5 rounds"],
           ["Guardrails", "Unknown tool, bad arguments and unknown currency return errors; timeouts, "
                          "retries and trace redaction; cache key includes model and temperature"]], [4, 12])
    results()
    h("6. Testing")
    p("tests/test_tasks.py covers token counting, truncation, window validation, tool_call_id "
      "mapping, tool errors, cache keys, routing, cache cost, grading and false-hit rate.")
    h("7. Limitations")
    p("Token framing is an approximation for tool and non-text inputs. The context test uses "
      "synthetic filler and one trial per grid cell. Grading is pattern matching and can accept a "
      "wrong answer that mentions the expected word. The router uses keywords and length. "
      "Evaluation sets are small. Weather and exchange rates are fixed sample data.")
    h("8. Reflection")
    for para in (config.ROOT / "docs" / "reflection.md").read_text(encoding="utf-8").split("\n\n"):
        p(escape(para))
    out = config.ROOT / "docs" / "Topic6_Project_Report.pdf"
    SimpleDocTemplate(str(out), pagesize=A4, title="Topic 6 Project Report", leftMargin=2 * cm,
                      rightMargin=2 * cm).build(S, onFirstPage=footer, onLaterPages=footer)
    print(out)


if __name__ == "__main__":
    build()
