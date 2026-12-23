# Topic 6: LLMs in Code

## Layout
```
src/common/                  model client, tokenizer, traces, offline simulator
src/task1_tokens/            tokens.py, topic3_cost.py
src/task2_context/           context.py
src/task3_sampling/          sampling.py
src/task4_native_tools/      native_tools.py
src/task5_router_cache/      router_cache.py
src/stretch_semantic_cache/  semantic_cache.py
data/  tests/  traces/  outputs/  docs/
```

## Setup and run (Python 3.10 to 3.13)
```powershell
$env:OPENAI_API_KEY="your_key"
powershell -ExecutionPolicy Bypass -File .\run.ps1
```
macOS/Linux:
```bash
pip install -r requirements.txt && python -m pytest -q
export OPENAI_API_KEY=your_key
python run_all.py --provider openai && python make_report.py
```
The full run makes roughly 800 calls, including large prompts. At the brief's prices expect well
under USD 1; check your balance and rate limits first.

`python run_all.py --provider offline` needs no key. Its results are **simulated**.

| Task | Command (set `LLM_PROVIDER=openai` first) |
|---|---|
| 1 | `python -m src.task1_tokens.tokens` |
| 1 (Topic 3 cost) | `python -m src.task1_tokens.topic3_cost data/topic3_usage.csv` |
| 2 | `python -m src.task2_context.context` |
| 3 | `python -m src.task3_sampling.sampling` |
| 4 | `python -m src.task4_native_tools.native_tools` |
| 5 | `python -m src.task5_router_cache.router_cache` |
| Stretch | `python -m src.stretch_semantic_cache.semantic_cache` |

The Topic 3 CSV header is `model,prompt_tokens,completion_tokens`. `run_all.py` clears `outputs/`,
so run the Topic 3 cost command after it, then `make_report.py`.

## Demo video order
Folder layout, tests, run, token table, context grid, sampling table, the trace with two tool calls,
spend and accuracy, false-hit rate, limitations.

## Reflection
This project treats a language model as a component whose behaviour has to be measured. Each experiment records numbers and a trace, so a claim can be checked against a file.

Token counting showed why character-based guesses are not accounting. A real tokenizer plus the chat framing overhead is needed, and the reported usage remains the source of truth for cost. An estimate made before the call can only bound the output side.

For context, a larger window is not the same as reliable recall. Plain truncation is cheap but silently removes early facts. A sliding window is only useful if what leaves it is not needed later, which an agent cannot assume. Map-reduce reads every window, at the price of more calls and possible loss when a fact depends on several parts of the document.

For tool calling, the native interface removes the fragile step of extracting JSON from prose and links every result to its request through tool_call_id. The loop still has to validate arguments, answer every call, including failed ones, and stop after a fixed number of rounds.

Caching and routing need an accuracy check beside the spend figure. A cache key must include the model and settings. A semantic cache is riskier than an exact cache, because questions that look alike can need different answers, so its false-hit rate matters more than its hit rate.

The main limits are small evaluation sets, pattern-based grading and synthetic filler text. Next I would repeat each context cell several times, use a larger labelled evaluation set, report confidence intervals, and train the router on observed errors instead of keywords. For agent decisions I expect low temperature to be the safer default, but the sampling table from the real run should decide it, not habit.
