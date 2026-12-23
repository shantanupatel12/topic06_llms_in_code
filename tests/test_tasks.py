"""Offline unit tests; no API key needed."""
import json
import os

import pytest

os.environ["LLM_PROVIDER"] = "offline"

from src.common.tracing import redact  # noqa: E402
from src.task1_tokens.tokens import count  # noqa: E402
from src.task2_context import context  # noqa: E402
from src.task4_native_tools import native_tools as nt  # noqa: E402
from src.task5_router_cache import router_cache as rc  # noqa: E402
from src.stretch_semantic_cache.semantic_cache import evaluate  # noqa: E402


def test_count_grows_with_content():
    assert count([{"role": "user", "content": "one two three"}]) > count([{"role": "user", "content": "one"}])


def test_haystack_contains_needle_and_truncation_drops_it():
    text = context.haystack("alpha beta gamma. " * 50, 3000, 0.05)
    assert context.needle() in text
    assert context.needle() not in context.truncate(text, 500)


def test_windows_reject_bad_overlap():
    with pytest.raises(ValueError):
        context.windows("abc", size=10, overlap=10)


def test_parallel_calls_keep_their_ids():
    from src.common.tracing import Trace

    trace = Trace("t")
    result = nt.native_chat("Weather in Chennai, and what is 250 USD in INR?", trace=trace)
    assert result["max_parallel"] == 2
    asked = [c["id"] for c in trace.events[0]["message"]["tool_calls"]]
    answered = [e["tool_call_id"] for e in trace.events if e["event"] == "tool_result"]
    assert asked == answered


def test_tool_errors_are_returned_not_raised():
    for name, args in (("nope", "{}"), ("fx", "{bad"), ("fx", "{}")):
        assert "error" in json.loads(nt.execute(name, args))
    assert "error" in json.loads(nt.fx(1, "GBP", "INR"))


def test_cache_key_includes_model():
    messages = rc.messages_for("x")
    assert rc.cache_key("a", messages) != rc.cache_key("b", messages)


def test_router():
    assert rc.route(rc.messages_for("Why is the sky blue?")) == "gpt-4o"
    assert rc.route(rc.messages_for("Capital of France?")) == "gpt-4o-mini"
    assert rc.route(rc.messages_for("What is an airplane?")) == "gpt-4o-mini"


def test_cache_hit_costs_nothing():
    router = rc.CachedRouter()
    router.ask(rc.messages_for("What is the capital of France?"))
    spent = router.usd
    router.ask(rc.messages_for("What is the capital of France?"))
    assert router.hits == 1 and router.usd == spent


def test_grading_is_not_a_substring_match():
    assert rc.correct("12", "The answer is 12.")
    assert not rc.correct("12", "The answer is 120.")


def test_false_hit_rate():
    pairs = [{"same_answer": True}, {"same_answer": False}]
    assert evaluate(pairs, [0.99, 0.99], 0.9)["false_hit_rate"] == 0.5


def test_secrets_are_redacted():
    assert "sk-" not in redact("sk-abcdefgh12345678")
