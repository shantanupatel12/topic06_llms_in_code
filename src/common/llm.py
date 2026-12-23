"""Single entry point for model calls: OpenAI or a deterministic offline simulator."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from src.common import config, offline


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class Reply:
    content: str
    prompt_tokens: int
    completion_tokens: int
    model: str
    tool_calls: list[ToolCall] = field(default_factory=list)

    @property
    def usd(self) -> float:
        return config.cost_usd(self.model, self.prompt_tokens, self.completion_tokens)

    def as_message(self) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": self.content or None}
        if self.tool_calls:
            message["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.name, "arguments": c.arguments}} for c in self.tool_calls]
        return message


@lru_cache(maxsize=1)
def client() -> Any:
    from openai import OpenAI

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set")
    return OpenAI(api_key=os.environ["OPENAI_API_KEY"],
                  base_url=os.getenv("OPENAI_BASE_URL") or None,
                  timeout=120, max_retries=8)  # retries cover rate limits on large prompts


def chat(messages: list[dict], model: str | None = None, **params: Any) -> Reply:
    model = model or config.small_model()
    params.setdefault("temperature", 0)
    if config.provider() == "offline":
        return offline.respond(messages, model, params)
    r = client().chat.completions.create(model=model, messages=messages, **params)
    message = r.choices[0].message
    calls = [ToolCall(c.id, c.function.name, c.function.arguments)
             for c in (message.tool_calls or [])]
    # Priced under the requested name; the API reports a dated snapshot name.
    return Reply(message.content or "", r.usage.prompt_tokens, r.usage.completion_tokens,
                 model, calls)


def embed(texts: list[str]) -> list[list[float]]:
    if config.provider() == "offline":
        return [offline.embed(t) for t in texts]
    r = client().embeddings.create(model=config.EMBED_MODEL, input=texts)
    return [d.embedding for d in r.data]


def parse_json(text: str) -> dict:
    return json.loads(text.strip().removeprefix("```json").removeprefix("```").removesuffix("```"))
