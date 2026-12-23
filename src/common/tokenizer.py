"""tiktoken wrapper. The regex fallback is for offline testing only."""
from __future__ import annotations

import re
from functools import lru_cache

from src.common import config


class _Fallback:
    """Word/punctuation splitter. NOT token accounting; refused for real runs."""

    def encode(self, text: str) -> list[str]:
        return re.findall(r"\s*\w+|\s*[^\w\s]|\s+", text)

    def decode(self, tokens: list[str]) -> str:
        return "".join(tokens)


@lru_cache(maxsize=1)
def encoder():
    try:
        import tiktoken

        return tiktoken.get_encoding("o200k_base")
    except Exception as err:
        if config.provider() != "offline":
            raise RuntimeError("tiktoken with o200k_base is required") from err
        return _Fallback()


def n_tokens(text: str) -> int:
    return len(encoder().encode(text))
