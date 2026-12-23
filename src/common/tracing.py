"""JSON traces and result files, with secret redaction."""
from __future__ import annotations

import json
import re
import time
from typing import Any

from src.common import config

SECRET = re.compile(r"(sk-[A-Za-z0-9_\-]{8,}|gsk_[A-Za-z0-9]{8,}|AIza[0-9A-Za-z_\-]{20,})")


def redact(text: str) -> str:
    return SECRET.sub("[REDACTED]", text)


def _meta() -> dict:
    return {"provider": config.provider(), "small_model": config.small_model(),
            "large_model": config.large_model()}


def save_json(name: str, data: Any) -> None:
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    body = {"meta": _meta(), "data": data}
    (config.OUTPUT_DIR / name).write_text(redact(json.dumps(body, indent=2)), encoding="utf-8")


class Trace:
    def __init__(self, name: str) -> None:
        self.name, self.events = name, []

    def log(self, event: str, **data: Any) -> None:
        self.events.append({"t": round(time.time(), 3), "event": event, **data})

    def save(self) -> None:
        config.TRACE_DIR.mkdir(exist_ok=True)
        body = {"trace": self.name, **_meta(), "events": self.events}
        (config.TRACE_DIR / f"{self.name}.json").write_text(
            redact(json.dumps(body, indent=2)), encoding="utf-8")
