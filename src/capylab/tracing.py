"""JSONL tracing: one line per node execution, plus a token meter for budgets."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_CREDENTIAL = re.compile(
    r"^(?:authorization|proxy-authorization|x-api-key|api[_-]?key|password|secret|"
    r"access_token|refresh_token|token|cookie|set-cookie|headers)$",
    re.I,
)


def sanitize(value: Any, key_env: str | None = None) -> Any:
    """Scrub structured secrets and configured key values, including echoed prompts."""
    keys = {os.getenv(name) for name in ("DEEPINFRA_API_KEY", "ANTHROPIC_API_KEY", key_env) if name}

    def clean(item):
        if isinstance(item, dict):
            return {
                k: "[REDACTED]" if _CREDENTIAL.fullmatch(str(k)) else clean(v)
                for k, v in item.items()
            }
        if isinstance(item, list | tuple):
            return [clean(v) for v in item]
        if isinstance(item, str):
            for key in keys:
                if key:
                    item = item.replace(key, "[REDACTED]")
                    escaped = json.dumps(key)[1:-1]
                    if escaped != key:
                        item = item.replace(escaped, "[REDACTED]")
            return re.sub(r"(?i)Bearer [A-Za-z0-9._~+/=-]+", "Bearer [REDACTED]", item)
        return item

    return clean(value)


@dataclass
class TokenMeter:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    latency_s: float = 0.0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, input_tokens: int, output_tokens: int, latency_s: float) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.calls += 1
        self.latency_s += latency_s


@dataclass
class Tracer:
    path: Path | None
    run_id: str
    context: dict[str, Any] = field(default_factory=dict)
    meter: TokenMeter = field(default_factory=TokenMeter)
    key_env: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def bind(self, **ctx: Any) -> None:
        self.context.update(ctx)

    def event(self, node: str, **payload: Any) -> dict[str, Any]:
        record = {
            "ts": round(time.time(), 3),
            "run": self.run_id,
            **self.context,
            "node": node,
            **payload,
        }
        record = sanitize(record, self.key_env)
        if self.path is not None:
            line = json.dumps(record, default=str, ensure_ascii=False)
            with self._lock, self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        return record


def read_trace(path: str | Path) -> list[dict[str, Any]]:
    out = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
