"""Sandbox interface: run untrusted code on a batch of inputs."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

HARNESS_PATH = Path(__file__).with_name("harness.py")
SENTINEL = "@@CAPYLAB_RESULT@@"


@dataclass
class CallResult:
    ok: bool
    value: Any = None
    error: str | None = None


@dataclass
class ExecResult:
    """Outcome of running one piece of code on a list of argument tuples."""

    load_error: str | None = None
    fatal_error: str | None = None  # sandbox-level failure: wall timeout, OOM kill, crash
    results: list[CallResult] = field(default_factory=list)
    wall_s: float = 0.0

    @property
    def usable(self) -> bool:
        return self.load_error is None and self.fatal_error is None


class Sandbox(Protocol):
    name: str

    def run(self, code: str, entry: str, calls: list[list[Any]]) -> ExecResult: ...


def build_job(
    code: str, entry: str, calls: list[list[Any]], per_call_timeout: float, audit: bool
) -> str:
    return json.dumps(
        {
            "code": code,
            "entry": entry,
            "calls": calls,
            "per_call_timeout": per_call_timeout,
            "audit": audit,
        }
    )


def parse_output(stdout: str, n_calls: int) -> ExecResult:
    line = next((ln for ln in reversed(stdout.splitlines()) if ln.startswith(SENTINEL)), None)
    if line is None:
        return ExecResult(fatal_error="sandbox produced no result (crash, kill or os._exit)")
    try:
        payload = json.loads(line[len(SENTINEL) :])
    except json.JSONDecodeError as exc:
        return ExecResult(fatal_error=f"malformed sandbox result: {exc}")
    res = ExecResult(load_error=payload.get("load_error"))
    for item in payload.get("results", []):
        res.results.append(
            CallResult(ok=bool(item.get("ok")), value=item.get("value"), error=item.get("error"))
        )
    if res.load_error is None and len(res.results) != n_calls:
        res.fatal_error = f"expected {n_calls} results, got {len(res.results)}"
    return res


def values_equal(a: Any, b: Any, rel_tol: float = 1e-6, abs_tol: float = 1e-9) -> bool:
    """Deep equality on harness-encoded values with float tolerance."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, int) and isinstance(b, int):
        return a == b  # exact; ints too large for a float would overflow math.isclose
    if isinstance(a, int | float) and isinstance(b, int | float):
        try:
            return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
        except OverflowError:  # a huge int against a float: no float is that close
            return False
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(
            values_equal(x, y, rel_tol, abs_tol) for x, y in zip(a, b, strict=True)
        )
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        if "__dict__" in a:
            da = {json.dumps(k, sort_keys=True): v for k, v in a["__dict__"]}
            db = {json.dumps(k, sort_keys=True): v for k, v in b["__dict__"]}
            return da.keys() == db.keys() and all(
                values_equal(da[k], db[k], rel_tol, abs_tol) for k in da
            )
        return all(values_equal(a[k], b[k], rel_tol, abs_tol) for k in a)
    return a == b


def encode_expected(value: Any) -> Any:
    """Encode a plain Python value (e.g. a TaskSpec example) the way the harness encodes returns."""
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return {"__float__": "nan"}
        if math.isinf(value):
            return {"__float__": "inf" if value > 0 else "-inf"}
        return value
    if isinstance(value, list | tuple):
        return [encode_expected(v) for v in value]
    if isinstance(value, set | frozenset):
        items = [encode_expected(v) for v in value]
        return {"__set__": sorted(items, key=lambda x: json.dumps(x, sort_keys=True))}
    if isinstance(value, dict):
        return {"__dict__": [[encode_expected(k), encode_expected(v)] for k, v in value.items()]}
    return value
