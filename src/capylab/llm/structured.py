"""Structured-output calls: parse, validate, feed errors back, retry.

The loop is the Week-2 pattern: the model answers in JSON, Pydantic checks the
shape, a semantic validator checks the meaning, and any error is returned to
the model as a new user turn. After ``max_retries`` failed repairs the call
returns ``None`` and the caller decides what that means (e.g. skip the task).
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

from capylab.llm.base import LLMClient, LLMError, Message
from capylab.tracing import Tracer

T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_THINK_END = "</think>"


def strip_reasoning(text: str) -> str:
    """Drop a reasoning model's thinking (e.g. DeepSeek-R1) and keep the final answer.

    R1-style templates put ``<think>`` in the prompt, so a reply may hold only the closing
    tag. Everything up to the last ``</think>`` is thinking. Replies without the tag are
    returned unchanged, so non-reasoning models are unaffected. Traces keep the raw text.
    """
    if _THINK_END in text:
        return text.rsplit(_THINK_END, 1)[1]
    return text


def extract_json(text: str) -> object:
    """Parse the reply as JSON.

    Strict rules first: whole text, a fenced block, the outermost braces, the last complete
    JSON object. Only if all fail, a lenient pass repairs common format slips (see
    ``_lenient``). Any reasoning before ``</think>`` is removed first.
    """
    try:
        return _extract_strict(text)
    except json.JSONDecodeError:
        pass
    repaired = _lenient(strip_reasoning(text))
    if repaired is not None:
        return repaired
    raise json.JSONDecodeError("no JSON object found", text, 0)


def parse_quality(text: str) -> str:
    """``"strict"``, ``"repaired"`` or ``"failed"``: how ``extract_json`` read a reply.

    Used to report each model's format-error rate.
    """
    try:
        _extract_strict(text)
        return "strict"
    except json.JSONDecodeError:
        pass
    return "repaired" if _lenient(strip_reasoning(text)) is not None else "failed"


def _extract_strict(text: str) -> object:
    text = strip_reasoning(text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = _FENCE.search(text)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    last = _last_object(text)
    if last is not None:
        return last
    raise json.JSONDecodeError("no JSON object found", text, 0)


def _last_object(text: str) -> dict | None:
    """The last top-level JSON object in free text.

    Some platforms strip R1's ``</think>`` tag, so the thinking (with code drafts and
    braces) runs straight into the final JSON answer. The answer comes last.
    """
    decoder = json.JSONDecoder()
    found = None
    i = text.find("{")
    while i != -1:
        try:
            obj, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            found = obj
        i = text.find("{", end)
    return found


_JSON_ESCAPES = set('"\\/bfnrtu')


def _lenient(text: str) -> dict | None:
    """Repair common format slips in the last ``{...}`` block that can be read.

    Seen with DeepSeek-R1 as Tester (smoke test, Dec 21): ``\\n`` written between list
    items, unescaped backslashes such as ``\\d`` inside strings, raw newlines inside
    strings, and Python literals (single quotes, ``None``, ``True``). Expressions such as
    ``10**18`` or ``float('inf')`` are not evaluated: those replies stay malformed. The
    result must survive a JSON round trip, so only JSON values reach the caller.
    """
    found = None
    for start, end in _brace_spans(text):
        span = text[start:end]
        for candidate in (span, _fix_escapes(span)):
            obj = _loads_loose(candidate)
            if obj is not None:
                found = obj
                break
    return found


def _loads_loose(candidate: str) -> dict | None:
    try:
        obj = json.loads(candidate, strict=False)
    except json.JSONDecodeError:
        try:
            obj = ast.literal_eval(candidate)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            return None
    if not isinstance(obj, dict):
        return None
    try:
        return json.loads(json.dumps(obj))
    except (TypeError, ValueError):
        return None


def _brace_spans(text: str):
    """Each top-level ``{...}`` span, skipping braces inside quoted strings."""
    i, n = 0, len(text)
    while True:
        start = text.find("{", i)
        if start == -1:
            return
        depth, quote, escaped, j = 0, None, False, start
        while j < n:
            c = text[j]
            if quote:
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == quote:
                    quote = None
            elif c in "\"'":
                quote = c
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if j >= n:
            i = start + 1
            continue
        yield start, j + 1
        i = j + 1


def _fix_escapes(span: str) -> str:
    """Outside strings, turn ``\\n``/``\\t``/``\\r`` into spaces; inside double-quoted
    strings, double any backslash that does not start a valid JSON escape."""
    out, quote, i, n = [], None, 0, len(span)
    while i < n:
        c = span[i]
        if quote is None:
            if c == "\\" and i + 1 < n and span[i + 1] in "ntr":
                out.append(" ")
                i += 2
                continue
            if c == '"':
                quote = c
            out.append(c)
        else:
            if c == "\\":
                nxt = span[i + 1] if i + 1 < n else ""
                if nxt in _JSON_ESCAPES and nxt:
                    out.append(c + nxt)
                    i += 2
                    continue
                out.append("\\\\")
                i += 1
                continue
            if c == quote:
                quote = None
            out.append(c)
        i += 1
    return "".join(out)


def _format_validation_error(exc: ValidationError) -> list[str]:
    errs = []
    for e in exc.errors()[:8]:
        loc = ".".join(str(p) for p in e["loc"]) or "(root)"
        errs.append(f"{loc}: {e['msg']}")
    return errs


def _reasoning_usage(raw: dict | None) -> dict:
    """Keep provider evidence for the thinking switch without copying reasoning text."""
    info = {}
    if not raw:
        return info
    usage = raw.get("usage")
    details = usage.get("completion_tokens_details") if isinstance(usage, dict) else None
    if isinstance(details, dict) and type(details.get("reasoning_tokens")) is int:
        info["reasoning_tokens"] = details["reasoning_tokens"]
    choices = raw.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
        if isinstance(message, dict):
            info["reasoning_returned"] = bool(
                message.get("reasoning_content") or message.get("reasoning")
            )
    return info


@dataclass
class StructuredResult(Generic[T]):
    value: T | None
    attempts: int
    errors: list[list[str]] = field(default_factory=list)


def structured_call(
    client: LLMClient,
    messages: list[Message],
    model_cls: type[T],
    *,
    tracer: Tracer,
    node: str,
    temperature: float,
    max_tokens: int,
    max_retries: int,
    seed: int | None = None,
    validator: Callable[[T], list[str]] | None = None,
) -> StructuredResult[T]:
    convo = list(messages)
    all_errors: list[list[str]] = []
    for attempt in range(1, max_retries + 2):
        try:
            resp = client.complete(convo, temperature=temperature, max_tokens=max_tokens, seed=seed)
        except LLMError as exc:
            tracer.event(node, attempt=attempt, error=f"llm: {exc}")
            if exc.category == "model_mismatch":
                raise  # the provider answered with a different model: stop the run
            all_errors.append([f"llm: {exc}"])
            return StructuredResult(None, attempt, all_errors)
        tracer.meter.add(resp.input_tokens, resp.output_tokens, resp.latency_s)

        errors: list[str] = []
        value: T | None = None
        try:
            value = model_cls.model_validate(extract_json(resp.text))
        except json.JSONDecodeError as exc:
            errors = [f"reply is not valid JSON: {exc.msg}"]
        except ValidationError as exc:
            errors = _format_validation_error(exc)
        if value is not None and validator is not None:
            errors = validator(value)

        tracer.event(
            node,
            attempt=attempt,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            usage_known=resp.usage_known,
            finish_reason=resp.finish_reason,
            served_model=getattr(resp, "served_model", None),
            latency_s=round(resp.latency_s, 3),
            output=resp.text[:4000],
            errors=errors,
            **_reasoning_usage(resp.raw),
        )
        if not errors:
            return StructuredResult(value, attempt, all_errors)
        all_errors.append(errors)
        convo = [
            *convo,
            Message("assistant", resp.text),
            Message(
                "user",
                "Your reply was rejected. Fix these problems and reply with the corrected JSON only:\n- "
                + "\n- ".join(errors),
            ),
        ]
    return StructuredResult(None, max_retries + 1, all_errors)
