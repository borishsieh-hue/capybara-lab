"""Structured-output calls: parse, validate, feed errors back, retry.

The loop is the Week-2 pattern: the model answers in JSON, Pydantic checks the
shape, a semantic validator checks the meaning, and any error is returned to
the model as a new user turn. After ``max_retries`` failed repairs the call
returns ``None`` and the caller decides what that means (e.g. skip the task).
"""

from __future__ import annotations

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
    """Parse the reply as JSON: whole text, else a fenced block, else the outermost braces,
    else the last complete JSON object in the text.

    Any reasoning before ``</think>`` is removed first (see ``strip_reasoning``).
    """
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
    braces) runs straight into the final JSON answer. The answer comes last. Only reached
    when the earlier rules fail, so replies they already parse are unaffected.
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


def _format_validation_error(exc: ValidationError) -> list[str]:
    errs = []
    for e in exc.errors()[:8]:
        loc = ".".join(str(p) for p in e["loc"]) or "(root)"
        errs.append(f"{loc}: {e['msg']}")
    return errs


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
            latency_s=round(resp.latency_s, 3),
            output=resp.text[:4000],
            errors=errors,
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
