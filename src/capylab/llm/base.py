"""LLM client interface and HTTP implementations.

Both agents use the same client and the same model in the main experiment, so
that differences come from roles, permissions and memory, not model strength.
"""

from __future__ import annotations

import os
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import httpx


@dataclass(frozen=True)
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    model: str
    finish_reason: str | None = None
    usage_known: bool = True
    raw: dict | None = None
    served_model: str | None = None  # the "model" field the provider reported, if any


class LLMError(RuntimeError):
    def __init__(self, message: str, category: str = "provider"):
        super().__init__(message)
        self.category = category


class LLMClient(Protocol):
    model: str

    def complete(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        seed: int | None = None,
    ) -> LLMResponse: ...


def _api_key(env: str | None) -> str | None:
    if env is None:
        return None
    key = os.environ.get(env)
    if not key:
        raise LLMError(f"environment variable {env} is not set")
    return key


def _retry_after(response: httpx.Response, attempt: int) -> float:
    """Seconds to wait after a 429: the platform's hint, else exponential backoff (1-60 s)."""
    hint: object = response.headers.get("retry-after")
    if hint is None:
        try:
            error = response.json().get("error", {})
            hint = error.get("retry_after") if isinstance(error, dict) else None
        except (ValueError, AttributeError):
            hint = None
    try:
        wait = float(hint) if hint is not None else 2.0 ** (attempt + 1)
    except (TypeError, ValueError):
        wait = 2.0 ** (attempt + 1)
    return min(max(wait, 1.0), 60.0)


def _post(
    http: httpx.Client,
    url: str,
    body: dict,
    headers: dict,
    *,
    retry_429: int = 0,
    sleep: Callable[[float], None] | None = None,
) -> dict:
    # Never include provider errors, request headers or transport exceptions in logs.
    attempt = 0
    while True:
        try:
            response = http.post(url, json=body, headers=headers)
        except httpx.HTTPError as exc:
            raise LLMError(f"transport failure ({type(exc).__name__})", "transport") from None
        if response.status_code == 429 and attempt < retry_429:
            # Rejected, not processed (e.g. Featherless "capacity_exhausted"): safe to retry.
            (sleep or time.sleep)(_retry_after(response, attempt))
            attempt += 1
            continue
        break
    if response.status_code != 200:
        raise LLMError(f"HTTP {response.status_code}", f"http_{response.status_code}")
    try:
        data = response.json()
        if isinstance(data, dict):
            return data
    except ValueError:
        pass
    raise LLMError("invalid provider response")


def _norm_model(name: str) -> str:
    return name.strip().lower()


def served_model_matches(requested: str, served: str, aliases: list[str] | tuple = ()) -> bool:
    """True when the provider's reported model is the one we asked for.

    Tolerates case, an extra provider prefix (``deepinfra/...``) and a version or tag suffix
    (``...-2026-08-31``, ``...:latest``). Anything else, such as ``granite-4.2-8b`` answered by
    a Qwen model, is a mismatch. ``aliases`` lists other names the provider may report.
    """
    req, got = _norm_model(requested), _norm_model(served)
    if got == req or got in {_norm_model(a) for a in aliases}:
        return True
    a, b = req.rsplit("/", 1)[-1], got.rsplit("/", 1)[-1]
    return b == a or any(b.startswith(a + sep) for sep in ("-", ":", "@", "."))


def check_served_model(
    requested: str, data: dict, mode: str, aliases: list[str] | tuple = ()
) -> str | None:
    """Return the reported model; raise LLMError on a mismatch when ``mode`` is "error"."""
    served = data.get("model") if isinstance(data, dict) else None
    if not isinstance(served, str) or not served.strip() or mode == "off":
        return served if isinstance(served, str) else None
    if not served_model_matches(requested, served, aliases):
        message = f"provider reports model {served!r}, but {requested!r} was requested"
        if mode == "error":
            raise LLMError(message, "model_mismatch")
        warnings.warn(message, stacklevel=2)
    return served


def _response(data, text, model, started, finish_reason, input_key, output_key):
    if not isinstance(text, str):
        raise LLMError("invalid provider message")
    usage = data.get("usage") or {}
    known = isinstance(usage, dict) and all(
        type(usage.get(k)) is int and usage[k] >= 0 for k in (input_key, output_key)
    )
    return LLMResponse(
        text=text,
        model=model,
        latency_s=time.monotonic() - started,
        input_tokens=usage[input_key] if known else 0,
        output_tokens=usage[output_key] if known else 0,
        finish_reason=finish_reason,
        usage_known=known,
        raw=data,
        served_model=data.get("model") if isinstance(data.get("model"), str) else None,
    )


class OpenAICompatClient:
    """Any server speaking the OpenAI chat-completions API: DeepInfra, vLLM, OpenAI, Together, ..."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key_env: str | None,
        timeout_s: float,
        json_mode: bool = True,
        parameters: dict | None = None,
        retry_429: int = 0,
        served_model_check: str = "error",
        served_model_aliases: list[str] | tuple = (),
    ):
        self.model = model
        self.retry_429 = retry_429
        self.served_model_check = served_model_check
        self.served_model_aliases = tuple(served_model_aliases)
        self.base_url = base_url.rstrip("/")
        self.api_key = _api_key(api_key_env)
        self.json_mode = json_mode
        self.parameters = parameters or {}
        self._http = httpx.Client(timeout=timeout_s)

    def complete(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        seed: int | None = None,
    ) -> LLMResponse:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body: dict = {
            **self.parameters,
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            body["seed"] = seed
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        started = time.monotonic()
        data = _post(
            self._http,
            f"{self.base_url}/chat/completions",
            body,
            headers,
            retry_429=self.retry_429,
        )
        check_served_model(self.model, data, self.served_model_check, self.served_model_aliases)
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise LLMError("unexpected response shape") from None
        return _response(
            data,
            content if content is not None else "",
            self.model,
            started,
            choice.get("finish_reason"),
            "prompt_tokens",
            "completion_tokens",
        )


class AnthropicClient:
    """Anthropic Messages API."""

    URL = "https://api.anthropic.com/v1/messages"

    def __init__(
        self, model: str, api_key_env: str | None, timeout_s: float, parameters: dict | None = None
    ):
        self.model = model
        self.api_key = _api_key(api_key_env or "ANTHROPIC_API_KEY")
        self.parameters = parameters or {}
        self._http = httpx.Client(timeout=timeout_s)

    def complete(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        seed: int | None = None,
    ) -> LLMResponse:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        turns = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        body: dict = {
            **self.parameters,
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": turns,
        }
        if system:
            body["system"] = system
        headers = {
            "x-api-key": self.api_key or "",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        started = time.monotonic()
        data = _post(self._http, self.URL, body, headers)
        try:
            text = "".join(block["text"] for block in data["content"] if block["type"] == "text")
        except (KeyError, TypeError):
            raise LLMError("unexpected response shape") from None
        return _response(
            data,
            text,
            self.model,
            started,
            data.get("stop_reason"),
            "input_tokens",
            "output_tokens",
        )


def make_client(cfg) -> LLMClient:  # cfg: capylab.config.LLMConfig
    if cfg.provider != "mock" and not (cfg.model or "").strip():
        raise LLMError("set llm.model explicitly for live inference")
    if cfg.provider == "openai_compat":
        return OpenAICompatClient(
            cfg.model,
            cfg.base_url,
            cfg.api_key_env,
            cfg.timeout_s,
            cfg.json_mode,
            cfg.parameters,
            retry_429=cfg.retry_429,
            served_model_check=cfg.served_model_check,
            served_model_aliases=cfg.served_model_aliases,
        )
    if cfg.provider == "anthropic":
        return AnthropicClient(cfg.model, cfg.api_key_env, cfg.timeout_s, cfg.parameters)
    if cfg.provider == "mock":
        from capylab.llm.mock import SimulatedLLM

        return SimulatedLLM(script=cfg.mock_script)
    raise ValueError(f"unknown LLM provider {cfg.provider!r}")
