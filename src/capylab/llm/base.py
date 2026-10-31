"""LLM client interface and HTTP implementations.

Both agents use the same client and the same model in the main experiment, so
that differences come from roles, permissions and memory, not model strength.
"""

from __future__ import annotations

import os
import time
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


class LLMError(RuntimeError):
    pass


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


class OpenAICompatClient:
    """Any server speaking the OpenAI chat-completions API: vLLM, Ollama, OpenAI, Together, ..."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key_env: str | None,
        timeout_s: float,
        json_mode: bool = True,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = _api_key(api_key_env)
        self.json_mode = json_mode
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
        try:
            r = self._http.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
        except httpx.HTTPError as exc:
            raise LLMError(f"request failed: {exc}") from exc
        if r.status_code != 200:
            raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as exc:
            raise LLMError(f"unexpected response shape: {str(data)[:300]}") from exc
        usage = data.get("usage") or {}
        return LLMResponse(
            text=text,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            latency_s=time.monotonic() - started,
            model=self.model,
        )


class AnthropicClient:
    """Anthropic Messages API."""

    URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str, api_key_env: str | None, timeout_s: float):
        self.model = model
        self.api_key = _api_key(api_key_env or "ANTHROPIC_API_KEY")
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
        try:
            r = self._http.post(self.URL, json=body, headers=headers)
        except httpx.HTTPError as exc:
            raise LLMError(f"request failed: {exc}") from exc
        if r.status_code != 200:
            raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        text = "".join(
            block.get("text", "")
            for block in data.get("content", [])
            if block.get("type") == "text"
        )
        usage = data.get("usage") or {}
        return LLMResponse(
            text=text,
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            latency_s=time.monotonic() - started,
            model=self.model,
        )


def make_client(cfg) -> LLMClient:  # cfg: capylab.config.LLMConfig
    if cfg.provider == "openai_compat":
        return OpenAICompatClient(cfg.model, cfg.base_url, cfg.api_key_env, cfg.timeout_s)
    if cfg.provider == "anthropic":
        return AnthropicClient(cfg.model, cfg.api_key_env, cfg.timeout_s)
    if cfg.provider == "mock":
        from capylab.llm.mock import SimulatedLLM

        return SimulatedLLM(script=cfg.mock_script)
    raise ValueError(f"unknown LLM provider {cfg.provider!r}")
