import json

import httpx
import pytest

from capylab.llm.base import AnthropicClient, LLMError, Message, OpenAICompatClient


def _mock(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_openai_compat_request_and_usage():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"a": 1}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3},
            },
        )

    c = OpenAICompatClient("m", "http://x/v1/", None, 5)
    c._http = _mock(handler)
    r = c.complete(
        [Message("system", "s"), Message("user", "u")], temperature=0.1, max_tokens=50, seed=7
    )
    assert seen["url"] == "http://x/v1/chat/completions"
    assert seen["body"]["seed"] == 7 and seen["body"]["response_format"] == {"type": "json_object"}
    assert seen["auth"] is None
    assert (r.text, r.input_tokens, r.output_tokens) == ('{"a": 1}', 12, 3)


def test_openai_compat_http_error():
    c = OpenAICompatClient("m", "http://x/v1", None, 5)
    c._http = _mock(lambda req: httpx.Response(500, text="boom"))
    with pytest.raises(LLMError):
        c.complete([Message("user", "u")], temperature=0, max_tokens=5)


def test_anthropic_system_split(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["key"] = request.headers["x-api-key"]
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 4, "output_tokens": 1},
            },
        )

    c = AnthropicClient("claude-x", None, 5)
    c._http = _mock(handler)
    r = c.complete([Message("system", "rules"), Message("user", "hi")], temperature=0, max_tokens=9)
    assert seen["body"]["system"] == "rules"
    assert seen["body"]["messages"] == [{"role": "user", "content": "hi"}]
    assert seen["key"] == "k" and r.text == "ok"


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("NOPE_KEY", raising=False)
    with pytest.raises(LLMError):
        OpenAICompatClient("m", "http://x", "NOPE_KEY", 5)
