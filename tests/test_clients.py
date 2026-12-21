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


# HTTP 429: the platform rejected the request without processing it.
BUSY = {
    "error": {
        "message": "model is temporarily at capacity. Retry in a few seconds.",
        "code": "capacity_exhausted",
        "retry_after": 2,
    }
}
OK = {"choices": [{"message": {"content": '{"a": 1}'}}], "usage": {}}


def _busy_then_ok(busy: int):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return (
            httpx.Response(429, json=BUSY) if calls["n"] <= busy else httpx.Response(200, json=OK)
        )

    return handler, calls


def test_429_stops_by_default(monkeypatch):
    monkeypatch.setattr("capylab.llm.base.time.sleep", lambda s: pytest.fail("must not wait"))
    handler, calls = _busy_then_ok(1)
    c = OpenAICompatClient("m", "http://x/v1", None, 5)
    c._http = _mock(handler)
    with pytest.raises(LLMError) as err:
        c.complete([Message("user", "u")], temperature=0, max_tokens=5)
    assert err.value.category == "http_429" and calls["n"] == 1


def test_429_retries_with_the_platform_hint(monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr("capylab.llm.base.time.sleep", waits.append)
    handler, calls = _busy_then_ok(2)
    c = OpenAICompatClient("m", "http://x/v1", None, 5, retry_429=3)
    c._http = _mock(handler)
    r = c.complete([Message("user", "u")], temperature=0, max_tokens=5)
    assert r.text == '{"a": 1}' and calls["n"] == 3 and waits == [2.0, 2.0]


def test_429_gives_up_after_the_limit(monkeypatch):
    monkeypatch.setattr("capylab.llm.base.time.sleep", lambda s: None)
    handler, calls = _busy_then_ok(10)
    c = OpenAICompatClient("m", "http://x/v1", None, 5, retry_429=2)
    c._http = _mock(handler)
    with pytest.raises(LLMError) as err:
        c.complete([Message("user", "u")], temperature=0, max_tokens=5)
    assert err.value.category == "http_429" and calls["n"] == 3


def test_other_errors_never_retry(monkeypatch):
    monkeypatch.setattr("capylab.llm.base.time.sleep", lambda s: pytest.fail("must not wait"))
    c = OpenAICompatClient("m", "http://x/v1", None, 5, retry_429=5)
    c._http = _mock(lambda req: httpx.Response(500, text="boom"))
    with pytest.raises(LLMError):
        c.complete([Message("user", "u")], temperature=0, max_tokens=5)


def test_retry_after_header_and_backoff():
    from capylab.llm.base import _retry_after

    assert _retry_after(httpx.Response(429, headers={"retry-after": "7"}), 0) == 7.0
    assert _retry_after(httpx.Response(429, json=BUSY), 0) == 2.0
    assert _retry_after(httpx.Response(429, text="busy"), 0) == 2.0
    assert _retry_after(httpx.Response(429, text="busy"), 3) == 16.0
    assert _retry_after(httpx.Response(429, headers={"retry-after": "999"}), 0) == 60.0
