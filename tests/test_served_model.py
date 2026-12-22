"""The provider's reported model must match the requested one (DeepInfra forwards retired models)."""

import json
import warnings

import httpx
import pytest

from capylab.config import LLMConfig
from capylab.eval.paired import Pair
from capylab.eval.smoke_set import SMOKE_PROBLEMS
from capylab.llm.base import (
    LLMError,
    LLMResponse,
    Message,
    OpenAICompatClient,
    make_client,
    served_model_matches,
)
from capylab.tracing import Tracer


@pytest.mark.parametrize(
    "requested, served, ok",
    [
        ("ibm-granite/granite-4.2-8b", "ibm-granite/granite-4.2-8b", True),
        ("google/gemma-4-12B-it", "google/gemma-4-12b-it", True),  # case
        ("ibm-granite/granite-4.2-8b", "deepinfra/ibm-granite/granite-4.2-8b", True),  # prefix
        ("openai/gpt-oss-20b", "openai/gpt-oss-20b-2026-08-05", True),  # dated snapshot
        ("deepseek-coder:33b-instruct-q8_0", "deepseek-coder:33b-instruct-q8_0", True),
        ("ibm-granite/granite-4.2-8b", "Qwen/Qwen3.5-9B", False),  # forwarded elsewhere
        ("Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-4B", False),
        ("Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-9", False),
    ],
)
def test_served_model_matches(requested, served, ok):
    assert served_model_matches(requested, served) is ok


def test_aliases_accept_other_reported_names():
    assert served_model_matches("my-model", "vendor-internal-id", ["vendor-internal-id"])


def _client(served, mode="error", aliases=()):
    def handler(request: httpx.Request) -> httpx.Response:
        body = {"choices": [{"message": {"content": "{}"}}], "usage": {}}
        if served is not None:
            body["model"] = served
        return httpx.Response(200, json=body)

    c = OpenAICompatClient(
        "ibm-granite/granite-4.2-8b",
        "http://x/v1",
        None,
        5,
        served_model_check=mode,
        served_model_aliases=aliases,
    )
    c._http = httpx.Client(transport=httpx.MockTransport(handler))
    return c


def _ask(c):
    return c.complete([Message("user", "u")], temperature=0, max_tokens=5)


def test_mismatch_stops_by_default():
    with pytest.raises(LLMError) as exc:
        _ask(_client("Qwen/Qwen3.5-9B"))
    assert exc.value.category == "model_mismatch"
    assert "Qwen/Qwen3.5-9B" in str(exc.value) and "granite" in str(exc.value)


def test_match_records_served_model():
    r = _ask(_client("ibm-granite/granite-4.2-8b"))
    assert r.served_model == "ibm-granite/granite-4.2-8b"


def test_warn_and_off_modes():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = _ask(_client("Qwen/Qwen3.5-9B", mode="warn"))
    assert r.served_model == "Qwen/Qwen3.5-9B" and caught
    assert _ask(_client("Qwen/Qwen3.5-9B", mode="off")).served_model == "Qwen/Qwen3.5-9B"


def test_missing_model_field_is_allowed():
    assert _ask(_client(None)).served_model is None


def test_config_defaults_to_error_and_reaches_the_client():
    cfg = LLMConfig(model="ibm-granite/granite-4.2-8b", api_key_env=None, base_url="http://x/v1")
    assert cfg.served_model_check == "error"
    client = make_client(cfg)
    assert client.served_model_check == "error"


class Served:
    """Scripted client that reports a fixed served model, like the HTTP client does."""

    model = "ibm-granite/granite-4.2-8b"

    def __init__(self, served):
        self.served = served

    def complete(self, messages, **options):
        if self.served != self.model:
            raise LLMError(f"provider reports model {self.served!r}", "model_mismatch")
        return LLMResponse(
            json.dumps({"code": "def average(nums): return 0.0"}),
            1,
            1,
            0.1,
            self.model,
            served_model=self.served,
        )


def test_paired_run_stops_on_mismatch(tmp_path, sandbox):
    from capylab.config import PairedConfig

    cfg = PairedConfig(llm={"provider": "mock"}, sandbox={"backend": "subprocess"})
    pair = Pair(
        cfg,
        Served("Qwen/Qwen3.5-9B"),
        sandbox,
        Tracer(tmp_path / "t.jsonl", "r"),
        SMOKE_PROBLEMS[0],
    )
    with pytest.raises(LLMError):
        pair.run()


def test_paired_call_records_served_model(tmp_path, sandbox):
    from capylab.config import PairedConfig

    cfg = PairedConfig(
        llm={"provider": "mock"}, sandbox={"backend": "subprocess"}, refill_invalid_inputs=False
    )
    client = Served("ibm-granite/granite-4.2-8b")
    row = Pair(cfg, client, sandbox, Tracer(tmp_path / "t.jsonl", "r"), SMOKE_PROBLEMS[0]).run()
    assert row["calls"][0]["served_model"] == "ibm-granite/granite-4.2-8b"
