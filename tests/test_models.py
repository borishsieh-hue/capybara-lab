"""Model profiles: one file per model, switched with --llm, checked without paid calls."""

from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from capylab.cli import app
from capylab.config import LLMConfig, load_config
from capylab.models import apply_profile, available, check, load_profile

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def test_every_profile_is_valid():
    names = available()
    assert {"qwen3.5-9b", "granite-4.2-8b", "gpt-oss-20b", "r1-14b", "gemma-4-12b"} <= set(names)
    for name in names:
        prof = load_profile(name)
        assert prof.platform and prof.model
        assert prof.group in ("a", "b")
        LLMConfig.model_validate(prof.llm)


def test_unknown_profile_lists_the_choices():
    with pytest.raises(ValueError, match=r"available: .*r1-14b"):
        load_profile("no-such-model")


def test_profile_wins_and_parameters_do_not_leak():
    base = {"llm": {"temperature": 0.7, "max_tokens": 1500, "parameters": {"top_k": 5}}}
    merged = apply_profile(base, load_profile("r1-14b"), with_rates=True)
    llm = merged["llm"]
    assert llm["temperature"] == 0.7  # study-wide setting kept
    assert llm["max_tokens"] == 8000  # R1 needs room to think
    assert "parameters" not in llm  # Qwen's or any earlier switch must not reach R1
    assert merged["rates"] == [0.431, 1.12]
    assert "rates" not in apply_profile(base, load_profile("r1-14b"), with_rates=False)


def test_run_config_takes_a_profile():
    cfg = load_config(ROOT / "configs/04_full_system.yaml", llm="qwen3.5-9b")
    assert cfg.llm.model == "Qwen/Qwen3.5-9B"
    assert cfg.llm.api_key_env == "DEEPINFRA_API_KEY"
    assert cfg.llm.parameters == {"chat_template_kwargs": {"enable_thinking": False}}
    assert cfg.llm.max_tokens == 1500 and cfg.llm.temperature == 0.7
    plain = load_config(ROOT / "configs/04_full_system.yaml")
    assert plain.llm.model is None  # unchanged without --llm


def test_pilot_dry_run_with_profile():
    out = runner.invoke(
        app,
        ["pilot", "--config", str(ROOT / "configs/paired.yaml"), "--llm", "r1-14b", "--dry-run"],
    )
    assert out.exit_code == 0, out.output
    assert "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B" in out.output


def test_models_command_lists_profiles():
    out = runner.invoke(app, ["models"])
    assert out.exit_code == 0, out.output
    for name in ("r1-14b", "qwen3.5-9b", "gemma-4-12b"):
        assert name in out.output


def _client(status=200, ids=("deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",), seen=None):
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return httpx.Response(status, json={"data": [{"id": i} for i in ids]})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_check_finds_a_listed_model(monkeypatch):
    monkeypatch.setenv("FEATHERLESS_API_KEY", "test-key")
    seen: list = []
    result = check(load_profile("r1-14b"), client=_client(seen=seen))
    assert result.ok
    assert seen[0].method == "GET"
    assert str(seen[0].url) == "https://api.featherless.ai/v1/models"
    assert seen[0].headers["Authorization"] == "Bearer test-key"


def test_check_searches_a_partial_catalogue(monkeypatch):
    # Featherless lists only part of its catalogue unless asked with ?q=<name>.
    monkeypatch.setenv("FEATHERLESS_API_KEY", "test-key")
    seen: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        q = request.url.params.get("q")
        ids = ["deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"] if q else ["some/popular-model"]
        return httpx.Response(200, json={"data": [{"id": i} for i in ids]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert check(load_profile("r1-14b"), client=client).ok
    assert seen[1].url.params["q"] == "DeepSeek-R1-Distill-Qwen-14B"


def test_check_reports_a_retired_model(monkeypatch):
    monkeypatch.setenv("FEATHERLESS_API_KEY", "test-key")
    result = check(load_profile("r1-14b"), client=_client(ids=("some/other-model",)))
    assert not result.ok and "not in this platform's model list" in result.detail


def test_check_accepts_prefixed_ids(monkeypatch):
    monkeypatch.setenv("FEATHERLESS_API_KEY", "test-key")
    ids = ("models/deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",)
    assert check(load_profile("r1-14b"), client=_client(ids=ids)).ok


def test_check_needs_the_key(monkeypatch):
    monkeypatch.delenv("FEATHERLESS_API_KEY", raising=False)
    result = check(load_profile("r1-14b"), client=_client())
    assert not result.ok and "FEATHERLESS_API_KEY" in result.detail


def test_check_reports_a_rejected_key(monkeypatch):
    monkeypatch.setenv("FEATHERLESS_API_KEY", "bad")
    result = check(load_profile("r1-14b"), client=_client(status=401))
    assert not result.ok and "rejected" in result.detail


def test_local_server_needs_no_key():
    ids = ("deepseek-coder:33b-instruct-q8_0",)
    assert check(load_profile("deepseek-coder-33b"), client=_client(ids=ids)).ok


def test_r1_keeps_its_thinking():
    # JSON mode forces the first token to be "{", which removes R1's <think> block.
    assert load_profile("r1-14b").llm["json_mode"] is False


def test_group_b_profiles_turn_thinking_off():
    for name in ("qwen3.5-9b", "granite-4.2-8b", "gemma-4-12b-featherless"):
        kwargs = load_profile(name).llm["parameters"]["chat_template_kwargs"]
        assert kwargs == {"enable_thinking": False}, name
    # SiliconFlow takes the switch as a top-level parameter.
    assert load_profile("gemma-4-12b").llm["parameters"] == {"enable_thinking": False}


def test_featherless_profiles_retry_busy_models():
    from capylab.config import LLMConfig

    for name in ("r1-14b", "gemma-4-12b-featherless"):
        assert LLMConfig.model_validate(load_profile(name).llm).retry_429 > 0
    assert LLMConfig.model_validate(load_profile("qwen3.5-9b").llm).retry_429 == 0
