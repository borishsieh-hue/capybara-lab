import json

import pytest
from scripts import pilot_generated


@pytest.mark.parametrize("smoke", [True, False])
def test_pilot_limits_after_model_profiles(tmp_path, smoke):
    plan = pilot_generated.pilot_plan(tmp_path, smoke=smoke)
    expected = {
        "gpt-oss-20b": {"reasoning_effort": "low"},
        "qwen3.5-9b": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    assert plan.keys() == expected.keys()
    for model, configs in plan.items():
        assert [cfg.uses_memory for cfg in configs] == ([False] if smoke else [False, True])
        for cfg in configs:
            assert cfg.run_dir.parent == tmp_path / model
            assert cfg.seed == 42 and cfg.mode == "pair" and cfg.sandbox.backend == "docker"
            assert not cfg.feedback.weakness_map and not cfg.feedback.score_summary
            assert cfg.llm.parameters == expected[model]
            assert cfg.llm.max_tokens == 16_384 and cfg.llm.timeout_s == 600
            assert cfg.llm.temperature == 0.7 and cfg.loop.max_repairs == 3
            assert (cfg.loop.generations, cfg.loop.tasks_per_generation) == (
                (1, 2) if smoke else (4, 5)
            )


def test_preview_is_offline(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(pilot_generated, "check", lambda *_: pytest.fail("network call"))
    monkeypatch.setattr(pilot_generated.subprocess, "run", lambda *_a, **_kw: pytest.fail("docker"))
    pilot_generated.main(["--out", str(tmp_path)])
    assert capsys.readouterr().out.count("max_tokens=16384") == 4
    assert not list(tmp_path.iterdir())


def test_resume_cannot_mix_output_limits(tmp_path):
    cfg = pilot_generated.pilot_plan(tmp_path, smoke=False)["gpt-oss-20b"][0]
    cfg.run_dir.mkdir(parents=True)
    path = cfg.run_dir / "config.yaml"
    saved = cfg.model_dump(mode="json")
    path.write_text(json.dumps(saved))
    pilot_generated.check_run(cfg)
    saved["llm"]["max_tokens"] = 4000
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="Incompatible run"):
        pilot_generated.check_run(cfg)


def test_single_model_keeps_both_conditions(tmp_path, capsys):
    pilot_generated.main(["--out", str(tmp_path), "--llm", "gpt-oss-20b"])
    preview = capsys.readouterr().out
    assert preview.count("max_tokens=16384") == 2
    assert "no-memory-no-feedback" in preview and "memory-only" in preview
    assert "qwen3.5-9b" not in preview
