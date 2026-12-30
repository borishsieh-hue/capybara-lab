"""Memory building over a stream of benchmark problems (capylab stream)."""

import json

import pytest

from capylab.config import PairedConfig, StreamConfig
from capylab.eval.frozen_memory import load_snapshot
from capylab.eval.memory_stream import run_stream
from tests.test_livecodebench import BAD_STDIN, GOOD_STDIN, REF_STDIN, stdin_record
from tests.test_paired import Script

BASE = PairedConfig(
    llm={"provider": "mock"}, sandbox={"backend": "subprocess"}, expected_from="tester"
)
INPUTS = {"reference": REF_STDIN, "inputs": [["2 2\n"], ["3 4\n"], ["5 5\n"]]}
L1 = {
    "lessons": [
        {
            "text": "When integers share one line, Split the input once and map to int, "
            "because tokens may be separated by any whitespace.",
            "skill": "parsing",
        }
    ]
}
L2 = {
    "lessons": [
        {
            "text": "When values may be negative, probe inputs with negative numbers, "
            "because sign handling breaks absolute-value shortcuts.",
            "skill": "edge_cases",
        }
    ]
}
L3 = {
    "lessons": [
        {
            "text": "When the statement asks for a sum, check the operator in the formula, "
            "because a product passes inputs like 2 2.",
            "skill": "reading",
        }
    ]
}
L4 = {
    "lessons": [
        {
            "text": "When a sum is asked, use inputs where a product and a sum differ, "
            "because 2 2 gives 4 either way.",
            "skill": "tests",
        }
    ]
}


def _cfg(tmp_path, **stream):
    rows = [stdin_record("2025-01-20", "second"), stdin_record("2025-01-10", "first")]
    (tmp_path / "test5.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    # model_copy skips the Docker-only check for non-smoke sources (tests use subprocess)
    return BASE.model_copy(
        update={
            "source": f"livecodebench:{tmp_path}:2025-01-01:2025-01-31",
            "stream": StreamConfig(**stream),
        }
    )


def test_stream_writes_lessons_oldest_first_and_later_problems_read_them(tmp_path, sandbox):
    cfg = _cfg(tmp_path)
    script = Script(
        # problem "first": solved at once -> Coder success lesson, Tester no-kill lesson
        {"code": GOOD_STDIN}, INPUTS, L1, L2,
        # problem "second": BAD fails 2 of 3 visible tests, repaired -> failure + kill lessons
        {"code": BAD_STDIN}, INPUTS, {"code": GOOD_STDIN}, L3, L4,
    )  # fmt: skip
    out = tmp_path / "run"
    summary = run_stream(cfg, out, client=script)
    rows = json.loads((out / "stream.json").read_text())
    assert [r["task"] for r in rows] == ["atcoder/first", "atcoder/second"]
    assert rows[0]["judged"] == "solved" and rows[0]["memory_size"] == 0
    assert [w["outcome"] for w in rows[0]["lessons"]] == ["solved", "solved"]
    assert rows[1]["judged"] == "failed" and rows[1]["memory_size"] == 2
    assert [w["outcome"] for w in rows[1]["lessons"]] == ["coder_failed", "tester_kill"]
    assert rows[1]["A"] is False and rows[1]["B"] is True
    # the second problem's Coder saw the first problem's lesson; reflection saw no hidden test
    second_initial = script.seen[4]
    assert "Split the input once" in second_initial
    assert all("10 20" not in m and "-4 4" not in m for m in script.seen)
    assert "FIRST solution failed" in script.seen[7] and "exposed a bug" in script.seen[8]
    assert summary["lessons"] == 4 and summary["final_solved"] == 2
    assert summary["lessons_by_source"] == {
        "coder:solved": 1, "tester:solved": 1, "coder:coder_failed": 1, "tester:tester_kill": 1,
    }  # fmt: skip
    # the run directory works as a condition C memory run
    assert len(load_snapshot(out, 2)) == 4 and len(load_snapshot(out, 1)) == 2


def test_tester_judge_counts_false_successes(tmp_path, sandbox):
    cfg = _cfg(tmp_path)
    # right for non-negative input only: passes every visible test, fails the hidden "-4 4"
    sloppy = (
        "def solve(stdin):\n    a, b = map(int, stdin.split())\n    return str(abs(a) + abs(b))\n"
    )
    script = Script({"code": sloppy}, INPUTS, L1, L2, {"code": sloppy}, INPUTS, L3, L4)
    summary = run_stream(cfg, tmp_path / "run", client=script)
    assert summary["judged_solved"] == 2 and summary["judged_solved_but_wrong"] == 2


def test_hidden_judge_uses_hidden_results(tmp_path, sandbox):
    cfg = _cfg(tmp_path, judge="hidden")
    sloppy = (
        "def solve(stdin):\n    a, b = map(int, stdin.split())\n    return str(abs(a) + abs(b))\n"
    )
    script = Script({"code": sloppy}, INPUTS, L3, L2, {"code": sloppy}, INPUTS, L3, L4)
    rows_summary = run_stream(cfg, tmp_path / "run", client=script)
    rows = json.loads((tmp_path / "run" / "stream.json").read_text())
    assert [r["judged"] for r in rows] == ["failed", "failed"]
    assert rows_summary["judged_failed"] == 2


def test_dedup_skips_a_repeated_lesson(tmp_path, sandbox):
    cfg = _cfg(tmp_path, write_dedup=0.95)
    script = Script({"code": GOOD_STDIN}, INPUTS, L1, L2, {"code": GOOD_STDIN}, INPUTS, L1, L2)
    summary = run_stream(cfg, tmp_path / "run", client=script)
    assert summary["lessons"] == 2 and summary["duplicates_skipped"] == 2


def test_resume_continues_and_paid_runs_need_permission(tmp_path, sandbox):
    cfg = _cfg(tmp_path)
    out = tmp_path / "run"
    first = Script({"code": GOOD_STDIN}, INPUTS, L1, L2, RuntimeError("stop"))
    with pytest.raises(RuntimeError):
        run_stream(cfg, out, client=first)
    assert len(json.loads((out / "stream.json").read_text())) == 1
    rest = Script({"code": BAD_STDIN}, INPUTS, {"code": GOOD_STDIN}, L3, L4)
    summary = run_stream(cfg, out, resume=True, client=rest)
    assert summary["problems"] == 2 and summary["lessons"] == 4
    live = cfg.model_copy(update={"llm": cfg.llm.model_copy(update={"provider": "openai"})})
    with pytest.raises(ValueError, match="allow-paid"):
        run_stream(live, tmp_path / "other")


def test_cli_window_replaces_the_date_range(tmp_path):
    from typer.testing import CliRunner

    from capylab.cli import app

    cfg = tmp_path / "s.yaml"
    cfg.write_text("source: humaneval+\nexpected_from: tester\n")
    result = CliRunner().invoke(
        app,
        [
            "stream",
            "--config",
            str(cfg),
            "--out",
            str(tmp_path / "o"),
            "--window",
            "2025-01-01:2025-01-31",
        ],
    )
    assert result.exit_code != 0 and "livecodebench source" in result.output


def _cfg_examples(tmp_path, **stream):
    cfg = _cfg(tmp_path, examples_fallback=True, examples_gate=True, **stream)
    return cfg.model_copy(update={"reference_retries": 0})


def test_examples_judge_the_coder_when_the_tester_gives_no_verdict(tmp_path, sandbox):
    rejected = {"reference": BAD_STDIN, "inputs": [["2 2\n"], ["3 4\n"]]}  # fails "1 2" -> "3"
    script = Script(
        {"code": GOOD_STDIN}, rejected, L1, L2,  # first: passes the statement's example
        {"code": BAD_STDIN}, rejected, L3, L4,  # second: fails it
    )  # fmt: skip
    out = tmp_path / "run"
    summary = run_stream(_cfg_examples(tmp_path), out, client=script)
    rows = json.loads((out / "stream.json").read_text())
    assert [r["reference_rejected"] for r in rows] == [True, True]
    assert [r["judged"] for r in rows] == ["solved", "failed"]
    assert [r["judged_by"] for r in rows] == ["examples", "examples"]
    assert [w["outcome"] for w in rows[1]["lessons"]] == ["coder_failed", "rejected"]
    coder_reflection = next(m for m in script.seen if "FIRST solution failed" in m)
    assert "Worked examples checked" in coder_reflection and "10 20" not in coder_reflection
    assert summary["judged_by"]["examples"] == dict(
        problems=2, solved_but_wrong=0, failed_but_right=0
    )


def test_examples_gate_overrules_a_tester_success(tmp_path, sandbox):
    # right on the Tester's inputs, wrong on the statement's example "1 2"
    tricky = (
        "def solve(stdin):\n    a, b = map(int, stdin.split())\n"
        "    return '0' if (a, b) == (1, 2) else str(a + b)\n"
    )
    script = Script({"code": tricky}, INPUTS, L1, L2, {"code": GOOD_STDIN}, INPUTS, L3, L4)
    out = tmp_path / "run"
    run_stream(_cfg_examples(tmp_path), out, client=script)
    rows = json.loads((out / "stream.json").read_text())
    assert rows[0]["visible_first_pass"] is True
    assert rows[0]["judged"] == "failed" and rows[0]["judged_by"] == "tester+examples"
    assert rows[1]["judged"] == "solved" and rows[1]["judged_by"] == "tester+examples"


def test_lessons_not_in_the_required_form_are_rejected(tmp_path, sandbox):
    vague = {"lessons": [{"text": "Check edge cases carefully.", "skill": "general"}]}
    script = Script({"code": GOOD_STDIN}, INPUTS, vague, L2, {"code": GOOD_STDIN}, INPUTS, L1, L2)
    summary = run_stream(_cfg(tmp_path), tmp_path / "run", client=script)
    assert summary["lessons"] == 3 and summary["lessons_rejected_form"] == 1
    assert "When <a feature" in script.seen[2] and "competent programmer" in script.seen[2]
