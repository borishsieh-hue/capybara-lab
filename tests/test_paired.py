"""Offline paired protocol tests. Candidate strings are hand-written fixtures."""

import csv
import json

import httpx
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from capylab.cli import app
from capylab.config import LLMConfig, PairedConfig
from capylab.eval import paired_run
from capylab.eval.heldout import HeldoutProblem
from capylab.eval.paired import Pair, public_examples
from capylab.eval.paired_metrics import summarize, usage
from capylab.eval.smoke_set import SMOKE_PROBLEMS
from capylab.llm.base import LLMError, LLMResponse, Message, make_client
from capylab.sandbox import ExecResult
from capylab.tracing import Tracer, read_trace

PROBLEM = HeldoutProblem(
    task_id="private-id",
    prompt='def f(x: int):\n    """Double a positive integer."""',
    canonical_solution="def f(x):\n    assert x > 0\n    return 2*x  # private-reference",
    entry_point="f",
    inputs=[[73119]],
)
BAD = "def f(x): return x  # private-initial"
GOOD = "def f(x): return 2*x"
GOOD_REPLY = {"code": GOOD}
MOCK = PairedConfig(
    llm={"provider": "mock"}, sandbox={"backend": "subprocess"}, expected_from="oracle"
)
TESTER = MOCK.model_copy(update={"expected_from": "tester"})


class Script:
    model = "fixture"

    def __init__(self, *replies):
        self.replies = iter(replies)
        self.seen = []

    def complete(self, messages, **options):
        self.seen.append("\n".join(m.content for m in messages))
        reply = next(self.replies)
        if isinstance(reply, BaseException):
            raise reply
        text = json.dumps(reply) if isinstance(reply, dict) else reply
        return LLMResponse(text, 10, 5, 0.25, self.model)


def test_pair_isolation_and_recovery(tmp_path, sandbox):
    script = Script({"code": BAD}, {"inputs": [[2], [-1], ["bad"], [1, 2], 0]}, {"code": GOOD})
    trace = Tracer(tmp_path / "trace.jsonl", "r")
    row = Pair(MOCK, script, sandbox, trace, PROBLEM).run()
    assert row["initial"] == BAD and row["terminal"] == GOOD
    assert row["A"] is False and row["B"] is True
    assert row["generated"] == 5 and row["valid"] == 1
    assert row["repairs"] == 1 and row["stop"] == "visible_success"
    assert len(script.seen) == 3
    assert all(
        PROBLEM.prompt in m
        and "73119" not in m
        and "private-reference" not in m
        and "private-id" not in m
        for m in script.seen
    )
    assert BAD not in script.seen[1] and BAD in script.seen[2]
    assert "expected 4" in script.seen[2] and "[-1]" not in script.seen[2]
    events = read_trace(trace.path)
    assert events[0]["snapshot"] == events[-1]["snapshot"]
    assert not any(events[0]["snapshot"].values())
    visible = [e for e in events if e["node"] == "visible"]
    assert [e["code"] for e in visible] == [BAD, GOOD]
    assert [e["outcomes"][0]["args"] for e in visible] == [[2], [2]]
    stages = [e["stage"] for e in events if e["node"] == "execution"]
    assert stages == [
        "hidden_reference",
        "tester_reference",
        "initial",
        "repair",
        "judge_A",
        "judge_B",
    ]
    totals = usage(row["calls"])
    assert totals["A_calls"] == 1 and totals["B_calls"] == totals["actual_calls"] == 3
    assert totals["actual_input_tokens"] == 30 and totals["actual_usd_est"] is None


@pytest.mark.parametrize("suite", [{"inputs": []}, {"inputs": [[-1]]}, "bad json"])
def test_no_usable_suite_keeps_initial(sandbox, suite):
    script = Script({"code": GOOD}, suite)
    row = Pair(MOCK, script, sandbox, Tracer(None, "r"), PROBLEM).run()
    assert row["stop"] == "no_usable_tests" and row["valid"] == 0
    assert row["A"] and row["B"] and row["initial"] == row["terminal"]
    assert len(script.seen) == 2 and row["repairs"] == 0


def test_hidden_pass_does_not_prevent_regression_or_stop_repairs(sandbox):
    script = Script({"code": "def f(x): return 146238"}, {"inputs": [[1]]}, *[{"code": BAD}] * 3)
    row = Pair(MOCK, script, sandbox, Tracer(None, "r"), PROBLEM).run()
    assert row["A"] and not row["B"] and row["detected"]
    assert row["repairs"] == 3 and row["stop"] == "repair_limit"
    assert len(script.seen) == 5


def test_malformed_is_one_attempt(sandbox):
    script = Script("bad", {"inputs": [[2]]}, {"code": GOOD})
    row = Pair(MOCK, script, sandbox, Tracer(None, "r"), PROBLEM).run()
    assert not row["A"] and row["B"] and row["repairs"] == 1
    assert "Write test INPUTS" in script.seen[1]
    assert "malformed solution" in script.seen[2]


def test_metrics():
    rows = [
        dict(
            status="complete",
            A=a,
            B=b,
            generated=2,
            valid=1,
            detected=True,
            wall_s=1,
            sandbox_s={},
            calls=[],
        )
        for a, b in [(False, True), (False, True), (True, False), (False, False)]
    ]
    rows += [
        dict(status=s, wall_s=1, sandbox_s={}, calls=[])
        for s in ["preparation_failure", "infrastructure_failure"]
    ]
    summary = summarize(rows, 7)
    assert summary["evaluable"] == 4 and summary["missing"] == 1
    assert summary["preparation_failures"] == summary["infrastructure_failures"] == 1
    assert summary["pass_at_1"] == 0.25 and summary["final_success"] == 0.5
    assert summary["change_pp"] == 25 and summary["recovery_rate"] == 2 / 3
    assert summary["regression_rate"] == summary["apparent_false_alarm_rate"] == 1
    assert summary["detection_rate"] == summary["nonempty_rate"] == 1
    assert summary["validity_rate"] == 0.5
    assert summarize(rows[:1], 1)["regression_rate"] is None
    assert summarize(rows[2:3], 1)["recovery_rate"] is None
    empty = summarize([], 0)
    for key in ("change_pp", "pass_at_1", "final_success", "validity_rate", "recovery_rate"):
        assert empty[key] is None
    assert summary["output_accuracy"] is None and summary["reference_rejection_rate"] is None
    own = [
        dict(
            rows[0],
            expected_checked=c,
            expected_correct=k,
            expected_on_invalid=1,
            examples_checked=e,
            reference_rejected=r,
        )
        for c, k, e, r in [(4, 3, 1, False), (2, 1, 0, False), (0, 0, 2, True)]
    ]
    summary = summarize(own, 3)
    assert summary["output_accuracy"] == 4 / 6 and summary["expected_on_invalid"] == 3
    assert summary["references_example_checked"] == 2 and summary["references_rejected"] == 1
    assert summary["reference_rejection_rate"] == 0.5


TESTER_REF = "def f(x):\n    return x * 2  # tester-reference"
EXAMPLE_PROBLEM = PROBLEM.model_copy(
    update={
        "prompt": 'def f(x: int):\n    """Double a positive integer.\n\n    >>> f(3)\n    6\n    """'
    }
)


def test_public_examples_from_doctests_and_asserts():
    prompt = (
        'def g(a, b):\n    """Add.\n    >>> g(1, 2)\n    3\n    >>> print("x")\n    x\n'
        '    assert g(2, 2) == 4\n    assert other(1) == 1\n    """'
    )
    assert public_examples(prompt, "g") == [
        "assert _capylab_same((g(1, 2)), (3))",
        "assert g(2, 2) == 4",
    ]
    assert public_examples(PROBLEM.prompt, "f") == []


def test_tester_reference_sets_expected_outputs(tmp_path, sandbox):
    script = Script(
        {"code": BAD}, {"reference": TESTER_REF, "inputs": [[2], [3], [-1]]}, GOOD_REPLY
    )
    trace = Tracer(tmp_path / "trace.jsonl", "r")
    row = Pair(TESTER, script, sandbox, trace, PROBLEM).run()
    assert not row["A"] and row["B"] and row["stop"] == "visible_success"
    assert "REFERENCE implementation" in script.seen[1]
    assert all("private-reference" not in m and "73119" not in m for m in script.seen)
    # [-1] is outside the canonical solution's precondition: the Tester's reference accepts it
    assert row["valid"] == 3 and row["expected_on_invalid"] == 1
    assert row["expected_checked"] == row["expected_correct"] == 2
    stages = [e["stage"] for e in read_trace(trace.path) if e["node"] == "execution"]
    assert stages == [
        "hidden_reference",
        "tester_reference",
        "oracle_check",
        "initial",
        "repair",
        "judge_A",
        "judge_B",
    ]


def test_wrong_tester_reference_can_cause_a_regression(sandbox):
    wrong = "def f(x):\n    return x  # mistaken reference"
    script = Script({"code": GOOD}, {"reference": wrong, "inputs": [[2]]}, {"code": BAD})
    row = Pair(TESTER, script, sandbox, Tracer(None, "r"), PROBLEM).run()
    assert row["A"] and not row["B"] and row["repairs"] == 1
    assert "expected 2" in script.seen[2]
    assert row["expected_checked"] == 1 and row["expected_correct"] == 0


@pytest.mark.parametrize(
    "reference, rejected", [(TESTER_REF, False), ("def f(x): return x+1", True)]
)
def test_reference_must_pass_public_examples(sandbox, reference, rejected):
    script = Script({"code": BAD}, {"reference": reference, "inputs": [[2]]}, GOOD_REPLY)
    # the original rule: no correction turn (corrections are tested in test_tester_fixes.py)
    cfg = TESTER.model_copy(update={"reference_retries": 0})
    row = Pair(cfg, script, sandbox, Tracer(None, "r"), EXAMPLE_PROBLEM).run()
    assert row["examples_checked"] == 1 and row["reference_rejected"] is rejected
    if rejected:
        assert row["stop"] == "reference_failed_examples" and row["valid"] == 0
        assert row["repairs"] == 0 and row["B"] == row["A"] and len(script.seen) == 2
    else:
        assert row["stop"] == "visible_success" and row["B"]


def test_missing_reference_gives_no_suite(sandbox):
    script = Script({"code": BAD}, {"inputs": [[2]]})
    row = Pair(TESTER, script, sandbox, Tracer(None, "r"), PROBLEM).run()
    assert row["stop"] == "no_usable_tests" and row["valid"] == 0 and len(script.seen) == 2


def test_archive_resume_and_no_cross_task_history(tmp_path, sandbox, monkeypatch):
    secret = "secret-fixture-value"
    monkeypatch.setenv("DEEPINFRA_API_KEY", secret)
    other = PROBLEM.model_copy(update={"task_id": "other", "prompt": "Second public problem"})
    script = Script({"code": BAD + secret}, {"inputs": []}, {"code": GOOD}, {"inputs": []})
    monkeypatch.setattr(paired_run, "load_heldout", lambda *a, **k: [PROBLEM, other])
    monkeypatch.setattr(paired_run, "make_client", lambda cfg: script)
    cfg = MOCK.model_copy(update={"rates": (1.0, 2.0)})
    out = tmp_path / "run"
    summary = paired_run.run_paired(cfg, out)
    assert summary["actual_usd_est"] == pytest.approx(80 / 1e6)
    assert summary["A_usd_est"] == pytest.approx(40 / 1e6)
    assert not any(secret in p.read_text() for p in out.iterdir())
    assert all("private-initial" not in m and PROBLEM.prompt not in m for m in script.seen[2:])
    assert len(list(csv.DictReader((out / "tasks.csv").read_text().splitlines()))) == 2
    assert json.loads((out / "manifest.json").read_text())["tasks"][0]["inputs"] == PROBLEM.inputs
    events = read_trace(out / "trace.jsonl")
    assert [e["node"] for e in events if "snapshot" in e] == ["memory_before", "memory_after"] * 2
    assert (
        sum(e["node"] == "request" for e in events)
        == sum(e["node"] == "response" for e in events)
        == 4
    )
    assert not (out / "run.db").exists()
    assert paired_run.run_paired(cfg, out, resume=True) == summary
    assert len(script.seen) == 4 and read_trace(out / "trace.jsonl") == events
    with pytest.raises(ValueError, match="changed"):
        paired_run.run_paired(MOCK, out, resume=True)
    with pytest.raises(FileExistsError):
        paired_run.run_paired(cfg, out)
    (out / "tasks.json").write_text("[]")
    with pytest.raises(ValueError, match="disagree"):
        paired_run.run_paired(cfg, out, resume=True)


def test_interrupted_call_is_not_reissued(tmp_path, monkeypatch):
    script = Script({"code": GOOD}, KeyboardInterrupt(), {"code": GOOD}, {"inputs": []})
    monkeypatch.setattr(paired_run, "make_client", lambda cfg: script)
    other = PROBLEM.model_copy(update={"task_id": "other"})
    monkeypatch.setattr(paired_run, "load_heldout", lambda *a, **k: [PROBLEM, other])
    out = tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):
        paired_run.run_paired(MOCK, out)
    result = paired_run.run_paired(MOCK, out, resume=True)
    assert result["evaluable"] == result["missing"] == 1
    assert result["actual_calls"] == len(script.seen) == 4
    assert result["actual_usd_est"] is None


def test_failure_categories(sandbox):
    script = Script(LLMError("provider"))
    trace = Tracer(None, "run")
    bad = PROBLEM.model_copy(update={"inputs": [[-1]]})
    assert Pair(MOCK, script, sandbox, trace, bad).run()["status"] == "preparation_failure"
    assert not script.seen
    assert Pair(MOCK, script, sandbox, trace, PROBLEM).run()["status"] == "infrastructure_failure"
    sandbox.run = lambda *args: ExecResult(fatal_error="docker failed to start the container")
    assert Pair(MOCK, script, sandbox, trace, PROBLEM).run()["status"] == "infrastructure_failure"


def test_cli_offline_guards(tmp_path, monkeypatch):
    runner = CliRunner()
    out = tmp_path / "run"
    config = tmp_path / "config.yaml"
    config.write_text("llm: {model: fixture}")
    args = ["pilot", "--config", str(config), "--out", str(out)]

    def forbid(*args, **kwargs):
        pytest.fail("unexpected API call")

    monkeypatch.setattr(httpx.Client, "post", forbid)
    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    assert runner.invoke(app, [*args, "--dry-run"]).exit_code == 0
    assert runner.invoke(app, args).exit_code != 0
    assert runner.invoke(app, [*args, "--allow-paid"]).exit_code != 0
    assert not out.exists()
    result = runner.invoke(app, [*args, "--mock"])
    assert result.exit_code == 0, result.output
    summary = json.loads((out / "summary.json").read_text())
    assert summary["evaluable"] == len(SMOKE_PROBLEMS)
    assert summary["recovered"] and summary["repair_calls"]
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert runner.invoke(app, [*args, "--mock", "--resume"]).exit_code == 0
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}


def test_provider_configuration_and_secret_safety(monkeypatch):
    monkeypatch.setenv("DEEPINFRA_API_KEY", "secret-value")
    client = make_client(
        LLMConfig(model="fixture", parameters={"reasoning_effort": "low"}, json_mode=False)
    )

    def handler(request):
        assert str(request.url) == "https://api.deepinfra.com/v1/openai/chat/completions"
        assert request.headers["authorization"] == "Bearer secret-value"
        body = json.loads(request.content)
        assert body["reasoning_effort"] == "low" and "response_format" not in body
        return httpx.Response(403, text="secret-value")

    client._http = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError) as err:
        client.complete([Message("user", "test")], temperature=0, max_tokens=1)
    assert "secret-value" not in str(err.value)
    assert LLMConfig(base_url="https://other.example/v1").api_key_env is None
    with pytest.raises(ValidationError):
        LLMConfig(parameters={"messages": []})
    with pytest.raises(ValidationError):
        PairedConfig(sandbox={"backend": "subprocess"})
    with pytest.raises(ValidationError):
        PairedConfig(max_repairs=4)


def test_truncated_response_missing_usage_and_redaction(tmp_path, monkeypatch, sandbox):
    monkeypatch.setenv("FIXTURE_KEY", "provider-secret")
    cfg = PairedConfig(llm={"model": "fixture", "api_key_env": "FIXTURE_KEY"})
    client = make_client(cfg.llm)
    responses = iter(
        [
            {
                "choices": [
                    {"message": {"content": json.dumps({"code": GOOD})}, "finish_reason": "length"}
                ],
                "headers": {"x-api-key": "header-secret"},
                "other": "provider-secret",
            },
            {"choices": [{"message": {"content": '{"inputs":[]}'}}]},
        ]
    )
    client._http = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=next(responses)))
    )
    trace = Tracer(tmp_path / "trace.jsonl", "run", key_env=cfg.llm.api_key_env)
    row = Pair(cfg, client, sandbox, trace, PROBLEM).run()
    assert not row["A"] and not row["B"] and row["status"] == "complete"
    assert usage(row["calls"])["actual_input_tokens"] is None
    assert "secret" not in trace.path.read_text()


def test_transport_failure_stops_and_preserves_usage(tmp_path, monkeypatch):
    other = PROBLEM.model_copy(update={"task_id": "next"})
    script = Script({"code": GOOD}, LLMError("secret", "transport"), {"code": GOOD}, {"inputs": []})
    monkeypatch.setattr(paired_run, "load_heldout", lambda *a, **k: [PROBLEM, other])
    monkeypatch.setattr(paired_run, "make_client", lambda cfg: script)
    out = tmp_path / "run"
    result = paired_run.run_paired(MOCK, out)
    assert result["infrastructure_failures"] == result["remaining"] == 1
    assert result["actual_calls"] == 2 and result["evaluable"] == 0
    assert "secret" not in (out / "trace.jsonl").read_text()
    assert "transport" in (out / "trace.jsonl").read_text()
    resumed = paired_run.run_paired(MOCK, out, resume=True)
    assert resumed["actual_calls"] == 4 and resumed["evaluable"] == 1


def test_samples_repeat_each_problem_with_a_new_seed(tmp_path, sandbox, monkeypatch):
    seeds = []

    class Seeded(Script):
        def complete(self, messages, **options):
            seeds.append(options.get("seed"))
            return super().complete(messages, **options)

    script = Seeded({"code": GOOD}, {"inputs": []}, {"code": GOOD}, {"inputs": []})
    monkeypatch.setattr(paired_run, "load_heldout", lambda *a, **k: [PROBLEM])
    monkeypatch.setattr(paired_run, "make_client", lambda cfg: script)
    cfg = MOCK.model_copy(update={"samples": 2, "seed": 7})
    out = tmp_path / "run"
    summary = paired_run.run_paired(cfg, out)
    rows = json.loads((out / "tasks.json").read_text())
    assert [(r["task"], r["sample"]) for r in rows] == [
        (f"{PROBLEM.task_id}#0", 0),
        (f"{PROBLEM.task_id}#1", 1),
    ]
    assert seeds == [7, 7, 8, 8] and summary["planned"] == 2
