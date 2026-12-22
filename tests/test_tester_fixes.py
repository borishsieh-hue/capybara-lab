"""Tester corrections (reference retries, input refill), relaxed limits and rejection logging.

Both corrections default off; the default-path tests elsewhere stay unchanged.
"""

import json
import random

import pytest
from pydantic import ValidationError

from capylab.config import PairedConfig
from capylab.diagnostics import classify_error, reason_counts, reference_error_kinds
from capylab.episode import EpisodeEnv, run_episode
from capylab.eval.heldout import HeldoutProblem
from capylab.eval.paired import Pair
from capylab.eval.paired_metrics import summarize
from capylab.llm.base import LLMResponse
from capylab.memory.retrieval import make_embedder
from capylab.memory.store import RunStore
from capylab.schemas import TaskSpec
from capylab.tracing import Tracer, read_trace
from tests.conftest import sim_config


class Script:
    model = "fixture"

    def __init__(self, *replies):
        self.replies = iter(replies)
        self.seen = []

    def complete(self, messages, **options):
        self.seen.append("\n".join(m.content for m in messages))
        reply = next(self.replies)
        return LLMResponse(json.dumps(reply), 10, 5, 0.1, self.model)


# ---------------------------------------------------------------- diagnostics and limits


def test_classify_error():
    assert classify_error("timeout") == "timeout"
    assert classify_error("ValueError: invalid literal") == "ValueError"
    assert classify_error("RecursionError") == "RecursionError"
    assert classify_error("reference: TypeError: bad") == "TypeError"
    assert classify_error(None) == "unknown"
    assert reason_counts(["timeout", "KeyError: 'a'", "timeout"]) == {"timeout": 2, "KeyError": 1}
    kinds = reference_error_kinds(
        [
            "reference returns 2 on example 1 but the example expects 2.5",
            "reference raised on example 0: ValueError: empty",
            "reference solution failed to run: SyntaxError: x",
        ]
    )
    assert kinds == {"mismatch": 1, "raised:ValueError": 1, "failed_to_run": 1}


def test_relaxed_field_limits(task):
    data = task.model_dump()
    TaskSpec.model_validate({**data, "description": "d" * 1200, "rationale": "r" * 400})
    with pytest.raises(ValidationError):
        TaskSpec.model_validate({**data, "description": "d" * 1201})
    with pytest.raises(ValidationError):
        TaskSpec.model_validate({**data, "rationale": "r" * 401})
    ex = {**data["examples"][0], "why": "w" * 240}
    TaskSpec.model_validate({**data, "examples": [ex, data["examples"][1]]})


# ---------------------------------------------------------------- generation loop


def _env(tmp_path, client, sandbox, **loop):
    cfg = sim_config(tmp_path, memory={"retrieval": "none"}, loop=loop)
    store = RunStore(tmp_path / "run.db")
    tracer = Tracer(tmp_path / "trace.jsonl", "r")
    return EpisodeEnv(
        cfg=cfg,
        client=client,
        sandbox=sandbox,
        store=store,
        tracer=tracer,
        embedder=make_embedder("hashing"),
        rng=random.Random(0),
        generation=1,
        memory=[],
        weakness_map="(hidden)",
        last_generation="(hidden)",
        difficulty_range=(1, 5),
        previous_difficulty=None,
        recent_titles=[],
    ), tracer


def _bad(task):
    """Same task, but the second example expects the wrong value."""
    data = task.model_dump()
    data["examples"][1]["expected"] = 6.0
    return data


GOOD_CODE = {
    "code": "def parse_money(text):\n"
    "    t = text.strip().replace('$', '').replace(',', '')\n"
    "    return float(t) if t else 0.0\n",
    "cited_lessons": [],
    "notes": "",
}


def test_corrections_are_on_by_default():
    cfg = sim_config("/tmp")
    assert cfg.loop.reference_retries == 1 and cfg.loop.refill_invalid_inputs is True
    assert cfg.loop.input_shape_hint is True
    paired = PairedConfig(llm={"provider": "mock"}, sandbox={"backend": "subprocess"})
    assert paired.reference_retries == 1 and paired.refill_invalid_inputs is True
    assert paired.input_shape_hint is True


def test_loop_switched_off_discards_task_without_retry(tmp_path, sandbox, task):
    script = Script(_bad(task))
    env, tracer = _env(tmp_path, script, sandbox, reference_retries=0)
    state = run_episode(env)
    assert state["end_reason"] == "task_invalid"
    assert state["reference_retries"] == 0
    assert len(script.seen) == 1
    nodes = [e["node"] for e in read_trace(tracer.path)]
    assert "reference_retry" not in nodes
    rejected = [e for e in read_trace(tracer.path) if e["node"] == "task_rejected"]
    assert rejected and rejected[0]["stage"] == "reference"
    check = next(e for e in read_trace(tracer.path) if e["node"] == "check_reference")
    assert check["kinds"] == {"mismatch": 1}


def test_loop_reference_retry_fixes_task(tmp_path, sandbox, task):
    script = Script(
        _bad(task),
        task.model_dump(),  # corrected task
        GOOD_CODE,
        {"inputs": [["$3"], ["$1,000"]], "targets": ["parsing", "parsing"]},
    )
    env, tracer = _env(tmp_path, script, sandbox, reference_retries=2)
    state = run_episode(env)
    assert state["end_reason"] == "solved"
    assert state["reference_retries"] == 1
    assert "but the example expects 6.0" in script.seen[1]
    retries = [e for e in read_trace(tracer.path) if e["node"] == "reference_retry"]
    assert [r["outcome"] for r in retries] == ["fixed"]


def test_loop_refill_replaces_invalid_inputs(tmp_path, sandbox, task):
    script = Script(
        task.model_dump(),
        GOOD_CODE,
        # "abc" makes the reference raise ValueError; it should be replaced
        {"inputs": [["$3"], ["abc"]], "targets": ["parsing", "parsing"]},
        {"inputs": [["$7"]], "targets": ["parsing"]},
    )
    env, tracer = _env(tmp_path, script, sandbox, refill_invalid_inputs=True)
    state = run_episode(env)
    assert state["inputs"] == [["$3"], ["$7"]]
    assert state["refill"]["replaced"] == 1 and state["refill"]["valid"] == 1
    assert "'abc'" in script.seen[3] and "ValueError" in script.seen[3]
    expected = next(e for e in read_trace(tracer.path) if e["node"] == "expected")
    assert expected["n_invalid"] == 1 and expected["reasons"] == {"ValueError": 1}


def test_loop_refill_off_keeps_invalid_inputs(tmp_path, sandbox, task):
    script = Script(
        task.model_dump(),
        GOOD_CODE,
        {"inputs": [["$3"], ["abc"]], "targets": ["parsing", "parsing"]},
    )
    env, _ = _env(tmp_path, script, sandbox, refill_invalid_inputs=False)
    state = run_episode(env)
    assert state["inputs"] == [["$3"], ["abc"]]
    assert "refill" not in state
    assert len(script.seen) == 3


# ---------------------------------------------------------------- paired protocol

PROBLEM = HeldoutProblem(
    task_id="p",
    prompt='def f(x: int):\n    """Double x.\n\n    >>> f(2)\n    4\n    """',
    canonical_solution="def f(x):\n    return 2*x",
    entry_point="f",
    inputs=[[5]],
)
GOOD = "def f(x):\n    return 2*x"
WRONG = "def f(x):\n    return x + 1"
BASE = PairedConfig(
    llm={"provider": "mock"},
    sandbox={"backend": "subprocess"},
    reference_retries=0,
    refill_invalid_inputs=False,
    input_shape_hint=False,
)


def test_paired_switched_off_logs_rejection_reasons(tmp_path, sandbox):
    script = Script({"code": GOOD}, {"reference": GOOD, "inputs": [[1], [1, 2], ["s"], [1], [3]]})
    row = Pair(BASE, script, sandbox, Tracer(tmp_path / "t.jsonl", "r"), PROBLEM).run()
    assert row["generated"] == 5 and row["valid"] == 2
    assert row["rejected_arg_count"] == 1
    assert row["rejected_type"] == 1
    assert row["rejected_duplicate"] == 1
    assert "reference_retries" not in row and "refill_generated" not in row
    s = summarize([row], 1)
    assert s["rejected_reasons"] == {"arg_count": 1, "type": 1, "duplicate": 1}
    assert s["reference_retries"] == 0 and s["refill_generated"] == 0


def test_paired_reference_retry(tmp_path, sandbox):
    cfg = BASE.model_copy(update={"reference_retries": 1})
    script = Script(
        {"code": GOOD},
        {"reference": WRONG, "inputs": [[1], [3]]},
        {"reference": GOOD},
    )
    row = Pair(cfg, script, sandbox, Tracer(tmp_path / "t.jsonl", "r"), PROBLEM).run()
    assert row["reference_retries"] == 1
    assert row["reference_rejected"] is False and row["valid"] == 2
    fix_prompt = script.seen[2]
    assert "f(2)" in fix_prompt and "x + 1" in fix_prompt
    assert "[5]" not in fix_prompt  # the hidden input never reaches the Tester
    assert all(c["role"] in ("initial", "tester") for c in row["calls"])
    s = summarize([row], 1)
    assert s["reference_retries"] == 1 and s["references_fixed"] == 1


def test_paired_refill(tmp_path, sandbox):
    cfg = BASE.model_copy(update={"refill_invalid_inputs": True})
    script = Script(
        {"code": GOOD},
        {"reference": GOOD, "inputs": [[1, 2], ["s"]]},  # nothing usable
        {"inputs": [[4], [6]]},
    )
    row = Pair(cfg, script, sandbox, Tracer(tmp_path / "t.jsonl", "r"), PROBLEM).run()
    assert row["valid"] == 2 and row["refill_valid"] == 2
    assert row["generated"] == 4 and row["refill_generated"] == 2
    refill_prompt = script.seen[2]
    assert "wrong number of arguments" in refill_prompt and "wrong type" in refill_prompt
    assert "[5]" not in refill_prompt  # the hidden input never reaches the Tester


# ---------------------------------------------------------------- input format hint


def test_input_shape_note_wraps_list_arguments():
    from capylab.agents.prompts import input_shape_note, signature_params

    params = signature_params('def average(nums: list) -> float:\n    """Mean."""', "average")
    note = input_shape_note("average", params)
    assert "[[[1, 2, 3]], [[]]]" in note and "wrapped twice" in note
    two = input_shape_note("safe_ratio", [("a", "float"), ("b", "float")])
    assert "exactly 2 values, in that order" in two and "wrapped twice" not in two
    assert signature_params("not python", "f") is None


def test_paired_prompt_includes_shape_hint_only_when_on(tmp_path, sandbox):
    on = BASE.model_copy(update={"input_shape_hint": True})
    for cfg, present in ((on, True), (BASE.model_copy(update={"input_shape_hint": False}), False)):
        script = Script({"code": GOOD}, {"reference": GOOD, "inputs": [[1]]})
        Pair(cfg, script, sandbox, Tracer(tmp_path / "t.jsonl", "r"), PROBLEM).run()
        assert ("Input format: f(x: int) takes 1 argument" in script.seen[1]) is present
        assert "Input format" not in script.seen[0]  # never in the Coder's prompt


def test_loop_attack_prompt_includes_shape_hint(tmp_path, sandbox, task):
    script = Script(
        task.model_dump(),
        GOOD_CODE,
        {"inputs": [["$3"]], "targets": ["parsing"]},
    )
    env, _ = _env(tmp_path, script, sandbox)
    run_episode(env)
    assert "Input format: parse_money(text: str) takes 1 argument" in script.seen[2]


def test_input_shape_note_uses_placeholders_without_annotations():
    from capylab.agents.prompts import input_shape_note

    note = input_shape_note("minPath", [("grid", None), ("k", None)])
    assert "[<grid>, <k>]" in note and "exactly 2 values" in note
    assert "for example [[1, 2, 3]]" in note  # generic list hint, no guessed value
