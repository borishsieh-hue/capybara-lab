"""Optional lesson sources: solved tasks (reflect_on_success) and rejected tasks (reflect_on_rejected).

Both switches default off, and with them off reflection is exactly the original failure rule.
"""

import importlib.util
import json
import random
from pathlib import Path

from typer.testing import CliRunner

from capylab.cli import app
from capylab.episode import EpisodeEnv, run_episode
from capylab.memory.curator import has_evidence
from capylab.memory.retrieval import make_embedder
from capylab.memory.store import RunStore
from capylab.schemas import Lesson
from capylab.tracing import Tracer, read_trace
from tests.conftest import sim_config
from tests.test_tester_fixes import GOOD_CODE, Script, _bad

ATTACK = {"inputs": [["$3"], ["$1,000"]], "targets": ["parsing", "parsing"]}
CODER_LESSON = {"lessons": [{"text": "Strip symbols before converting.", "skill": "parsing"}]}
TESTER_LESSON = {"lessons": [{"text": "Probe inputs with only separators.", "skill": "parsing"}]}


def _env(tmp_path, client, sandbox, **loop):
    cfg = sim_config(tmp_path, memory={"retrieval": "relevant"}, loop=loop)
    store = RunStore(tmp_path / "run.db")
    tracer = Tracer(tmp_path / "trace.jsonl", "r")
    env = EpisodeEnv(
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
    )
    return env, store, tracer


def _lessons(store):
    with store.tx() as c:
        rows = c.execute("SELECT author, text, evidence FROM lessons").fetchall()
    return [(a, t, json.loads(e)) for a, t, e in rows]


def test_switches_default_off():
    cfg = sim_config("/tmp")
    assert cfg.loop.reflect_on_success is False
    assert cfg.loop.reflect_on_rejected is False
    assert cfg.loop.success_min_tests == 3


def test_default_rule_writes_nothing_on_a_solved_task(tmp_path, sandbox, task):
    script = Script(task.model_dump(), GOOD_CODE, ATTACK)
    env, store, tracer = _env(tmp_path, script, sandbox)
    state = run_episode(env)
    assert state["end_reason"] == "solved"
    assert len(script.seen) == 3  # no reflection call
    assert _lessons(store) == []
    reflect = next(e for e in read_trace(tracer.path) if e["node"] == "reflect")
    assert reflect["proposed"] == [] and "sources" not in reflect


def test_solved_task_writes_coder_and_tester_lessons(tmp_path, sandbox, task):
    script = Script(task.model_dump(), GOOD_CODE, ATTACK, CODER_LESSON, TESTER_LESSON)
    env, store, tracer = _env(
        tmp_path, script, sandbox, reflect_on_success=True, success_min_tests=2
    )
    state = run_episode(env)
    assert state["end_reason"] == "solved"
    coder_prompt, tester_prompt = script.seen[3], script.seen[4]
    assert "FIRST solution passed all 2" in coder_prompt
    assert "def parse_money" in coder_prompt  # the Coder sees its own solution
    assert "exposed no weakness" in tester_prompt and "'$1,000'" in tester_prompt
    assert "reference_solution" not in tester_prompt
    assert "CONCRETE" in coder_prompt and "CONCRETE" in tester_prompt
    lessons = _lessons(store)
    assert sorted(a for a, _, _ in lessons) == ["coder", "tester"]
    for _, _, ev in lessons:
        assert ev["outcome"] == "solved" and ev["valid_tests"] == 2
        assert ev["first_pass_rate"] == 1.0
    reflect = next(e for e in read_trace(tracer.path) if e["node"] == "reflect")
    assert sorted(reflect["sources"].values()) == ["solved", "solved"]


def test_too_few_tests_is_not_a_trusted_success(tmp_path, sandbox, task):
    script = Script(task.model_dump(), GOOD_CODE, ATTACK)
    env, store, _ = _env(tmp_path, script, sandbox, reflect_on_success=True, success_min_tests=3)
    run_episode(env)
    assert len(script.seen) == 3
    assert _lessons(store) == []


def test_rejected_task_writes_a_tester_lesson(tmp_path, sandbox, task):
    script = Script(_bad(task), TESTER_LESSON)
    env, store, tracer = _env(
        tmp_path, script, sandbox, reference_retries=0, reflect_on_rejected=True
    )
    state = run_episode(env)
    assert state["end_reason"] == "task_invalid"
    prompt = script.seen[1]
    assert "was DROPPED" in prompt and "reference_solution" in prompt
    assert "but the example expects 6.0" in prompt
    [(author, _, ev)] = _lessons(store)
    assert author == "tester"
    assert ev["outcome"] == "rejected" and ev["reference_errors"] == 1
    reflect = next(e for e in read_trace(tracer.path) if e["node"] == "reflect")
    assert list(reflect["sources"].values()) == ["rejected"]


def test_rejected_task_writes_nothing_by_default(tmp_path, sandbox, task):
    script = Script(_bad(task))
    env, store, _ = _env(tmp_path, script, sandbox, reference_retries=0)
    assert run_episode(env)["end_reason"] == "task_invalid"
    assert len(script.seen) == 1
    assert _lessons(store) == []


def test_rejected_task_without_memory_writes_nothing(tmp_path, sandbox, task):
    script = Script(_bad(task))
    env, store, _ = _env(tmp_path, script, sandbox, reference_retries=0, reflect_on_rejected=True)
    env.cfg.memory.retrieval = "none"  # a condition without memory never pays for reflection
    assert run_episode(env)["end_reason"] == "task_invalid"
    assert len(script.seen) == 1
    assert _lessons(store) == []


def _lesson(author, evidence):
    return Lesson(
        id="L1",
        author=author,
        generation=1,
        text="t",
        skill="s",
        source_task="g01",
        evidence=json.dumps(evidence),
    )


def test_rule_curator_accepts_labelled_sources():
    solved = {"first_pass_rate": 1.0, "kills": 0, "invalid": 0, "outcome": "solved"}
    assert has_evidence(_lesson("coder", {**solved, "valid_tests": 4}))
    assert has_evidence(_lesson("tester", {**solved, "valid_tests": 4}))
    assert not has_evidence(_lesson("coder", {**solved, "valid_tests": 0}))
    assert has_evidence(_lesson("tester", {"outcome": "rejected", "reference_errors": 2}))
    assert not has_evidence(_lesson("tester", {"outcome": "rejected", "reference_errors": 0}))
    # unlabelled lessons keep the original rule
    assert not has_evidence(_lesson("coder", {"first_pass_rate": 1.0}))
    assert has_evidence(_lesson("tester", {"kills": 1}))


def test_loop_summary_counts_lessons_by_source(tmp_path, sandbox, task):
    script = Script(task.model_dump(), GOOD_CODE, ATTACK, CODER_LESSON, TESTER_LESSON)
    env, _, _ = _env(tmp_path, script, sandbox, reflect_on_success=True, success_min_tests=2)
    run_episode(env)
    path = Path(__file__).resolve().parents[1] / "scripts" / "loop_summary.py"
    spec = importlib.util.spec_from_file_location("loop_summary", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.summarize(tmp_path)
    assert out["lessons"] == 2
    assert out["lesson_sources"] == {"solved": 2}


def test_cli_rejects_unknown_lesson_source():
    result = CliRunner().invoke(
        app, ["run", "configs/sim_smoke.yaml", "--lessons-from", "everything"]
    )
    assert result.exit_code != 0
