"""Rotating demo tasks in the proposal prompt (loop.task_demo)."""

import random

import pytest

from capylab.agents import prompts
from capylab.agents.task_demos import DEMOS, FIXED_DEMO
from capylab.judge import check_reference
from capylab.schemas import TaskSpec


@pytest.mark.parametrize("demo", DEMOS, ids=[d["function_name"] for d in DEMOS])
def test_every_demo_is_a_valid_task(demo, sandbox):
    task = TaskSpec.model_validate(demo)
    assert check_reference(task, sandbox) == []  # the reference reproduces its examples


def test_demos_cover_different_areas():
    skills = {s for d in DEMOS for s in d["target_skills"]}
    assert len(DEMOS) >= 6 and "parsing" not in skills
    assert len({d["function_name"] for d in DEMOS}) == len(DEMOS)
    assert all(d["builds_on_memory"] == [] for d in DEMOS)  # no fake lesson ids to copy


def _propose(demo):
    return prompts.tester_propose(
        weakness_map="(hidden)",
        last_generation="(hidden)",
        lessons="(none)",
        difficulty_range=(1, 5),
        recent_titles=[],
        demo=demo,
    )


def test_prompt_shows_the_demo_and_says_it_is_only_an_illustration():
    text = _propose(DEMOS[0])
    assert "longest_increasing_run" in text and "$1,299.50" not in text
    assert "only an" in text and "illustration" in text


def test_fixed_demo_reproduces_the_original_prompt():
    text = _propose(None)
    assert "$1,299.50" in text and "JSON shape:" in text
    assert FIXED_DEMO["target_skills"] == ["parsing", "edge_cases"]


def test_loop_rotates_demos(tmp_path, sandbox):
    from capylab.loop import run_experiment
    from capylab.tracing import read_trace
    from tests.conftest import sim_config

    out = run_experiment(sim_config(tmp_path, loop={"generations": 2, "tasks_per_generation": 4}))
    shown = [e["demo"] for e in read_trace(out.run_dir / "trace.jsonl") if e["node"] == "task_demo"]
    assert len(shown) == 8 and len(set(shown)) > 1
    fixed = run_experiment(
        sim_config(
            tmp_path / "f", loop={"generations": 1, "tasks_per_generation": 2, "task_demo": "fixed"}
        )
    )
    assert not [e for e in read_trace(fixed.run_dir / "trace.jsonl") if e["node"] == "task_demo"]


def test_rotation_is_reproducible():
    a = [random.Random("s").choice(DEMOS)["function_name"] for _ in range(3)]
    assert a == [random.Random("s").choice(DEMOS)["function_name"] for _ in range(3)]
