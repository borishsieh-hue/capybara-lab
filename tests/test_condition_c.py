"""Condition C: paired protocol plus a frozen, read-only memory snapshot from a loop run."""

import hashlib
import json

import pytest

from capylab.config import PairedConfig
from capylab.eval import paired_run
from capylab.eval.frozen_memory import FrozenMemory, load_snapshot
from capylab.eval.heldout import HeldoutProblem
from capylab.eval.paired import Pair
from capylab.llm.base import LLMResponse
from capylab.loop import run_experiment
from capylab.schemas import Lesson
from capylab.tracing import Tracer, read_trace
from tests.conftest import sim_config

PROBLEM = HeldoutProblem(
    task_id="p",
    prompt='def f(x: int):\n    """Double x."""',
    canonical_solution="def f(x):\n    return 2*x",
    entry_point="f",
    inputs=[[5]],
)
GOOD = "def f(x):\n    return 2*x"
LESSON = Lesson(
    id="L00000001",
    author="coder",
    generation=1,
    text="Handle the empty list before dividing by its length.",
    skill="empty_input",
    source_task="g01-x",
    evidence="{}",
)
CFG = PairedConfig(
    llm={"provider": "mock"},
    sandbox={"backend": "subprocess"},
    refill_invalid_inputs=False,
    reference_retries=0,
)


class Script:
    model = "fixture"

    def __init__(self, *replies):
        self.replies = iter(replies)
        self.seen = []

    def complete(self, messages, **options):
        self.seen.append("\n".join(m.content for m in messages))
        return LLMResponse(json.dumps(next(self.replies)), 1, 1, 0.1, self.model)


def _run(tmp_path, sandbox, memory):
    script = Script({"code": GOOD}, {"reference": GOOD, "inputs": [[1], [3]]})
    row = Pair(
        CFG, script, sandbox, Tracer(tmp_path / "t.jsonl", "r"), PROBLEM, memory=memory
    ).run()
    return row, script.seen


def test_condition_b_has_no_memory_block(tmp_path, sandbox):
    row, seen = _run(tmp_path, sandbox, None)
    assert all("Lessons from memory" not in m for m in seen)
    assert "memory_ids" not in row


def test_condition_c_shows_lessons_to_both_roles(tmp_path, sandbox):
    row, seen = _run(tmp_path, sandbox, FrozenMemory([LESSON], seed=1))
    assert row["memory_ids"] == ["L00000001"]
    assert all(LESSON.text in m for m in seen)  # Coder (seen[0]) and Tester (seen[1])
    events = read_trace(tmp_path / "t.jsonl")
    before = next(e for e in events if e["node"] == "memory_before")["snapshot"]
    after = next(e for e in events if e["node"] == "memory_after")["snapshot"]
    assert before == after and before["lessons"] == ["L00000001"]


def test_tester_can_be_kept_out_of_memory(tmp_path, sandbox):
    _, seen = _run(tmp_path, sandbox, FrozenMemory([LESSON], tester_reads=False, seed=1))
    assert LESSON.text in seen[0] and "Lessons from memory" not in seen[1]


@pytest.mark.parametrize("mode", ["decoy", "empty"])
def test_controls_keep_the_block_but_not_the_lesson(tmp_path, sandbox, mode):
    row, seen = _run(tmp_path, sandbox, FrozenMemory([LESSON], mode=mode, seed=1))
    assert "Lessons from memory" in seen[0] and LESSON.text not in seen[0]
    if mode == "empty":
        assert "(no lessons available)" in seen[0] and row["memory_ids"] == []
    else:
        assert row["memory_ids"] == ["D0"]


@pytest.fixture(scope="module")
def loop_run(tmp_path_factory):
    out = run_experiment(
        sim_config(
            tmp_path_factory.mktemp("loop"), loop={"generations": 2, "tasks_per_generation": 3}
        )
    )
    return out.run_dir


def test_load_snapshot_is_read_only(loop_run):
    db = loop_run / "run.db"
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    lessons = load_snapshot(loop_run, 2)
    assert lessons and all(lesson.approved_generation <= 2 for lesson in lessons)
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before
    with pytest.raises(ValueError, match="generation 9"):
        load_snapshot(loop_run, 9)
    with pytest.raises(ValueError, match=r"no run\.db"):
        load_snapshot(loop_run.parent, 1)


def test_paired_run_with_frozen_memory(tmp_path, loop_run):
    cfg = PairedConfig(
        llm={"provider": "mock"},
        sandbox={"backend": "subprocess"},
        memory={"run": str(loop_run), "generation": 2},
    )
    summary = paired_run.run_paired(cfg, tmp_path / "c")
    assert summary["evaluable"] == 8
    manifest = json.loads((tmp_path / "c" / "manifest.json").read_text())
    assert manifest["memory"]["lessons"] == len(load_snapshot(loop_run, 2))
    assert manifest["memory"]["mode"] == "relevant"
    rows = json.loads((tmp_path / "c" / "tasks.json").read_text())
    assert all("memory_ids" in r for r in rows)
    # a different memory setting is a different run: resume refuses
    changed = cfg.model_copy(update={"memory": cfg.memory.model_copy(update={"mode": "decoy"})})
    with pytest.raises(ValueError, match="changed"):
        paired_run.run_paired(changed, tmp_path / "c", resume=True)
