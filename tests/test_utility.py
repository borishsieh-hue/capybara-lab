"""Utility-gated admission: keep a Coder lesson only if it changes outcomes on earlier problems."""

import json

from capylab.eval import utility
from capylab.eval.frozen_memory import FrozenMemory
from capylab.eval.heldout import HeldoutProblem
from capylab.llm.base import LLMResponse
from capylab.schemas import Lesson
from tests.test_condition_c import CFG

GOOD = "def f(x):\n    return 2 * x"
WRONG = "def f(x):\n    return x + 3"


def lesson(i, text, src="jan-1"):
    return Lesson(
        id=f"L{i}",
        author="coder",
        generation=1,
        text=text,
        skill="s",
        source_task=src,
        evidence="{}",
    )


HELPS = lesson(1, "When doubling a number, multiply by two, because adding is wrong.")
NEUTRAL = lesson(2, "When reading input, strip spaces, because of trailing blanks.", "jan-2")
TESTER = Lesson(
    id="T1",
    author="tester",
    generation=1,
    text="Try zero.",
    skill="s",
    source_task="jan-1",
    evidence="{}",
)
PROBLEMS = [
    HeldoutProblem(
        task_id=f"jan-{i}",
        prompt=f'def f(x: int):\n    """Double x (task {i}).\n    >>> f(2)\n    4\n    """',
        canonical_solution=GOOD,
        entry_point="f",
        inputs=[[5]],
    )
    for i in (1, 2, 3)
]


class Fake:
    """Writes the right answer only when the helpful lesson is in the prompt (thread safe)."""

    model = "fixture"

    def complete(self, messages, **options):
        text = "\n".join(m.content for m in messages)
        code = GOOD if HELPS.text in text else WRONG
        return LLMResponse(json.dumps({"code": code}), 1, 1, 0.1, self.model)


def test_only_lessons_that_change_outcomes_are_admitted(tmp_path, sandbox, monkeypatch):
    monkeypatch.setattr(utility, "load_snapshot", lambda run, gen: [HELPS, NEUTRAL, TESTER])
    monkeypatch.setattr(utility, "load_heldout", lambda source: PROBLEMS)
    out = tmp_path / "u.json"
    report = utility.lesson_utility(
        CFG,
        Fake(),
        sandbox,
        memory_run=tmp_path,
        generation=1,
        source="x",
        out=out,
        neighbors=2,
        workers=4,
    )
    assert report["admitted"] == ["L1"] and report["errors"] == 0
    assert report["lessons"]["L1"]["utility"] == 2.0 and report["lessons"]["L2"]["utility"] == 0.0
    assert report["lessons"]["L1"]["problems"][0] == "jan-1"  # its source problem first
    assert "T1" not in report["lessons"]  # Tester lessons are not tried
    assert utility.load_admitted(out) == {"L1"}


def test_admit_filter_drops_only_unadmitted_coder_lessons(tmp_path, monkeypatch):
    from capylab.config import PairedMemory
    from capylab.eval import frozen_memory

    (tmp_path / "u.json").write_text(json.dumps({"admitted": ["L1"]}))
    monkeypatch.setattr(frozen_memory, "load_snapshot", lambda run, gen: [HELPS, NEUTRAL, TESTER])
    cfg = PairedMemory(run="x", generation=1, admit=str(tmp_path / "u.json"))
    memory = FrozenMemory.from_config(cfg, seed=1)
    assert [x.id for x in memory.lessons] == ["L1", "T1"]
