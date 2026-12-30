"""memory.when: repair — lessons shown to the Coder only at repairs, chosen with the failing tests."""

from capylab.eval.frozen_memory import FrozenMemory
from capylab.eval.paired import Pair
from capylab.tracing import Tracer, read_trace
from tests.test_condition_c import CFG, LESSON, PROBLEM, Script

GOOD = "def f(x):\n    return 2 * x"
WRONG = "def f(x):\n    return -x"
TESTER = {"reference": GOOD, "inputs": [[1], [3]]}


def test_lessons_appear_only_in_the_repair_prompt(tmp_path, sandbox):
    memory = FrozenMemory([LESSON], seed=1, when="repair")
    script = Script({"code": WRONG}, TESTER, {"code": GOOD})
    row = Pair(
        CFG, script, sandbox, Tracer(tmp_path / "t.jsonl", "r"), PROBLEM, memory=memory
    ).run()
    assert LESSON.text not in script.seen[0] and LESSON.text not in script.seen[1]
    assert LESSON.text in script.seen[2] and "fails these tests" not in script.seen[2]
    assert row["repair_memory_ids"] == [[LESSON.id]] and row["B"] is True
    assert "memory_ids" not in row
    events = read_trace(tmp_path / "t.jsonl")
    assert any(e["node"] == "repair_memory" for e in events)


def test_no_repair_means_no_lessons(tmp_path, sandbox):
    memory = FrozenMemory([LESSON], seed=1, when="repair")
    script = Script({"code": GOOD}, TESTER)
    row = Pair(
        CFG, script, sandbox, Tracer(tmp_path / "t.jsonl", "r"), PROBLEM, memory=memory
    ).run()
    assert all(LESSON.text not in m for m in script.seen) and "repair_memory_ids" not in row


def test_cli_offers_the_flags_and_config_accepts_them():
    import typer

    from capylab.cli import app
    from capylab.config import PairedMemory

    params = {p.name for p in typer.main.get_command(app).commands["pilot"].params}
    assert {"memory_coder_only", "memory_at_repair", "resample", "stress"} <= params
    m = PairedMemory(run="x", generation=1, tester_reads=False, when="repair")
    assert m.when == "repair" and m.tester_reads is False
    assert PairedMemory(run="x", generation=1).when == "start"  # unchanged default
