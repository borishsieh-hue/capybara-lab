"""Worked-example memory: solved earlier problems with code, shown to the Coder only."""

import json

import pytest

from capylab.eval.examples import (
    Example,
    ExampleMemory,
    build_examples,
    load_examples,
    save_examples,
)
from capylab.eval.memory_stream import run_stream
from capylab.eval.paired import Pair
from capylab.tracing import Tracer
from tests.test_condition_c import CFG, GOOD, PROBLEM, Script
from tests.test_memory_stream import BAD_STDIN, GOOD_STDIN, INPUTS, L1, L2, L3, L4, _cfg


def test_examples_come_from_solved_problems_of_a_stream_run(tmp_path, sandbox):
    script = Script(
        {"code": GOOD_STDIN}, INPUTS, L1, L2,  # solved: becomes an example
        {"code": BAD_STDIN}, INPUTS, {"code": GOOD_STDIN}, L3, L4,  # failed at first: not one
    )  # fmt: skip
    run = tmp_path / "run"
    run_stream(_cfg(tmp_path), run, client=script)
    rows = json.loads((run / "stream.json").read_text())
    assert rows[0]["code"] == GOOD_STDIN  # recorded for future banks
    for r in rows:  # older runs have no code field: it is read from the trace instead
        r.pop("code")
    (run / "stream.json").write_text(json.dumps(rows))
    examples = build_examples(run)
    assert [e.task for e in examples] == ["atcoder/first"]
    assert examples[0].code == GOOD_STDIN and examples[0].hidden_pass is True
    save_examples(tmp_path / "ex", examples, {})
    assert load_examples(tmp_path / "ex") == examples
    with pytest.raises(ValueError, match="build-examples"):
        load_examples(tmp_path)


def test_the_coder_sees_examples_and_the_tester_does_not(tmp_path, sandbox):
    double = Example(
        id="E0001", task="old", statement="Double a number.", code="def f(x): return x+x"
    )
    other = Example(id="E0002", task="old2", statement="Sort intervals by start.", code="pass")
    memory = ExampleMemory([other, double], k=1, query="statement")
    script = Script({"code": GOOD}, {"reference": GOOD, "inputs": [[1], [3]]})
    row = Pair(
        CFG, script, sandbox, Tracer(tmp_path / "t.jsonl", "r"), PROBLEM, memory=memory
    ).run()
    coder_prompt, tester_prompt = script.seen
    assert "Solved earlier problems" in coder_prompt and "return x+x" in coder_prompt
    assert "return x+x" not in tester_prompt and "Solved earlier" not in tester_prompt
    assert row["memory_ids_by_role"] == {"coder": ["E0001"], "tester": []}
    assert ExampleMemory([double], mode="empty").for_roles("p", "x") == {"coder": [], "tester": []}
    assert ExampleMemory([double], k=1).for_roles("old", "x")["coder"] == []  # never its own task
