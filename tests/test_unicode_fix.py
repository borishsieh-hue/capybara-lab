from capylab.eval.paired import Pair
from capylab.eval.unicode_fix import repair_lookalikes
from capylab.tracing import Tracer
from tests.test_condition_c import CFG, PROBLEM, Script


def test_only_code_that_fails_to_compile_is_repaired():
    broken = "def f(x):\n    return x \u2011 1\n"
    fixed, repaired = repair_lookalikes(broken)
    assert repaired and fixed == "def f(x):\n    return x - 1\n"
    in_string = "def f(x):\n    return 'a\u2011b'\n"  # compiles: never touched
    assert repair_lookalikes(in_string) == (in_string, False)
    other = "def f(x)\n    return x \u2011 1\n"  # broken for another reason too
    assert repair_lookalikes(other) == (other, False)


def test_paired_run_counts_repairs(tmp_path, sandbox):
    code = "def f(x):\n    return 2 * x \u2011 0\n"
    script = Script(
        {"code": code}, {"reference": "def f(x):\n    return 2*x", "inputs": [[1], [3]]}
    )
    row = Pair(CFG, script, sandbox, Tracer(tmp_path / "t.jsonl", "r"), PROBLEM).run()
    assert row["A"] is True and row["unicode_repairs"] >= 1
