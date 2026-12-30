"""Decorrelated checks: brute-force reference + random small inputs, and the speed probe."""

from capylab.eval.paired import Pair
from capylab.tracing import Tracer
from tests.test_condition_c import CFG, PROBLEM, Script

BRUTE = "def f(x):\n    return sum(2 for _ in range(x)) if x >= 0 else 2 * x"
GEN = "import random\ndef gen(seed):\n    return [random.Random(seed).randint(-5, 9)]"
BIG = "def big():\n    return [10**6]"
GOOD = "def f(x):\n    return 2 * x"
WRONG_ON_NEGATIVES = "def f(x):\n    return abs(2 * x)"  # passes the hand-picked positive inputs
SLOW = "def f(x):\n    import time\n    if x > 1000: time.sleep(5)\n    return 2 * x"

STRESS = CFG.model_copy(update={"stress": True, "stress_inputs": 30})


def test_random_inputs_catch_a_bug_the_hand_picked_ones_miss(tmp_path, sandbox):
    tester = {"reference": BRUTE, "generator": GEN, "inputs": [[1], [3]]}
    script = Script({"code": WRONG_ON_NEGATIVES}, tester, {"code": GOOD})
    row = Pair(STRESS, script, sandbox, Tracer(tmp_path / "t.jsonl", "r"), PROBLEM).run()
    assert row["stress_generator"] == "ok" and row["stress_kept"] >= 5
    assert row["detected"] is True and row["terminal"] == GOOD and row["B"] is True
    assert "BRUTE-FORCE" in script.seen[1] and "gen(seed)" in script.seen[1]
    # without stress, the same hand-picked suite lets the bug through
    plain = Script({"code": WRONG_ON_NEGATIVES}, {"reference": BRUTE, "inputs": [[1], [3]]})
    row2 = Pair(CFG, plain, sandbox, Tracer(tmp_path / "u.jsonl", "r"), PROBLEM).run()
    assert row2["detected"] is False  # the hidden test (x = 5) cannot tell either


def test_speed_probe_flags_a_slow_solution(tmp_path, sandbox):
    cfg = STRESS.model_copy(
        update={
            "perf_probe": True,
            "sandbox": CFG.sandbox.model_copy(update={"timeout_s": 1.0}),
        }
    )
    tester = {"reference": BRUTE, "generator": GEN, "inputs": [[1]], "big": BIG}
    script = Script({"code": SLOW}, tester, {"code": GOOD})
    row = Pair(cfg, script, sandbox, Tracer(tmp_path / "t.jsonl", "r"), PROBLEM).run()
    assert row["probe"] == "ok" and row["probe_failures"] == 1
    assert row["repairs"] == 1 and row["terminal"] == GOOD
    assert "TOO SLOW" in script.seen[2] and "def big" in script.seen[1]


def test_missing_generator_keeps_the_hand_picked_suite(tmp_path, sandbox):
    script = Script({"code": GOOD}, {"reference": BRUTE, "inputs": [[1], [3]]})
    row = Pair(STRESS, script, sandbox, Tracer(tmp_path / "t.jsonl", "r"), PROBLEM).run()
    assert row["stress_generator"] == "missing" and row["valid"] == 2 and row["A"] is True
