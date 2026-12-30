"""strategy: resample — fresh solutions instead of repairs, same budget."""

import json

from capylab.eval.paired import Pair
from capylab.llm.base import LLMResponse
from capylab.tracing import Tracer
from tests.test_condition_c import CFG, PROBLEM

GOOD = "def f(x):\n    return 2 * x"
WRONG = "def f(x):\n    return -x"
HALF = "def f(x):\n    return 2 * x if x < 2 else 0"  # passes [1], fails [3]
TESTER = {"reference": GOOD, "inputs": [[1], [3]]}
RESAMPLE = CFG.model_copy(update={"strategy": "resample", "seed": 7})


class Seeds:
    model = "fixture"

    def __init__(self, *replies):
        self.replies, self.seen, self.seeds = iter(replies), [], []

    def complete(self, messages, **options):
        self.seen.append("\n".join(m.content for m in messages))
        self.seeds.append(options.get("seed"))
        return LLMResponse(json.dumps(next(self.replies)), 1, 1, 0.1, self.model)


def _run(tmp_path, sandbox, cfg, *replies):
    script = Seeds(*replies)
    row = Pair(cfg, script, sandbox, Tracer(tmp_path / "t.jsonl", "r"), PROBLEM).run()
    return row, script


def test_fresh_solution_replaces_a_failed_one(tmp_path, sandbox):
    row, script = _run(tmp_path, sandbox, RESAMPLE, {"code": WRONG}, TESTER, {"code": GOOD})
    assert row["A"] is False and row["B"] is True and row["terminal"] == GOOD
    assert row["repairs"] == 1 and row["resample_pick"] == 1 and row["stop"] == "visible_success"
    assert script.seen[2] == script.seen[0]  # the same first-attempt prompt, not a repair prompt
    assert script.seeds == [7, 7, 1007]  # its own sampling seed


def test_when_none_passes_the_best_is_kept(tmp_path, sandbox):
    replies = [{"code": WRONG}, TESTER, {"code": HALF}, {"code": WRONG}, {"code": WRONG}]
    row, script = _run(tmp_path, sandbox, RESAMPLE, *replies)
    assert row["stop"] == "repair_limit" and row["repairs"] == 3
    assert row["terminal"] == HALF and row["resample_pick"] == 1
    assert len(script.seeds) == 5  # 1 + max_repairs Coder calls, as in repair


def test_repair_is_unchanged_by_default(tmp_path, sandbox):
    replies = [{"code": WRONG}, TESTER, {"code": GOOD}]
    row, script = _run(tmp_path, sandbox, CFG.model_copy(update={"seed": 7}), *replies)
    assert row["B"] is True and "resample_pick" not in row
    assert script.seen[2] != script.seen[0] and script.seeds == [7, 7, 7]
