"""LiveCodeBench loader and the paired run on standard-input and LeetCode-style tasks."""

import ast
import base64
import json
import pickle
import zlib

import pytest

from capylab.config import PairedConfig
from capylab.eval.heldout import load_heldout
from capylab.eval.livecodebench import convert, decode_tests, load_livecodebench, parse_source
from capylab.eval.paired import Pair
from capylab.eval.text_output import normalize_text, text_equal
from capylab.tracing import Tracer, read_trace
from tests.test_paired import Script

TESTER = PairedConfig(
    llm={"provider": "mock"}, sandbox={"backend": "subprocess"}, expected_from="tester"
)


def _private(tests: list[dict]) -> str:
    """The dataset's encoding: base64(zlib(pickle(JSON string)))."""
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests)))).decode()


def stdin_record(date="2025-02-15", qid="abc999_a"):
    return {
        "question_title": "Sum",
        "question_content": 'Read A and B and print A+B. A "quoted" word and a \\ backslash.',
        "platform": "atcoder",
        "question_id": qid,
        "contest_date": f"{date}T00:00:00",
        "starter_code": "",
        "difficulty": "easy",
        "public_test_cases": json.dumps([{"input": "1 2\n", "output": "3\n", "testtype": "stdin"}]),
        "private_test_cases": _private(
            [
                {"input": "10 20\n", "output": "30\n", "testtype": "stdin"},
                {"input": "-4 4\n", "output": "0\n", "testtype": "stdin"},
            ]
        ),
        "metadata": "{}",
    }


def func_record(date="2025-03-01", starter=None):
    return {
        "question_title": "Maximum pair",
        "question_content": "Return the largest sum of two elements.",
        "platform": "leetcode",
        "question_id": "9001",
        "contest_date": f"{date}T00:00:00",
        "starter_code": starter
        or "class Solution:\n    def maxPair(self, nums: List[int], k: int) -> int:\n        ",
        "difficulty": "medium",
        "public_test_cases": json.dumps(
            [{"input": "[1, 5, 3]\n0", "output": "8", "testtype": "functional"}]
        ),
        "private_test_cases": json.dumps(
            [{"input": "[2, 2]\n1", "output": "4", "testtype": "functional"}]
        ),
        "metadata": json.dumps({"func_name": "maxPair"}),
    }


def test_text_comparison_ignores_spacing_and_compares_numbers():
    assert text_equal("3 \n4\n\n", "3\n4")
    assert text_equal("0.3333334", "0.333333333")
    assert not text_equal("3\n4", "3 4")
    assert not text_equal("Yes", "No")
    assert normalize_text("1 x\n2.5") == [[1, "x"], [2.5]]


def test_private_tests_decode_and_hostile_pickles_are_refused():
    tests = [{"input": "1\n", "output": "1\n", "testtype": "stdin"}]
    assert decode_tests(_private(tests)) == tests
    assert decode_tests(json.dumps(tests)) == tests

    class Evil:
        def __reduce__(self):
            return (print, ("pwned",))

    hostile = base64.b64encode(zlib.compress(pickle.dumps(Evil()))).decode()
    with pytest.raises(pickle.UnpicklingError):
        decode_tests(hostile)


def test_stdin_record_becomes_solve_function():
    p = convert(stdin_record())
    assert p.entry_point == "solve" and p.output_kind == "text" and p.interface == "stdin"
    tree = ast.parse(p.prompt)  # quotes and backslashes in the statement must not break it
    fn = tree.body[0]
    assert fn.name == "solve" and [a.arg for a in fn.args.args] == ["stdin"]
    assert "standard input is passed as the string" in p.prompt
    assert p.inputs == [["1 2\n"], ["10 20\n"], ["-4 4\n"]]
    assert p.expected == [[[3]], [[30]], [[0]]]
    assert p.examples == ["assert _capylab_text_eq(solve('1 2\\n'), '3\\n')"]
    assert p.canonical_solution == "" and p.contest_date == "2025-02-15"


def test_leetcode_record_keeps_its_signature():
    p = convert(func_record())
    assert p.entry_point == "maxPair" and p.output_kind == "value"
    fn = next(n for n in ast.parse(p.prompt).body if isinstance(n, ast.FunctionDef))
    assert [a.arg for a in fn.args.args] == ["nums", "k"]  # self dropped
    assert p.inputs == [[[1, 5, 3], 0], [[2, 2], 1]] and p.expected == [8, 4]
    assert p.examples == ["assert _capylab_same(maxPair(*[[1, 5, 3], 0]), 8)"]


def test_linked_structures_are_skipped():
    starter = "class Solution:\n    def f(self, head: Optional[ListNode]) -> int:\n        "
    assert convert(func_record(starter=starter)) is None


def test_window_loading_sorted_by_date(tmp_path):
    rows = [
        stdin_record("2025-01-20", "early"),
        stdin_record("2025-03-10", "b"),
        func_record("2025-02-02"),
        func_record("2025-02-03", "class Solution:\n    def g(self, root: TreeNode) -> int:\n"),
    ]
    (tmp_path / "test6.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    problems, counts = load_livecodebench(f"livecodebench:{tmp_path}:2025-02-01:2025-04-30")
    assert [p.task_id for p in problems] == ["leetcode/9001", "atcoder/b"]
    assert counts == {"in_window": 3, "unsupported": 1}
    assert len(load_heldout(f"livecodebench:{tmp_path}:2025-02-01:2025-04-30")) == 2
    with pytest.raises(FileNotFoundError):
        load_livecodebench(f"livecodebench:{tmp_path / 'none'}:2025-01-01:2025-12-31")
    with pytest.raises(ValueError):
        parse_source("livecodebench:only-a-dir")


def test_config_needs_tester_expected_outputs():
    with pytest.raises(ValueError, match="expected_from"):
        PairedConfig(
            llm={"provider": "mock"},
            sandbox={"backend": "subprocess"},
            source="livecodebench:data/lcb:2025-02-01:2025-04-30",
            expected_from="oracle",
        )


BAD_STDIN = "def solve(stdin):\n    a, b = map(int, stdin.split())\n    return str(a * b)\n"
GOOD_STDIN = "def solve(stdin):\n    a, b = map(int, stdin.split())\n    return f'{a + b} \\n'\n"
REF_STDIN = "def solve(stdin):\n    a, b = map(int, stdin.split())\n    return str(a + b)\n"


def test_paired_run_on_a_stdin_task(tmp_path, sandbox):
    problem = convert(stdin_record())
    script = Script(
        {"code": BAD_STDIN},
        {"reference": REF_STDIN, "inputs": [["2 2\n"], ["3 4\n"]]},
        {"code": GOOD_STDIN},
    )
    trace = Tracer(tmp_path / "trace.jsonl", "r")
    row = Pair(TESTER, script, sandbox, trace, problem).run()
    # BAD passes "2 2" (4 = 4) but fails "3 4"; GOOD's trailing space is ignored
    assert row["status"] == "complete" and row["A"] is False and row["B"] is True
    assert row["examples_checked"] == 1 and row["stop"] == "visible_success"
    assert all(
        "10 20" not in m and "-4 4" not in m for m in script.seen
    )  # hidden tests stay hidden
    stages = [e["stage"] for e in read_trace(trace.path) if e["node"] == "execution"]
    assert "hidden_reference" not in stages  # expected outputs come from the dataset


def test_paired_run_on_a_leetcode_task(tmp_path, sandbox):
    problem = convert(func_record())
    bad = "def maxPair(nums, k):\n    return max(nums) * 2\n"
    good = "def maxPair(nums, k):\n    s = sorted(nums)\n    return s[-1] + s[-2]\n"
    script = Script(
        {"code": bad}, {"reference": good, "inputs": [[[1, 5, 3], 0], [[4, 4], 2]]}, {"code": good}
    )
    row = Pair(TESTER, script, sandbox, Tracer(None, "r"), problem).run()
    # bad: [2, 2] -> 4 is right, [1, 5, 3] -> 10 is wrong
    assert row["status"] == "complete" and row["A"] is False and row["B"] is True


def test_large_outputs_are_truncated_in_the_trace(tmp_path, sandbox):
    problem = convert(stdin_record())
    big = "def solve(stdin):\n    return 'x ' * 5000\n"
    repairs = [{"code": big}] * TESTER.max_repairs
    script = Script({"code": big}, {"reference": REF_STDIN, "inputs": [["2 2\n"]]}, *repairs)
    trace = Tracer(tmp_path / "trace.jsonl", "r")
    Pair(TESTER, script, sandbox, trace, problem).run()
    values = [
        r["value"]
        for e in read_trace(trace.path)
        if e["node"] == "execution"
        for r in e["result"]["results"]
    ]
    assert any(isinstance(v, dict) and "__truncated__" in v for v in values)
