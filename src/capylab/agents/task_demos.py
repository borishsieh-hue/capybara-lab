"""Demonstration tasks shown in the Tester's proposal prompt.

The original prompt always showed one currency parser (``"$1,299.50"``, skills ``parsing`` and
``edge_cases``). In the December pilots every valid task reused one of those labels, and most
rejected tasks were formatted-string parsers whose references contradicted their own examples.
Rotating through demos from different areas removes that anchor. Each demo is a valid task:
its reference reproduces its examples (checked in tests/test_task_demos.py).
"""

from __future__ import annotations

FIXED_DEMO = {  # the original demo, kept to reproduce earlier runs (loop.task_demo: fixed)
    "title": "short title",
    "description": "precise specification of behaviour, including edge cases",
    "function_name": "snake_case_name",
    "params": [{"name": "text", "type": "str"}],
    "returns": "float",
    "examples": [{"args": ["$1,299.50"], "expected": 1299.5, "why": "thousands separator"}],
    "constraints": ["len(text) <= 100"],
    "difficulty": 3,
    "target_skills": ["parsing", "edge_cases"],
    "builds_on_memory": ["L1234abcd"],
    "rationale": "why this task is harder than the last generation",
    "reference_solution": "def snake_case_name(text):\n    ...",
}


def _demo(title, description, name, params, returns, examples, constraints, skills, reference):
    return {
        "title": title,
        "description": description,
        "function_name": name,
        "params": [{"name": n, "type": t} for n, t in params],
        "returns": returns,
        "examples": [{"args": a, "expected": e, "why": w} for a, e, w in examples],
        "constraints": constraints,
        "difficulty": 3,
        "target_skills": skills,
        "builds_on_memory": [],
        "rationale": "one sentence on why this task suits the Coder's current level",
        "reference_solution": reference,
    }


DEMOS = [
    _demo(
        "Longest increasing run",
        "Return the length of the longest run of consecutive elements that is strictly "
        "increasing. An empty list has length 0.",
        "longest_increasing_run",
        [("nums", "list[int]")],
        "int",
        [
            ([[1, 2, 2, 3, 4]], 3, "a repeat breaks the run"),
            ([[]], 0, "empty list"),
            ([[5]], 1, "single element"),
        ],
        ["len(nums) <= 1000"],
        ["arrays", "boundary_values"],
        "def longest_increasing_run(nums):\n"
        "    best = cur = 0\n"
        "    for i, x in enumerate(nums):\n"
        "        cur = cur + 1 if i and x > nums[i - 1] else 1\n"
        "        best = max(best, cur)\n"
        "    return best\n",
    ),
    _demo(
        "Rotation check",
        "Return True if string b can be obtained by rotating string a (moving a prefix of a "
        "to its end), otherwise False. Two empty strings count as rotations.",
        "is_rotation",
        [("a", "str"), ("b", "str")],
        "bool",
        [
            (["abcd", "cdab"], True, "rotate by two"),
            (["abc", "acb"], False, "same letters"),
            (["", ""], True, "both empty"),
        ],
        ["len(a), len(b) <= 200"],
        ["strings", "equality_cases"],
        "def is_rotation(a, b):\n    return len(a) == len(b) and b in a + a\n",
    ),
    _demo(
        "Count divisors",
        "Return the number of positive divisors of n, for n >= 1.",
        "count_divisors",
        [("n", "int")],
        "int",
        [([12], 6, "1, 2, 3, 4, 6, 12"), ([1], 1, "smallest input"), ([13], 2, "a prime")],
        ["1 <= n <= 10**6"],
        ["number_theory", "small_inputs"],
        "def count_divisors(n):\n    return sum(1 for d in range(1, n + 1) if n % d == 0)\n",
    ),
    _demo(
        "Second largest distinct value",
        "Return the second largest distinct value in nums, or -1 if there are fewer than two "
        "distinct values.",
        "second_largest_distinct",
        [("nums", "list[int]")],
        "int",
        [
            ([[3, 1, 3, 2]], 2, "duplicates of the maximum"),
            ([[5, 5]], -1, "one distinct value"),
            ([[-1, -2]], -2, "negative values"),
        ],
        ["len(nums) <= 1000", "-10**6 <= nums[i] <= 10**6"],
        ["arrays", "duplicates"],
        "def second_largest_distinct(nums):\n"
        "    values = sorted(set(nums), reverse=True)\n"
        "    return values[1] if len(values) > 1 else -1\n",
    ),
    _demo(
        "Grid walk",
        "Start at (0, 0). Each character of moves is U, D, L or R and moves one step up, "
        "down, left or right. Return the final position as [x, y].",
        "final_position",
        [("moves", "str")],
        "list[int]",
        [
            (["UURD"], [1, 1], "mixed moves"),
            ([""], [0, 0], "no moves"),
            (["LLL"], [-3, 0], "negative x"),
        ],
        ["len(moves) <= 1000", "moves contains only U, D, L, R"],
        ["simulation", "empty_input"],
        "def final_position(moves):\n"
        "    step = {'U': (0, 1), 'D': (0, -1), 'L': (-1, 0), 'R': (1, 0)}\n"
        "    x = y = 0\n"
        "    for m in moves:\n"
        "        dx, dy = step[m]\n"
        "        x, y = x + dx, y + dy\n"
        "    return [x, y]\n",
    ),
    _demo(
        "Running average",
        "Return a list whose i-th value is the average of nums[0..i]. An empty list gives an "
        "empty list.",
        "running_average",
        [("nums", "list[float]")],
        "list[float]",
        [
            ([[1.0, 2.0, 3.0]], [1.0, 1.5, 2.0], "growing prefix"),
            ([[]], [], "empty list"),
            ([[4.5]], [4.5], "single value"),
        ],
        ["len(nums) <= 1000"],
        ["floats", "accumulation"],
        "def running_average(nums):\n"
        "    out, total = [], 0.0\n"
        "    for i, x in enumerate(nums):\n"
        "        total += x\n"
        "        out.append(total / (i + 1))\n"
        "    return out\n",
    ),
    _demo(
        "Most frequent word",
        "Words are separated by single spaces. Return the most frequent word; break ties by "
        "the alphabetically smallest word. An empty string gives an empty string.",
        "most_frequent_word",
        [("text", "str")],
        "str",
        [
            (["b a b a c"], "a", "tie broken alphabetically"),
            (["one"], "one", "single word"),
            ([""], "", "empty input"),
        ],
        ["len(text) <= 1000"],
        ["counting", "ties"],
        "def most_frequent_word(text):\n"
        "    words = text.split(' ') if text else []\n"
        "    if not words:\n"
        "        return ''\n"
        "    return min(set(words), key=lambda w: (-words.count(w), w))\n",
    ),
]
