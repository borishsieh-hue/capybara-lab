"""A tiny held-out set for smoke tests, CI and the demo.

These eight problems are written for this repository (no licence issues) and
are in the same format as the EvalPlus loader produces. They are far too few
and too easy for real results; experiments must use HumanEval+ / MBPP+.
"""

from __future__ import annotations

from capylab.eval.heldout import HeldoutProblem

_P = [
    dict(
        task_id="smoke/0",
        entry_point="average",
        skill="empty_input",
        prompt='def average(nums: list) -> float:\n    """Return the arithmetic mean of nums, or 0.0 when nums is empty."""\n',
        canonical_solution="def average(nums):\n    if not nums:\n        return 0.0\n    return sum(nums) / len(nums)\n",
        inputs=[[[1, 2, 3]], [[2.5]], [[]], [[-1, 1]], [[10, 20, 30, 40]]],
    ),
    dict(
        task_id="smoke/1",
        entry_point="parse_int",
        skill="parsing",
        prompt='def parse_int(text: str) -> int:\n    """Parse an integer that may contain surrounding spaces and comma thousands\n    separators, e.g. " 1,234 " -> 1234. An empty or blank string returns 0."""\n',
        canonical_solution="def parse_int(text):\n    t = text.strip().replace(',', '')\n    return int(t) if t else 0\n",
        inputs=[["42"], [" 1,234 "], [""], ["   "], ["-5"], ["1,000,000"]],
    ),
    dict(
        task_id="smoke/2",
        entry_point="count_words",
        skill="whitespace",
        prompt='def count_words(text: str) -> int:\n    """Count words separated by any run of whitespace (spaces, tabs, newlines)."""\n',
        canonical_solution="def count_words(text):\n    return len(text.split())\n",
        inputs=[["hello world"], ["  a   b  "], [""], ["one\ttwo\nthree"], ["single"]],
    ),
    dict(
        task_id="smoke/3",
        entry_point="unique_in_order",
        skill="ordering",
        prompt='def unique_in_order(items: list) -> list:\n    """Remove duplicates, keeping the first occurrence of each item in its original order."""\n',
        canonical_solution="def unique_in_order(items):\n    seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out\n",
        inputs=[[[3, 1, 3, 2, 1]], [[]], [[5, 5, 5]], [[1, 2, 3]], [[9, 8, 9, 7]]],
    ),
    dict(
        task_id="smoke/4",
        entry_point="digit_sum",
        skill="negative_numbers",
        prompt='def digit_sum(n: int) -> int:\n    """Return the sum of the decimal digits of n, ignoring the sign."""\n',
        canonical_solution="def digit_sum(n):\n    return sum(int(c) for c in str(abs(n)))\n",
        inputs=[[123], [0], [-45], [9999], [-1000]],
    ),
    dict(
        task_id="smoke/5",
        entry_point="safe_ratio",
        skill="zero_division",
        prompt='def safe_ratio(a: float, b: float) -> float:\n    """Return a / b, or 0.0 when b is zero."""\n',
        canonical_solution="def safe_ratio(a, b):\n    return 0.0 if b == 0 else a / b\n",
        inputs=[[1, 2], [5, 0], [0, 3], [-6, 3], [7.5, 2.5]],
    ),
    dict(
        task_id="smoke/6",
        entry_point="max_or_none",
        skill="empty_input",
        prompt='def max_or_none(nums: list):\n    """Return the largest number in nums, or None when nums is empty."""\n',
        canonical_solution="def max_or_none(nums):\n    if not nums:\n        return None\n    best = nums[0]\n    for x in nums[1:]:\n        if x > best:\n            best = x\n    return best\n",
        inputs=[[[1, 5, 3]], [[]], [[-2, -9]], [[7]], [[0, 0, 1]]],
    ),
    dict(
        task_id="smoke/7",
        entry_point="title_words",
        skill="punctuation",
        prompt='def title_words(text: str) -> str:\n    """Capitalise the first letter of each whitespace-separated word and lower-case\n    the rest; words are re-joined with single spaces. "don\'t stop" -> "Don\'t Stop"."""\n',
        canonical_solution="def title_words(text):\n    return ' '.join(w[:1].upper() + w[1:].lower() for w in text.split())\n",
        inputs=[["hello world"], ["don't stop"], [""], ["  MIXED   case "], ["o'neil's cat"]],
    ),
]

SMOKE_PROBLEMS: list[HeldoutProblem] = [HeldoutProblem(**p) for p in _P]
