"""Reasoning models (DeepSeek-R1) may put their thinking before the JSON answer."""

import pytest

from capylab.llm.structured import extract_json, strip_reasoning


def test_plain_json_is_unchanged():
    assert extract_json('{"code": "x = 1"}') == {"code": "x = 1"}


def test_full_think_block_is_removed():
    reply = '<think>Maybe {"code": "wrong"}? No.</think>\n{"code": "right"}'
    assert extract_json(reply) == {"code": "right"}


def test_closing_tag_only():
    # R1 templates open <think> in the prompt, so only the closing tag appears.
    reply = 'try {"a": 1} ... ```json\n{"a": 2}\n``` hmm\n</think>\n\n```json\n{"a": 3}\n```'
    assert extract_json(reply) == {"a": 3}


def test_last_closing_tag_wins():
    reply = 'a </think> b </think> {"ok": true}'
    assert extract_json(reply) == {"ok": True}


def test_text_without_tags_is_untouched():
    text = "no reasoning here {}"
    assert strip_reasoning(text) == text


def test_thinking_without_answer_still_fails():
    with pytest.raises(ValueError):
        extract_json("<think>I ran out of tokens before answering")


# Featherless returned R1's thinking without the </think> tag (smoke test, Dec 21).
UNMARKED = (
    "Okay, I need to write test inputs for average. A draft:\n"
    "```python\ndef average(nums):\n    return sum(nums) / len(nums) if nums else 0.0\n```\n"
    "Edge cases: an empty list, or a dict like {'a': 1}? No, lists only. "
    'Maybe {"inputs": [[1]]} is enough... no, add more.\n'
    "So the final answer is:\n"
    '```json\n{"reference": "def average(nums):\\n    return 0.0", "inputs": [[[]], [[2, 4]]]}\n```'
)


def test_last_object_after_unmarked_thinking():
    assert extract_json(UNMARKED) == {
        "reference": "def average(nums):\n    return 0.0",
        "inputs": [[[]], [[2, 4]]],
    }


def test_last_object_without_a_fence():
    text = 'Thinking {not json} and {"code": "draft"} then\n{"code": "final"}'
    assert extract_json(text) == {"code": "final"}


def test_earlier_rules_still_win():
    # A reply the old rules parse keeps the old result.
    assert extract_json('```json\n{"a": 1}\n```\nlater {"a": 2}') == {"a": 1}


# Lenient pass: real failures from the R1 Tester smoke test on Dec 21 (shortened).
NEWLINES_BETWEEN_ITEMS = (
    "So the tests should cover empty lists and negatives.\n\n\n"
    '{"reference": "def average(nums: list) -> float:\\n    if not nums:\\n'
    '        return 0.0\\n    return sum(nums) / len(nums)", '
    '"inputs": [[],\\n    [0],\\n    [1, 2, 3]\\n]}'
)
BAD_ESCAPE = (
    "This should handle all valid inputs.\n\n\n"
    '{"code": "import re\\n\\ndef parse_int(text: str) -> int:\\n'
    "    if re.fullmatch(r'^[+-]?\\d+$', text):\\n        return int(text)\\n"
    '    return 0"}'
)
PYTHON_LITERALS = (
    "Final answer:\n```json\n"
    '{"reference": "def unique_in_order(items):\\n    return items",\n'
    "  \"inputs\": [[], [1, 'a', 1, 'b'], [None, 1, None]]}\n```"
)
EXPRESSION = 'Done.\n{"reference": "def f(n): return n", "inputs": [[0], [10**18]]}'
PROSE_ONLY = "1. **Empty list**: `[]` -> Expected Output: `None`\n2. **One item**: `[5]` -> `5`"


def test_lenient_newlines_between_items():
    obj = extract_json(NEWLINES_BETWEEN_ITEMS)
    assert obj["inputs"] == [[], [0], [1, 2, 3]]
    assert obj["reference"].startswith("def average")


def test_lenient_invalid_escape():
    assert "\\d+" in extract_json(BAD_ESCAPE)["code"]


def test_lenient_python_literals():
    obj = extract_json(PYTHON_LITERALS)
    assert obj["inputs"] == [[], [1, "a", 1, "b"], [None, 1, None]]


def test_expressions_and_prose_stay_malformed():
    for text in (EXPRESSION, PROSE_ONLY):
        with pytest.raises(ValueError):
            extract_json(text)


def test_parse_quality_labels():
    from capylab.llm.structured import parse_quality

    assert parse_quality('{"code": "x = 1"}') == "strict"
    assert parse_quality(UNMARKED) == "strict"
    assert parse_quality(NEWLINES_BETWEEN_ITEMS) == "repaired"
    assert parse_quality(PYTHON_LITERALS) == "repaired"
    assert parse_quality(EXPRESSION) == "failed"
