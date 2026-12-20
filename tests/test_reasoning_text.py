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
