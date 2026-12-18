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
