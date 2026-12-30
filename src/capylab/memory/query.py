"""Retrieval query: the problem statement, or a short summary of what the problem needs.

Contest statements are long and often open with a story; an embedder with a short input limit
(MiniLM reads about 256 tokens) sees only the story, and word matching is diluted by story
words. ``summary`` asks the model, before anything else, to describe in a few sentences the
technique, input format and pitfalls the problem involves, and retrieves with that instead.
The agents never see the summary; it is used only to pick lessons.
"""

from __future__ import annotations

from capylab.agents.prompts import JSON_RULE, UNTRUSTED_RULE
from capylab.llm.base import Message
from capylab.llm.structured import extract_json

QUERY_MODES = ("statement", "summary")


def query_messages(statement: str, limit: int = 6000) -> list[Message]:
    text = statement if len(statement) <= limit else statement[:limit] + " ..."
    return [
        Message("system", f"{UNTRUSTED_RULE} {JSON_RULE}"),
        Message(
            "user",
            "Read the programming problem below. Do not solve it and do not write code.\n"
            "In two or three short sentences, name the algorithm or data structure it most "
            "likely needs, its input and output format, and the edge cases or pitfalls that a "
            "solution and its tests must handle (limits, empty or extreme inputs, overflow, "
            "time limits). Use general technical words, not the story's names.\n"
            'Reply as {"query": "<your sentences>"}.\n\n'
            f"<problem>\n{text}\n</problem>",
        ),
    ]


def parse_query(text: str) -> str | None:
    try:
        obj = extract_json(text)
    except (ValueError, RecursionError):
        return None
    q = obj.get("query") if isinstance(obj, dict) else None
    return q.strip() if isinstance(q, str) and q.strip() else None
