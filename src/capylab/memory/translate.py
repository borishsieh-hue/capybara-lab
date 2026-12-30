"""Role translation: rewrite the Tester's lessons as checks the Coder can apply.

A Tester lesson says which inputs break a wrong approach ("When nodes have an outgoing-edge
limit, test a node with many edges and a small threshold, because ..."). The Coder cannot use it
as written. Translation asks the model to restate it as something to do while writing the
solution ("When nodes have an outgoing-edge limit, enforce the limit per node before ...").
The translated lessons are stored as Coder lessons (``evidence.translated_from``) in a copy of
the memory, so the original memory stays unchanged and both can be tested.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from capylab.agents.prompts import JSON_RULE, UNTRUSTED_RULE, stream_lesson_ok
from capylab.llm.base import LLMClient, LLMError, Message
from capylab.llm.structured import extract_json
from capylab.memory.store import RunStore


def translate_messages(text: str, skill: str) -> list[Message]:
    return [
        Message("system", f"{UNTRUSTED_RULE} {JSON_RULE}"),
        Message(
            "user",
            "A tester wrote this lesson about inputs that break wrong solutions:\n"
            f"<lesson skill={skill!r}>\n{text}\n</lesson>\n\n"
            "Rewrite it for a PROGRAMMER who is writing the solution: what to implement, handle "
            "or check in the code so that such inputs do not break it. Keep the same problem "
            'feature. Use the form "When <feature>, <specific action in the solution>, because '
            '<why>." If the lesson has nothing a programmer can act on, return an empty list.\n'
            'Reply as {"lessons": [{"text": "When ..., ..., because ...", "skill": "snake_case"}]}.',
        ),
    ]


def translate_memory(
    src: Path,
    generation: int,
    out: Path,
    client: LLMClient,
    *,
    temperature: float = 0.7,
    max_tokens: int | None = None,
    seed: int | None = None,
) -> dict:
    """Copy ``src`` to ``out`` and add one translated Coder lesson per usable Tester lesson."""
    if out.exists():
        raise ValueError(f"{out} exists: choose another --out")
    out.mkdir(parents=True, mode=0o700)
    shutil.copyfile(src / "run.db", out / "run.db")
    store = RunStore(out / "run.db")
    added = skipped = 0
    try:
        tester = [x for x in store.snapshot(generation) if x.author == "tester"]
        for lesson in tester:
            options: dict[str, Any] = dict(temperature=temperature, seed=seed)
            if max_tokens:
                options["max_tokens"] = max_tokens
            try:
                reply = client.complete(translate_messages(lesson.text, lesson.skill), **options)
                obj = extract_json(reply.text)
                items = obj.get("lessons", []) if isinstance(obj, dict) else []
            except (LLMError, ValueError, RecursionError):
                items = []
            item = items[0] if items and isinstance(items[0], dict) else {}
            text = item.get("text") if isinstance(item.get("text"), str) else ""
            if not stream_lesson_ok(text):
                skipped += 1
                continue
            new = store.add_lesson(
                author="coder",
                generation=generation,
                text=text.strip(),
                skill=str(item.get("skill") or lesson.skill)[:60],
                source_task=lesson.source_task,
                evidence=json.dumps(dict(translated_from=lesson.id, outcome="translated")),
            )
            store.approve(new.id, by="translation", generation=generation)
            added += 1
    finally:
        store.close()
    summary = dict(
        source=str(src),
        generation=generation,
        tester_lessons=len(tester),
        added=added,
        skipped=skipped,
    )
    (out / "translation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
