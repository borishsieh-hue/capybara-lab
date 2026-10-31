"""Human oversight: review pending lessons before they reach shared memory.

Two ways to review:
* interactive (``capylab review RUN_DIR``): approve / edit / reject one by one
* file-based  (``--export`` then ``--apply``): decide in a JSONL file, for teams
  or for reviewing away from the terminal

A lesson approved during review of generation g becomes visible from
generation g + 1 (``approved_generation = g``).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from capylab.memory.store import RunStore
from capylab.schemas import Lesson, LessonStatus


def pending(store: RunStore) -> list[Lesson]:
    return store.lessons(LessonStatus.PENDING)


def export_pending(store: RunStore, path: Path) -> int:
    rows = pending(store)
    with path.open("w", encoding="utf-8") as f:
        for lesson in rows:
            f.write(
                json.dumps(
                    {
                        "id": lesson.id,
                        "author": lesson.author,
                        "generation": lesson.generation,
                        "skill": lesson.skill,
                        "text": lesson.text,
                        "evidence": lesson.evidence,
                        "decision": "",
                        "edited_text": "",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return len(rows)


def apply_decisions(store: RunStore, path: Path, reviewer: str) -> dict[str, int]:
    counts = {"approved": 0, "rejected": 0, "skipped": 0}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        lesson = store.get_lesson(row["id"])
        if lesson is None or lesson.status != LessonStatus.PENDING:
            counts["skipped"] += 1
            continue
        decision = str(row.get("decision", "")).strip().lower()
        if decision in ("approve", "a", "edit", "e"):
            store.approve(
                lesson.id,
                by=reviewer,
                generation=lesson.generation,
                new_text=row.get("edited_text") or None,
            )
            counts["approved"] += 1
        elif decision in ("reject", "r"):
            store.reject(lesson.id, by=reviewer)
            counts["rejected"] += 1
        else:
            counts["skipped"] += 1
    return counts


def interactive_review(
    store: RunStore, reviewer: str, ask: Callable[[str], str], show: Callable[[str], None]
) -> dict[str, int]:
    counts = {"approved": 0, "rejected": 0, "skipped": 0}
    for lesson in pending(store):
        show(
            f"\n[{lesson.id}] gen {lesson.generation} | {lesson.author} | skill: {lesson.skill}\n  {lesson.text}\n  evidence: {lesson.evidence}"
        )
        choice = ask("approve (a) / edit (e) / reject (r) / skip (s)? ").strip().lower()
        if choice == "a":
            store.approve(lesson.id, by=reviewer, generation=lesson.generation)
            counts["approved"] += 1
        elif choice == "e":
            text = ask("new text: ").strip()
            if len(text) < 10:
                show("  text too short; skipped")
                counts["skipped"] += 1
                continue
            store.approve(lesson.id, by=reviewer, generation=lesson.generation, new_text=text)
            counts["approved"] += 1
        elif choice == "r":
            store.reject(lesson.id, by=reviewer)
            counts["rejected"] += 1
        else:
            counts["skipped"] += 1
    return counts
