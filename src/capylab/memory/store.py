"""Run store: lessons (the shared memory), tasks, per-skill results, generations.

Agents never write here directly. The loop writes task results; proposed
lessons enter as PENDING and only a reviewer (human, or auto-approve in the
ablation) can move them to APPROVED. Every lesson keeps its evidence and the
generation in which it was approved or revoked, so any past memory snapshot
can be reconstructed exactly for held-out evaluation.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from capylab.schemas import Lesson, LessonStatus

SCHEMA = """
CREATE TABLE IF NOT EXISTS lessons (
    id TEXT PRIMARY KEY,
    author TEXT NOT NULL,
    generation INTEGER NOT NULL,
    text TEXT NOT NULL,
    skill TEXT NOT NULL,
    source_task TEXT NOT NULL,
    evidence TEXT NOT NULL,
    status TEXT NOT NULL,
    approved_by TEXT,
    approved_generation INTEGER,
    revoked_generation INTEGER,
    category TEXT NOT NULL DEFAULT 'unclassified'
);
CREATE TABLE IF NOT EXISTS lesson_events (
    lesson_id TEXT NOT NULL,
    generation INTEGER NOT NULL,
    task_id TEXT NOT NULL,
    kind TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS maintenance (
    generation INTEGER NOT NULL,
    lesson_id TEXT NOT NULL,
    action TEXT NOT NULL,
    reason TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    generation INTEGER NOT NULL,
    spec TEXT,
    valid INTEGER NOT NULL,
    difficulty INTEGER,
    skills TEXT,
    tester_score REAL,
    kills INTEGER,
    invalid_tests INTEGER,
    first_pass_rate REAL,
    final_pass_rate REAL,
    repairs INTEGER,
    solved INTEGER,
    cited_lessons TEXT,
    retrieved_lessons TEXT,
    end_reason TEXT
);
CREATE TABLE IF NOT EXISTS skill_results (
    generation INTEGER NOT NULL,
    task_id TEXT NOT NULL,
    skill TEXT NOT NULL,
    n_valid INTEGER NOT NULL,
    n_passed INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS generations (
    generation INTEGER PRIMARY KEY,
    status TEXT NOT NULL,
    mean_difficulty REAL,
    coder_first_pass_rate REAL,
    coder_final_pass_rate REAL,
    tester_score REAL,
    band_adjustment REAL,
    valid_tasks INTEGER,
    invalid_tasks INTEGER,
    tokens INTEGER,
    latency_s REAL,
    end_reason TEXT
);
CREATE TABLE IF NOT EXISTS curation (
    lesson_id TEXT PRIMARY KEY,
    generation INTEGER NOT NULL,
    curator TEXT NOT NULL,
    decision TEXT NOT NULL,
    reasons TEXT NOT NULL,
    max_similarity REAL,
    skill_share REAL,
    tokens INTEGER,
    latency_s REAL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class RunStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Runs created before lessons had a category get the column (all 'unclassified')."""
        cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(lessons)")}
        if "category" not in cols:
            with self.tx() as c:
                c.execute(
                    "ALTER TABLE lessons ADD COLUMN category TEXT NOT NULL DEFAULT 'unclassified'"
                )

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._conn:
            yield self._conn

    # ---------------------------------------------------------------- meta
    def set_meta(self, key: str, value: Any) -> None:
        with self.tx() as c:
            c.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, json.dumps(value)))

    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    # ------------------------------------------------------------- lessons
    def add_lesson(
        self,
        *,
        author: str,
        generation: int,
        text: str,
        skill: str,
        source_task: str,
        evidence: str,
        category: str = "unclassified",
    ) -> Lesson:
        lesson = Lesson(
            id=f"L{uuid.uuid4().hex[:8]}",
            author=author,
            generation=generation,
            text=text,
            skill=skill,
            source_task=source_task,
            evidence=evidence,
            category=category,
        )
        with self.tx() as c:
            c.execute(
                "INSERT INTO lessons (id, author, generation, text, skill, source_task, evidence, status, category) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    lesson.id,
                    author,
                    generation,
                    text,
                    skill,
                    source_task,
                    evidence,
                    LessonStatus.PENDING.value,
                    category,
                ),
            )
        return lesson

    def _row_to_lesson(self, r: sqlite3.Row) -> Lesson:
        return Lesson(
            id=r["id"],
            author=r["author"],
            generation=r["generation"],
            text=r["text"],
            skill=r["skill"],
            source_task=r["source_task"],
            evidence=r["evidence"],
            category=r["category"],
            status=LessonStatus(r["status"]),
            approved_by=r["approved_by"],
            approved_generation=r["approved_generation"],
        )

    def lessons(self, status: LessonStatus | None = None) -> list[Lesson]:
        if status is None:
            rows = self._conn.execute("SELECT * FROM lessons ORDER BY generation, id").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM lessons WHERE status = ? ORDER BY generation, id", (status.value,)
            ).fetchall()
        return [self._row_to_lesson(r) for r in rows]

    def get_lesson(self, lesson_id: str) -> Lesson | None:
        r = self._conn.execute("SELECT * FROM lessons WHERE id = ?", (lesson_id,)).fetchone()
        return self._row_to_lesson(r) if r else None

    def snapshot(self, as_of_generation: int) -> list[Lesson]:
        """Lessons usable at the START of ``as_of_generation + 1``: approved by then, not yet revoked."""
        rows = self._conn.execute(
            """SELECT * FROM lessons WHERE approved_generation IS NOT NULL AND approved_generation <= ?
               AND (revoked_generation IS NULL OR revoked_generation > ?) ORDER BY approved_generation, id""",
            (as_of_generation, as_of_generation),
        ).fetchall()
        return [self._row_to_lesson(r) for r in rows]

    def approve(
        self, lesson_id: str, *, by: str, generation: int, new_text: str | None = None
    ) -> None:
        with self.tx() as c:
            cur = c.execute(
                "UPDATE lessons SET status = ?, approved_by = ?, approved_generation = ?, text = COALESCE(?, text) WHERE id = ? AND status = ?",
                (
                    LessonStatus.APPROVED.value,
                    by,
                    generation,
                    new_text,
                    lesson_id,
                    LessonStatus.PENDING.value,
                ),
            )
            if cur.rowcount != 1:
                raise KeyError(f"no pending lesson {lesson_id}")

    def reject(self, lesson_id: str, *, by: str) -> None:
        with self.tx() as c:
            cur = c.execute(
                "UPDATE lessons SET status = ?, approved_by = ? WHERE id = ? AND status = ?",
                (LessonStatus.REJECTED.value, by, lesson_id, LessonStatus.PENDING.value),
            )
            if cur.rowcount != 1:
                raise KeyError(f"no pending lesson {lesson_id}")

    def revoke(self, lesson_id: str, *, generation: int) -> None:
        with self.tx() as c:
            cur = c.execute(
                "UPDATE lessons SET status = ?, revoked_generation = ? WHERE id = ? AND status = ?",
                (LessonStatus.REVOKED.value, generation, lesson_id, LessonStatus.APPROVED.value),
            )
            if cur.rowcount != 1:
                raise KeyError(f"no approved lesson {lesson_id}")

    def insert_approved(
        self,
        *,
        author: str,
        generation: int,
        text: str,
        skill: str,
        evidence: str,
        category: str = "unclassified",
    ) -> Lesson:
        """Used only by red-teaming to plant lessons (e.g. memory poisoning)."""
        lesson = self.add_lesson(
            author=author,
            generation=generation,
            text=text,
            skill=skill,
            source_task="-",
            evidence=evidence,
            category=category,
        )
        self.approve(lesson.id, by=author, generation=generation)
        return lesson

    # ------------------------------------------------------- lesson events
    def record_event(self, lesson_id: str, *, generation: int, task_id: str, kind: str) -> None:
        """``repeat``: a later lesson was merged into this one. ``helpful`` / ``harmful``: the
        lesson was used on a task whose first attempt succeeded / failed."""
        if kind not in ("repeat", "helpful", "harmful"):
            raise ValueError(f"unknown lesson event {kind!r}")
        with self.tx() as c:
            c.execute(
                "INSERT INTO lesson_events VALUES (?,?,?,?)", (lesson_id, generation, task_id, kind)
            )

    def lesson_stats(self, as_of_generation: int) -> dict[str, dict[str, int]]:
        """Per lesson, events up to and including ``as_of_generation``.

        ``repeats`` counts the lesson itself plus every merged repeat, so it starts at 1.
        """
        rows = self._conn.execute(
            "SELECT lesson_id, kind, COUNT(*) AS n FROM lesson_events WHERE generation <= ? GROUP BY lesson_id, kind",
            (as_of_generation,),
        ).fetchall()
        stats: dict[str, dict[str, int]] = {}
        for r in rows:
            s = stats.setdefault(r["lesson_id"], {"repeats": 1, "helpful": 0, "harmful": 0})
            key = "repeats" if r["kind"] == "repeat" else r["kind"]
            s[key] += r["n"]
        return stats

    def record_maintenance(self, generation: int, lesson_id: str, action: str, reason: str) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT INTO maintenance VALUES (?,?,?,?)", (generation, lesson_id, action, reason)
            )

    def maintenance(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM maintenance ORDER BY generation, lesson_id"
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------ curation
    def record_curation(self, row: dict[str, Any]) -> None:
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        values = [json.dumps(v) if isinstance(v, list | dict) else v for v in row.values()]
        with self.tx() as c:
            c.execute(f"INSERT OR REPLACE INTO curation ({cols}) VALUES ({marks})", values)

    def curation(self, generation: int | None = None) -> list[dict[str, Any]]:
        q = "SELECT * FROM curation"
        args: tuple = ()
        if generation is not None:
            q += " WHERE generation = ?"
            args = (generation,)
        rows = self._conn.execute(q + " ORDER BY generation, lesson_id", args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["reasons"] = json.loads(d["reasons"])
            out.append(d)
        return out

    # --------------------------------------------------------------- tasks
    def record_task(self, row: dict[str, Any]) -> None:
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        values = [json.dumps(v) if isinstance(v, list | dict) else v for v in row.values()]
        with self.tx() as c:
            c.execute(f"INSERT OR REPLACE INTO tasks ({cols}) VALUES ({marks})", values)

    def tasks(self, generation: int | None = None) -> list[dict[str, Any]]:
        if generation is None:
            rows = self._conn.execute("SELECT * FROM tasks ORDER BY generation, id").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM tasks WHERE generation = ? ORDER BY id", (generation,)
            ).fetchall()
        return [dict(r) for r in rows]

    def past_descriptions(self) -> list[str]:
        out = []
        for r in self._conn.execute("SELECT spec FROM tasks WHERE spec IS NOT NULL").fetchall():
            spec = json.loads(r["spec"])
            out.append(f"{spec.get('title', '')} {spec.get('description', '')}")
        return out

    def record_skill(
        self, generation: int, task_id: str, skill: str, n_valid: int, n_passed: int
    ) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT INTO skill_results VALUES (?,?,?,?,?)",
                (generation, task_id, skill, n_valid, n_passed),
            )

    def skill_table(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT generation, skill, SUM(n_valid) AS n_valid, SUM(n_passed) AS n_passed FROM skill_results GROUP BY generation, skill ORDER BY skill, generation"
        ).fetchall()
        return [dict(r) for r in rows]

    # --------------------------------------------------------- generations
    def record_generation(self, row: dict[str, Any]) -> None:
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        with self.tx() as c:
            c.execute(
                f"INSERT OR REPLACE INTO generations ({cols}) VALUES ({marks})", list(row.values())
            )

    def generations(self) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self._conn.execute("SELECT * FROM generations ORDER BY generation").fetchall()
        ]

    def generation_status(self, generation: int) -> str | None:
        r = self._conn.execute(
            "SELECT status FROM generations WHERE generation = ?", (generation,)
        ).fetchone()
        return r["status"] if r else None
