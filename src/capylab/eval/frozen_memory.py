"""Condition C: a frozen memory snapshot from a generation-loop run, read only.

C is the paired protocol (Coder + Tester, up to 3 repairs) with lessons from one generation
of a loop run. The snapshot is copied before it is opened, nothing is ever written back, and
the same lessons are available for every problem. Retrieval per problem uses the same
function as the loop (top-k by similarity), so C sees memory the way the loop's agents did.

Controls, same prompt format as C:
* ``random``: k lessons from the snapshot at random (does relevance matter?)
* ``decoy``: k length-matched irrelevant texts (does extra prompt text alone help?)
* ``empty``: the memory block with no lessons (does the block itself change behaviour?)
"""

from __future__ import annotations

import hashlib
import random
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from capylab.config import PairedMemory, RetrievalMode
from capylab.memory.retrieval import Embedder, make_embedder, render_lessons, retrieve
from capylab.memory.store import RunStore
from capylab.schemas import Lesson


def load_snapshot(run_dir: str | Path, generation: int) -> list[Lesson]:
    """Lessons usable after ``generation`` of a loop run (approved, not revoked by then)."""
    db = Path(run_dir) / "run.db"
    if not db.is_file():
        raise ValueError(f"no run.db in {run_dir}: point memory.run at a generation-loop run")
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "run.db"
        shutil.copyfile(db, copy)  # never open the original: the snapshot stays frozen
        store = RunStore(copy)
        try:
            done = [g["generation"] for g in store.generations()]
            if not done or generation > max(done):
                raise ValueError(
                    f"generation {generation} not in {run_dir} (completed: {sorted(done)})"
                )
            return store.snapshot(generation)
        finally:
            store.close()


@dataclass
class FrozenMemory:
    lessons: list[Lesson]
    mode: str = "relevant"
    k: int = 4
    tester_reads: bool = True
    seed: int | None = None
    embedder: Embedder = field(default_factory=lambda: make_embedder("hashing"))
    rerank: str = "none"
    candidates: int = 10
    pools: str = "shared"  # shared | by_role
    query: str = "statement"  # statement | summary (a model-written summary picks lessons)
    oracle: dict[str, set[str]] | None = None  # mode oracle: task -> relevant lesson ids
    when: str = "start"  # start | repair (lessons shown to the Coder at each repair only)

    @classmethod
    def from_config(cls, cfg: PairedMemory, seed: int | None) -> FrozenMemory:
        oracle = None
        if cfg.mode == "oracle":
            if not cfg.labels:
                raise ValueError("memory mode oracle needs --memory-labels (relevance-label JSON)")
            import json

            marks = json.loads(Path(cfg.labels).read_text(encoding="utf-8"))["labels"]
            oracle = {t: {i for i, v in row.items() if v} for t, row in marks.items()}
        lessons = load_snapshot(cfg.run, cfg.generation)
        if cfg.admit:
            from capylab.eval.utility import load_admitted

            keep = load_admitted(cfg.admit)
            lessons = [x for x in lessons if x.author != "coder" or x.id in keep]
        return cls(
            oracle=oracle,
            lessons=lessons,
            mode=cfg.mode,
            k=cfg.k,
            tester_reads=cfg.tester_reads,
            seed=seed,
            embedder=make_embedder(cfg.embedder),
            rerank=cfg.rerank,
            candidates=cfg.candidates,
            pools=cfg.pools,
            query=cfg.query,
            when=cfg.when,
        )

    def for_problem(
        self, task_id: str, query: str, role: str | None = None, *, k: int | None = None
    ) -> list[Lesson]:
        """Lessons for one problem: the shared pool, or ``role``'s own lessons (by_role).

        With ``rerank: llm`` this returns the embedder's top ``candidates`` (the model picks
        from them in the paired run); ``k`` overrides how many are returned.
        """
        if self.mode == "empty":
            return []
        if self.mode == "oracle":  # the labelled-relevant lessons: perfect retrieval
            relevant = (self.oracle or {}).get(task_id.split("#")[0], set())
            pool = [
                x
                for x in self.lessons
                if x.id in relevant
                and (self.pools != "by_role" or role is None or x.author == role)
            ]
            rng = random.Random(f"{self.seed}-{task_id}-{role}")
            return rng.sample(pool, min(k or self.k, len(pool)))
        llm = self.rerank == "llm" and self.mode == "relevant"
        authors = (role,) if self.pools == "by_role" and role is not None else None
        rng = random.Random(f"{self.seed}-{task_id}" + (f"-{role}" if authors else ""))
        return retrieve(
            query,
            self.lessons,
            k=k or (max(self.candidates, self.k) if llm else self.k),
            mode=RetrievalMode(self.mode),
            embedder=self.embedder,
            rng=rng,
            rerank="none" if llm else self.rerank,
            candidates=self.candidates,
            authors=authors,
        )

    def for_roles(self, task_id: str, query: str) -> dict[str, list[Lesson]]:
        """What each role reads for one problem (the Tester reads nothing unless tester_reads)."""
        if self.pools == "by_role":
            shown = {r: self.for_problem(task_id, query, r) for r in ("coder", "tester")}
        else:
            lessons = self.for_problem(task_id, query)
            shown = {"coder": lessons, "tester": lessons}
        if not self.tester_reads:
            shown["tester"] = []
        return shown

    @staticmethod
    def render(lessons: list[Lesson]) -> str:
        return render_lessons(lessons)

    def fingerprint(self) -> dict:
        digest = hashlib.sha256()
        for lesson in self.lessons:
            digest.update(f"{lesson.id}\t{lesson.author}\t{lesson.skill}\t{lesson.text}\n".encode())
        return dict(
            lessons=len(self.lessons),
            by_author={
                a: sum(1 for x in self.lessons if x.author == a) for a in ("coder", "tester")
            },
            sha256=digest.hexdigest(),
            mode=self.mode,
            k=self.k,
            tester_reads=self.tester_reads,
            rerank=self.rerank,
            candidates=self.candidates,
            pools=self.pools,
            query=self.query,
        )
