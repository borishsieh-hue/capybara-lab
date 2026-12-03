"""Curriculum and memory diversity per generation (RQ1).

For every generation of a run this computes, from ``run.db`` only:

* ``task_vendi``         - Vendi score of the valid tasks' title + description embeddings
* ``skill_entropy``      - Shannon entropy (bits) of target-skill counts over valid tasks
* ``distinct_skills``    - number of distinct target skills
* ``top_skill_share``    - share of skill mentions taken by the most common skill
* ``lesson_vendi``       - Vendi score of the lessons proposed in this generation
* ``lesson_near_dup``    - share of proposed lessons whose cosine to an earlier lesson in memory
                           (approved by the previous generation) is at least ``dup_threshold``
* ``memory_size``        - approved lessons usable by the next generation
* ``memory_vendi``       - Vendi score of that memory
* ``lessons_proposed`` / ``lessons_approved`` / ``lessons_rejected``

The Vendi score (Friedman & Dieng, 2023) is exp of the Shannon entropy of the eigenvalues of
K/n, where K is the cosine-similarity matrix: 1 when all items are identical, n when all are
orthogonal. It depends on the embedder, so compare runs only under the same embedder.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from capylab.memory.retrieval import Embedder, make_embedder
from capylab.memory.store import RunStore
from capylab.schemas import LessonStatus

FIELDS = [
    "run",
    "condition",
    "generation",
    "valid_tasks",
    "task_vendi",
    "skill_entropy",
    "distinct_skills",
    "top_skill_share",
    "lessons_proposed",
    "lessons_approved",
    "lessons_rejected",
    "lesson_vendi",
    "lesson_near_dup",
    "memory_size",
    "memory_vendi",
]


def vendi_score(vectors: np.ndarray) -> float:
    """Vendi score of row vectors (normalised here, so any embedder works)."""
    n = len(vectors)
    if n == 0:
        return float("nan")
    x = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    x = x / norms
    k = x @ x.T / n
    eig = np.linalg.eigvalsh(k)
    eig = eig[eig > 1e-12]
    return float(math.exp(-np.sum(eig * np.log(eig))))


def entropy_bits(counts: Counter) -> float:
    total = sum(counts.values())
    if total == 0:
        return float("nan")
    h = -sum((c / total) * math.log2(c / total) for c in counts.values() if c)
    return max(0.0, h)  # avoid -0.0


def near_duplicate_share(new: np.ndarray, earlier: np.ndarray, threshold: float) -> float:
    if len(new) == 0:
        return float("nan")
    if len(earlier) == 0:
        return 0.0
    sims = new @ earlier.T
    return float(np.mean(sims.max(axis=1) >= threshold))


def _embed(embedder: Embedder, texts: list[str]) -> np.ndarray:
    return embedder.embed(texts) if texts else np.zeros((0, 1), dtype=np.float32)


def run_diversity(
    run_dir: Path, embedder: Embedder | None = None, dup_threshold: float = 0.9
) -> list[dict]:
    embedder = embedder or make_embedder("hashing")
    store = RunStore(Path(run_dir) / "run.db")
    try:
        condition = store.get_meta("condition", "?")
        all_lessons = store.lessons()
        rows = []
        for g in store.generations():
            gen = g["generation"]
            tasks = [t for t in store.tasks(gen) if t["valid"] and t["spec"]]
            specs = [json.loads(t["spec"]) for t in tasks]
            task_vecs = _embed(embedder, [f"{s['title']}. {s['description']}" for s in specs])
            skills = Counter(s for t in tasks for s in json.loads(t["skills"] or "[]"))
            total = sum(skills.values())

            proposed = [m for m in all_lessons if m.generation == gen]
            prev_memory = store.snapshot(gen - 1)
            memory = store.snapshot(gen)
            lesson_vecs = _embed(embedder, [f"{m.skill} {m.text}" for m in proposed])
            prev_vecs = _embed(embedder, [f"{m.skill} {m.text}" for m in prev_memory])
            mem_vecs = _embed(embedder, [f"{m.skill} {m.text}" for m in memory])
            rows.append(
                {
                    "run": Path(run_dir).name,
                    "condition": condition,
                    "generation": gen,
                    "valid_tasks": len(tasks),
                    "task_vendi": vendi_score(task_vecs) if tasks else float("nan"),
                    "skill_entropy": entropy_bits(skills),
                    "distinct_skills": len(skills),
                    "top_skill_share": (max(skills.values()) / total) if total else float("nan"),
                    "lessons_proposed": len(proposed),
                    "lessons_approved": sum(
                        1 for m in proposed if m.approved_generation is not None
                    ),
                    "lessons_rejected": sum(
                        1 for m in proposed if m.status == LessonStatus.REJECTED
                    ),
                    "lesson_vendi": vendi_score(lesson_vecs) if proposed else float("nan"),
                    "lesson_near_dup": near_duplicate_share(
                        lesson_vecs, prev_vecs if prev_memory else np.zeros((0, 1)), dup_threshold
                    )
                    if proposed
                    else float("nan"),
                    "memory_size": len(memory),
                    "memory_vendi": vendi_score(mem_vecs) if memory else float("nan"),
                }
            )
        return rows
    finally:
        store.close()


def write_diversity(
    run_dirs: list[Path], out: Path, embedder_spec: str = "hashing", dup_threshold: float = 0.9
) -> Path:
    embedder = make_embedder(embedder_spec)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for run_dir in run_dirs:
            for row in run_diversity(run_dir, embedder, dup_threshold):
                w.writerow(
                    {
                        k: (round(v, 4) if isinstance(v, float) and not math.isnan(v) else v)
                        for k, v in row.items()
                    }
                )
    return out
