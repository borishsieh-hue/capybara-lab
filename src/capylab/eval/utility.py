"""Utility-gated admission: keep a Coder lesson only if it changes outcomes on earlier problems.

Relevance is a poor admission test (docs/results-2026-12-30.md): lessons a labeller marks
relevant rarely change what the model writes. Here each Coder lesson is tried on the
``neighbors`` earlier problems most similar to it (its own source problem usually among them).
The Coder writes a first solution with and without the lesson, and the statement's public
examples decide whether it passes (hidden tests are not used: this is what a deployed system
could do). A lesson's utility is the sum over its problems of (pass with the lesson) minus (the
no-lesson pass rate); lessons with utility > 0 are admitted.

The result file is read by ``memory.admit`` (``capylab pilot --memory-admit``): Coder lessons
not admitted are dropped, all other lessons are kept.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from capylab.config import PairedConfig
from capylab.eval.frozen_memory import FrozenMemory, load_snapshot
from capylab.eval.heldout import HeldoutProblem, load_heldout
from capylab.eval.paired import Pair, _solution, public_examples
from capylab.memory.retrieval import make_embedder
from capylab.schemas import Lesson
from capylab.tracing import Tracer


def _has_examples(p: HeldoutProblem) -> bool:
    checks = p.examples if p.examples is not None else public_examples(p.prompt, p.entry_point)
    return bool(checks)


def neighbours(lessons: list[Lesson], problems: list[HeldoutProblem], n: int) -> dict[str, list]:
    """The ``n`` problems most similar to each lesson (hashed word match), source first."""
    emb = make_embedder("hashing")
    pv = emb.embed([p.prompt for p in problems])
    lv = emb.embed([x.text for x in lessons])
    sims = lv @ pv.T
    out = {}
    for i, lesson in enumerate(lessons):
        order = [problems[j].task_id for j in np.argsort(-sims[i], kind="stable")]
        src = lesson.source_task.split("#")[0] if lesson.source_task else ""
        ids = [src] if src in order else []
        out[lesson.id] = (ids + [t for t in order if t != src])[:n]
    return out


def _attempt(cfg, client, sandbox, trace_dir: Path, problem, lesson, offset: int) -> bool:
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{problem.task_id}-{lesson.id if lesson else 'none'}")
    trace = Tracer(trace_dir / f"{name}-{offset}.jsonl", name, key_env=cfg.llm.api_key_env)
    memory = FrozenMemory([lesson], k=1, seed=cfg.seed) if lesson else None
    pair = Pair(cfg, client, sandbox, trace, problem, memory=memory)
    if lesson:
        pair._lessons = {"coder": memory.render([lesson])}
    pair.seed_offset = offset
    trace.bind(task=problem.task_id)
    code = _solution(pair.ask("initial"))
    return pair.check_examples(code, "utility")[1]


def lesson_utility(
    cfg: PairedConfig,
    client,
    sandbox,
    *,
    memory_run: Path,
    generation: int,
    source: str,
    out: Path,
    neighbors: int = 3,
    baseline_samples: int = 2,
    workers: int = 8,
) -> dict:
    lessons = [x for x in load_snapshot(memory_run, generation) if x.author == "coder"]
    problems = [p for p in load_heldout(source) if _has_examples(p)]
    if not lessons or not problems:
        raise ValueError("Need Coder lessons and earlier problems with public examples")
    near = neighbours(lessons, problems, neighbors)
    by_id = {p.task_id: p for p in problems}
    trace_dir = out.parent / (out.stem + "-traces")
    used = sorted({t for ts in near.values() for t in ts})
    jobs = [(t, None, 1000 * s) for t in used for s in range(baseline_samples)]
    jobs += [(t, x, 0) for x in lessons for t in near[x.id]]

    def run(job):
        task, lesson, offset = job
        try:
            return job, _attempt(cfg, client, sandbox, trace_dir, by_id[task], lesson, offset)
        except Exception as exc:  # one failed call must not stop the others
            return job, f"error: {type(exc).__name__}"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run, jobs))
    base: dict[str, list[bool]] = {}
    tried: dict[str, dict[str, bool]] = {x.id: {} for x in lessons}
    errors = 0
    for (task, lesson, _), ok in results:
        if not isinstance(ok, bool):
            errors += 1
            continue
        if lesson is None:
            base.setdefault(task, []).append(ok)
        else:
            tried[lesson.id][task] = ok
    rate = {t: sum(v) / len(v) for t, v in base.items() if v}
    report: dict = {"lessons": {}, "admitted": [], "errors": errors, "source": source}
    for x in lessons:
        gains = [float(ok) - rate[t] for t, ok in tried[x.id].items() if t in rate]
        utility = round(sum(gains), 3) if gains else None
        report["lessons"][x.id] = dict(
            text=x.text, problems=near[x.id], with_lesson=tried[x.id], utility=utility
        )
        if utility is not None and utility > 0:
            report["admitted"].append(x.id)
    report["baseline"] = rate
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_admitted(path: str | Path) -> set[str]:
    return set(json.loads(Path(path).read_text(encoding="utf-8"))["admitted"])
