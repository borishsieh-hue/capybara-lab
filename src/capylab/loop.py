"""The generation loop: episodes, scoring, review, termination.

State lives in ``<run_dir>/run.db`` (SQLite) and is checkpointed after every
task, so an interrupted run resumes where it stopped. With human review the
run pauses at the end of each generation (status ``awaiting_review``) until
``capylab review`` has decided every pending lesson.

Termination rules (all logged with a reason):
* ``max_generations``     - configured number of generations reached
* ``difficulty_stalled``  - mean difficulty did not rise for ``stall_generations`` generations
* ``token_budget``        - a generation exceeded its token budget (remaining tasks skipped)
* ``awaiting_review``     - paused for a human; resume after review
"""

from __future__ import annotations

import itertools
import json
import random
import statistics
from dataclasses import dataclass
from pathlib import Path

import yaml

from capylab.config import CuratorType, ExperimentConfig, ReviewMode
from capylab.episode import EpisodeEnv, run_episode
from capylab.llm.base import LLMClient, make_client
from capylab.memory.curator import Curator, curate_generation
from capylab.memory.retrieval import make_embedder
from capylab.memory.store import RunStore
from capylab.memory.weakness import build_weakness_map, render_weakness_map, weakness_map_json
from capylab.sandbox.backends import make_sandbox
from capylab.sandbox.base import Sandbox
from capylab.schemas import LessonStatus
from capylab.scoring import band_adjustment
from capylab.tracing import TokenMeter, Tracer


@dataclass
class RunOutcome:
    run_dir: Path
    status: str  # "complete" | "awaiting_review"
    end_reason: str
    generations_completed: int


def difficulty_range(
    prev: int | None, last_rate: float | None, cfg: ExperimentConfig
) -> tuple[int, int]:
    if prev is None:
        return (1, 3)
    lo = prev
    if last_rate is not None and last_rate < cfg.loop.difficulty_band[0]:
        lo = prev - 1  # the Coder is overwhelmed: allow one step back
    lo = max(1, min(lo, 10))
    hi = max(lo, min(prev + cfg.loop.max_difficulty_jump, 10))
    return lo, hi


FEEDBACK_HIDDEN = "(not available in this condition)"


def reset_memory(store: RunStore, after_generation: int) -> list[str]:
    """Revoke every lesson approved up to ``after_generation``.

    Revoked at ``after_generation`` so ``snapshot(after_generation)`` (the memory used by the
    next generation and by held-out evaluation of that snapshot) no longer contains them.
    Idempotent: already-revoked lessons are not approved any more.
    """
    ids = [
        lesson.id
        for lesson in store.lessons(LessonStatus.APPROVED)
        if lesson.approved_generation is not None and lesson.approved_generation <= after_generation
    ]
    for lesson_id in ids:
        store.revoke(lesson_id, generation=after_generation)
    return ids


def _summary_text(row: dict | None) -> str:
    if not row:
        return "(first generation)"
    return (
        f"generation {row['generation']}: mean difficulty {row['mean_difficulty']:.1f}, "
        f"Coder first-attempt pass rate {row['coder_first_pass_rate']:.0%}, "
        f"final pass rate {row['coder_final_pass_rate']:.0%}, Tester score {row['tester_score']:.1f} "
        f"(band adjustment {row['band_adjustment']:+.0f}), invalid tasks {row['invalid_tasks']}"
    )


def _mean(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else 0.0


def finalize_generation(
    store: RunStore, cfg: ExperimentConfig, gen: int, meter: TokenMeter, reason: str
) -> dict:
    tasks = store.tasks(gen)
    valid = [t for t in tasks if t["valid"] and t["first_pass_rate"] is not None]
    first = _mean([t["first_pass_rate"] for t in valid])
    row = {
        "generation": gen,
        "status": "scored",
        "mean_difficulty": _mean([t["difficulty"] for t in valid]),
        "coder_first_pass_rate": first,
        "coder_final_pass_rate": _mean([t["final_pass_rate"] for t in valid]),
        "tester_score": sum(t["tester_score"] for t in tasks),
        "band_adjustment": band_adjustment(first, cfg.loop.difficulty_band) if valid else 0.0,
        "valid_tasks": len(valid),
        "invalid_tasks": len(tasks) - len(valid),
        "tokens": meter.total,
        "latency_s": round(meter.latency_s, 2),
        "end_reason": reason,
    }
    row["tester_score"] += row["band_adjustment"]
    store.record_generation(row)
    return row


def review_auto(store: RunStore, gen: int, curator: Curator | None = None) -> int:
    """Approve the generation's pending lessons, through the curator if one is configured."""
    if curator is not None and curator.cfg.type != CuratorType.NONE:
        return curate_generation(store, gen, curator)["approved"]
    n = 0
    for lesson in store.lessons(LessonStatus.PENDING):
        if lesson.generation == gen:
            store.approve(lesson.id, by="auto", generation=gen)
            n += 1
    return n


def _stalled(store: RunStore, window: int) -> bool:
    gens = [g for g in store.generations() if g["status"] == "complete" and g["valid_tasks"]]
    if len(gens) <= window:
        return False
    recent = [g["mean_difficulty"] for g in gens[-(window + 1) :]]
    return all(b <= a for a, b in itertools.pairwise(recent))


def run_experiment(
    cfg: ExperimentConfig, *, client: LLMClient | None = None, sandbox: Sandbox | None = None
) -> RunOutcome:
    client = client or make_client(cfg.llm)
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = run_dir / "config.yaml"
    if not cfg_path.exists():
        cfg_path.write_text(
            yaml.safe_dump(json.loads(cfg.model_dump_json()), sort_keys=False), encoding="utf-8"
        )

    store = RunStore(run_dir / "run.db")
    tracer = Tracer(run_dir / "trace.jsonl", run_id=run_dir.name, key_env=cfg.llm.api_key_env)
    sandbox = sandbox or make_sandbox(cfg.sandbox)
    embedder = make_embedder(cfg.memory.embedder)
    store.set_meta("condition", cfg.condition)
    store.set_meta("mode", cfg.mode.value)
    store.set_meta("retrieval", cfg.memory.retrieval.value)
    store.set_meta("curator", cfg.memory.curator.type.value)
    store.set_meta("tester_reads", cfg.memory.tester_reads)
    store.set_meta("feedback", cfg.feedback.model_dump())
    curator = Curator(cfg.memory.curator, embedder, client=client, llm_cfg=cfg, tracer=tracer)

    end_reason = "max_generations"
    completed = 0
    try:
        for gen in range(1, cfg.loop.generations + 1):
            status = store.generation_status(gen)
            if status == "complete":
                completed = gen
                continue
            if status in ("scored", "awaiting_review"):
                if cfg.memory.review == ReviewMode.HUMAN and any(
                    lesson.generation == gen for lesson in store.lessons(LessonStatus.PENDING)
                ):
                    _mark(store, gen, "awaiting_review")
                    return RunOutcome(run_dir, "awaiting_review", "awaiting_review", completed)
                if cfg.memory.review == ReviewMode.AUTO:
                    review_auto(store, gen, curator)
                _mark(store, gen, "complete")
                completed = gen
                if _stalled(store, cfg.loop.stall_generations):
                    end_reason = "difficulty_stalled"
                    break
                continue

            # deterministic per (seed, generation) so a resumed run draws the same numbers
            rng = random.Random(f"{cfg.seed}-{gen}")
            prev_rows = [g for g in store.generations() if g["generation"] == gen - 1]
            prev = prev_rows[0] if prev_rows else None
            prev_diff = round(prev["mean_difficulty"]) if prev and prev["valid_tasks"] else None
            wmap = build_weakness_map(
                store.skill_table(), cfg.loop.mastery_threshold, cfg.loop.mastery_generations
            )
            meter = TokenMeter()
            tracer.meter = meter
            reset = cfg.memory.reset_after_generation
            if reset is not None and gen == reset + 1:
                revoked = reset_memory(store, reset)
                tracer.bind(generation=gen)
                tracer.event("memory_reset", after_generation=reset, revoked=revoked)
            env = EpisodeEnv(
                cfg=cfg,
                client=client,
                sandbox=sandbox,
                store=store,
                tracer=tracer,
                embedder=embedder,
                rng=rng,
                generation=gen,
                memory=store.snapshot(gen - 1) if cfg.uses_memory else [],
                memory_stats=store.lesson_stats(gen - 1) if cfg.uses_memory else {},
                weakness_map=(
                    render_weakness_map(wmap) if cfg.feedback.weakness_map else FEEDBACK_HIDDEN
                ),
                last_generation=(
                    _summary_text(prev) if cfg.feedback.score_summary else FEEDBACK_HIDDEN
                ),
                difficulty_range=difficulty_range(
                    prev_diff, prev["coder_first_pass_rate"] if prev else None, cfg
                ),
                previous_difficulty=prev_diff,
                recent_titles=[json.loads(t["spec"])["title"] for t in store.tasks() if t["spec"]],
            )
            tracer.bind(generation=gen)
            tracer.event(
                "generation_start",
                memory_size=len(env.memory),
                difficulty_range=env.difficulty_range,
                weakness_map=weakness_map_json(wmap),
            )
            gen_reason = "tasks_done"
            done = len(store.tasks(gen))
            for _ in range(done, cfg.loop.tasks_per_generation):
                if meter.total >= cfg.loop.token_budget_per_generation:
                    gen_reason = "token_budget"
                    tracer.event("budget_exhausted", tokens=meter.total)
                    break
                run_episode(env)
            row = finalize_generation(store, cfg, gen, meter, gen_reason)
            tracer.bind(task_id=None, role=None)
            tracer.event("generation_end", **row)

            if cfg.memory.review == ReviewMode.AUTO:
                review_auto(store, gen, curator)
            elif any(lesson.generation == gen for lesson in store.lessons(LessonStatus.PENDING)):
                _mark(store, gen, "awaiting_review")
                return RunOutcome(run_dir, "awaiting_review", "awaiting_review", completed)
            _mark(store, gen, "complete")
            completed = gen
            if _stalled(store, cfg.loop.stall_generations):
                end_reason = "difficulty_stalled"
                break
        _write_summary(store, run_dir, end_reason)
        return RunOutcome(run_dir, "complete", end_reason, completed)
    finally:
        store.close()


def _mark(store: RunStore, gen: int, status: str) -> None:
    with store.tx() as c:
        c.execute("UPDATE generations SET status = ? WHERE generation = ?", (status, gen))


def _write_summary(store: RunStore, run_dir: Path, end_reason: str) -> None:
    summary = {
        "run": run_dir.name,
        "end_reason": end_reason,
        "generations": store.generations(),
        "lessons": {s.value: len(store.lessons(s)) for s in LessonStatus},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
