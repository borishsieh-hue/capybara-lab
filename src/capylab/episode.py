"""One task episode as a LangGraph state machine.

    propose -> retrieve -> code -> attack -> judge --(fail, repairs left)--> repair -> judge
                 |                              \\--(pass or out of repairs)--> score -> reflect -> END
                 \\--(task invalid)--> END

The LLM fills each node; the graph decides what runs next. Termination is
guaranteed: at most ``max_schema_retries`` per structured call and at most
``max_repairs`` repair rounds per task.
"""

from __future__ import annotations

import contextlib
import io
import json
import random
import uuid
import warnings
from dataclasses import dataclass
from typing import Any, TypedDict

# langgraph/langchain-core print a pending-deprecation warning on import and install their
# own warning filter while doing so; silence just that import.
with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
    warnings.simplefilter("ignore")
    from langgraph.graph import END, StateGraph

from capylab.agents import prompts
from capylab.agents.task_demos import DEMOS
from capylab.config import AgentMode, ExperimentConfig
from capylab.diagnostics import reason_counts, reference_error_kinds
from capylab.judge import check_reference, compute_expected, failure_feedback, judge
from capylab.llm.base import LLMClient, Message
from capylab.llm.structured import structured_call
from capylab.memory.retrieval import Embedder, render_lessons, retrieve
from capylab.memory.store import RunStore
from capylab.sandbox.base import ExecResult, Sandbox
from capylab.schemas import (
    AttackTests,
    CoderSolution,
    JudgeReport,
    Lesson,
    LessonStatus,
    ReflectionOutput,
    TaskSpec,
)
from capylab.scoring import invalid_task_score, score_task
from capylab.tracing import Tracer
from capylab.validation import validate_attack, validate_solution, validate_task


@dataclass
class EpisodeEnv:
    """Everything an episode needs, fixed for the whole generation."""

    cfg: ExperimentConfig
    client: LLMClient
    sandbox: Sandbox
    store: RunStore
    tracer: Tracer
    embedder: Embedder
    rng: random.Random
    generation: int
    memory: list[Lesson]  # snapshot at the start of the generation
    weakness_map: str
    last_generation: str
    difficulty_range: tuple[int, int]
    previous_difficulty: int | None
    recent_titles: list[str]


class EpisodeState(TypedDict, total=False):
    task_id: str
    task: dict[str, Any] | None
    task_errors: list[str]
    tester_lessons: list[str]
    coder_lessons: list[str]
    code: str
    cited: list[str]
    inputs: list[list[Any]]
    targets: list[str]
    expected: dict[str, Any]
    first_report: dict[str, Any]
    report: dict[str, Any]
    repairs: int
    end_reason: str
    score: dict[str, Any]
    proposed_lessons: list[str]
    reference_retries: int  # Tester corrections after check_reference (0 when off)
    refill: dict[str, Any]  # the optional invalid-input refill round, when it ran


def _system(env: EpisodeEnv, role: str) -> Message:
    if env.cfg.mode == AgentMode.SOLO:
        return Message("system", prompts.SOLO_SYSTEM)
    return Message("system", prompts.TESTER_SYSTEM if role == "tester" else prompts.CODER_SYSTEM)


def _call(env: EpisodeEnv, role: str, node: str, user: str, model_cls, validator=None):
    env.tracer.bind(role=role if env.cfg.mode == AgentMode.PAIR else "solo")
    return structured_call(
        env.client,
        [_system(env, role), Message("user", user)],
        model_cls,
        tracer=env.tracer,
        node=node,
        temperature=env.cfg.llm.temperature,
        max_tokens=env.cfg.llm.max_tokens,
        max_retries=env.cfg.loop.max_schema_retries,
        seed=env.rng.randrange(2**31),
        validator=validator,
    )


def _lessons_for(env: EpisodeEnv, query: str) -> list[Lesson]:
    return retrieve(
        query,
        env.memory,
        k=env.cfg.memory.k,
        mode=env.cfg.memory.retrieval,
        embedder=env.embedder,
        rng=env.rng,
    )


def _exec_to_dict(res: ExecResult) -> dict[str, Any]:
    return {
        "load_error": res.load_error,
        "fatal_error": res.fatal_error,
        "results": [{"ok": r.ok, "value": r.value, "error": r.error} for r in res.results],
    }


def _exec_from_dict(d: dict[str, Any]) -> ExecResult:
    from capylab.sandbox.base import CallResult

    return ExecResult(
        load_error=d["load_error"],
        fatal_error=d["fatal_error"],
        results=[CallResult(**r) for r in d["results"]],
    )


def build_episode_graph(env: EpisodeEnv):
    known_ids = {lesson.id for lesson in env.memory}
    # decoy texts carry ids D0..D9; citing them is allowed (they are what the Coder was shown)
    coder_known_ids = known_ids | {f"D{i}" for i in range(10)}
    tester_reads = env.cfg.memory.tester_reads
    loop_cfg = env.cfg.loop
    label_sources = loop_cfg.reflect_on_success or loop_cfg.reflect_on_rejected
    tester_known_ids = coder_known_ids if tester_reads else set()

    def propose(state: EpisodeState) -> EpisodeState:
        query = "task design attack"
        if env.cfg.feedback.weakness_map:
            # only steer retrieval by the weakness map when the Tester is allowed to see it
            query += " " + " ".join(env.weakness_map.splitlines()[1:4])
        tester_mem = _lessons_for(env, query) if tester_reads else []

        def task_rules(t: TaskSpec) -> list[str]:
            return validate_task(
                t,
                difficulty_range=env.difficulty_range,
                known_lesson_ids=tester_known_ids,
                past_descriptions=env.store.past_descriptions(),
                forced_skill=env.cfg.loop.forced_skill,
            )

        demo = None
        if env.cfg.loop.task_demo == "rotate":
            demo = env.rng.choice(DEMOS)
            env.tracer.event("task_demo", demo=demo["function_name"])
        res = _call(
            env,
            "tester",
            "propose",
            prompts.tester_propose(
                weakness_map=env.weakness_map,
                last_generation=env.last_generation,
                lessons=render_lessons(tester_mem),
                difficulty_range=env.difficulty_range,
                recent_titles=env.recent_titles,
                forced_skill=env.cfg.loop.forced_skill,
                demo=demo,
            ),
            TaskSpec,
            validator=task_rules,
        )
        if res.value is None:
            errors = res.errors[-1] if res.errors else ["no task"]
            env.tracer.event("task_rejected", stage="schema", errors=errors)
            return {
                "task": None,
                "task_errors": errors,
                "end_reason": "task_schema_failed",
            }
        task = res.value
        ref_errors = check_reference(task, env.sandbox)
        env.tracer.event(
            "check_reference", errors=ref_errors, kinds=reference_error_kinds(ref_errors)
        )
        # Optional bounded correction (loop.reference_retries, default 0 = discard).
        max_fixes = env.cfg.loop.reference_retries
        fixes = 0
        while ref_errors and fixes < max_fixes:
            fixes += 1
            fix = _call(
                env,
                "tester",
                "fix_reference",
                prompts.tester_fix_reference(
                    task=task, errors=ref_errors, attempt=fixes, max_attempts=max_fixes, demo=demo
                ),
                TaskSpec,
                validator=task_rules,
            )
            if fix.value is None:
                env.tracer.event(
                    "reference_retry",
                    attempt=fixes,
                    outcome="schema_failed",
                    errors=fix.errors[-1] if fix.errors else [],
                )
                continue
            task = fix.value
            ref_errors = check_reference(task, env.sandbox)
            env.tracer.event(
                "reference_retry",
                attempt=fixes,
                outcome="still_failing" if ref_errors else "fixed",
                errors=ref_errors,
                kinds=reference_error_kinds(ref_errors),
            )
        if ref_errors:
            env.tracer.event("task_rejected", stage="reference", errors=ref_errors, retries=fixes)
            return {
                "task": task.model_dump(),
                "task_errors": ref_errors,
                "end_reason": "task_invalid",
                "reference_retries": fixes,
            }
        return {
            "task": task.model_dump(),
            "task_errors": [],
            "tester_lessons": [m.id for m in tester_mem],
            "reference_retries": fixes,
        }

    def after_propose(state: EpisodeState) -> str:
        if not state.get("task_errors"):
            return "retrieve"
        if (
            loop_cfg.reflect_on_rejected
            and env.cfg.uses_memory
            and state.get("end_reason") == "task_invalid"
        ):
            return "reflect_rejected"
        return "end"

    def retrieve_node(state: EpisodeState) -> EpisodeState:
        task = TaskSpec.model_validate(state["task"])
        lessons = _lessons_for(env, f"{task.description} {' '.join(task.target_skills)}")
        env.tracer.event(
            "retrieve", retrieved=[m.id for m in lessons], mode=env.cfg.memory.retrieval.value
        )
        return {"coder_lessons": [m.id for m in lessons]}

    def lessons_text(ids: list[str]) -> str:
        by_id = {m.id: m for m in env.memory}
        if env.cfg.memory.retrieval.value == "decoy":
            # decoys are not in the store; re-sample deterministically per call
            return render_lessons(_lessons_for(env, "decoy"))
        return render_lessons([by_id[i] for i in ids if i in by_id])

    def code(state: EpisodeState) -> EpisodeState:
        task = TaskSpec.model_validate(state["task"])
        res = _call(
            env,
            "coder",
            "code",
            prompts.coder_write(task=task, lessons=lessons_text(state.get("coder_lessons", []))),
            CoderSolution,
            validator=lambda s: validate_solution(s, task, coder_known_ids),
        )
        if res.value is None:
            return {
                "code": f"def {task.function_name}(*args):\n    raise NotImplementedError\n",
                "cited": [],
            }
        return {"code": res.value.code, "cited": res.value.cited_lessons}

    def attack(state: EpisodeState) -> EpisodeState:
        task = TaskSpec.model_validate(state["task"])
        own = state["code"] if env.cfg.mode == AgentMode.SOLO else None
        res = _call(
            env,
            "tester",
            "attack",
            prompts.tester_attack(
                task=task,
                lessons=lessons_text(state.get("tester_lessons", [])),
                coder_code=own,
                shape=env.cfg.loop.input_shape_hint,
            ),
            AttackTests,
            validator=lambda a: validate_attack(a, task),
        )
        inputs = res.value.inputs if res.value else [ex.args for ex in task.examples]
        targets = (
            res.value.targets
            if res.value and res.value.targets
            else [task.target_skills[0]] * len(inputs)
        )
        expected = compute_expected(task, inputs, env.sandbox)
        out: EpisodeState = {}
        if expected.usable:
            bad = [i for i, r in enumerate(expected.results) if not r.ok]
            env.tracer.event(
                "expected",
                n_inputs=len(inputs),
                n_invalid=len(bad),
                reasons=reason_counts(expected.results[i].error for i in bad),
                fallback_to_examples=res.value is None,
            )
            # Optional single refill round (loop.refill_invalid_inputs, default off).
            if bad and res.value is not None and env.cfg.loop.refill_invalid_inputs:
                rejected = [f"{inputs[i]!r}: {expected.results[i].error}" for i in bad]
                more = _call(
                    env,
                    "tester",
                    "refill_inputs",
                    prompts.tester_refill(
                        task=task,
                        rejected=rejected,
                        wanted=len(bad),
                        shape=env.cfg.loop.input_shape_hint,
                    ),
                    AttackTests,
                    validator=lambda a: validate_attack(a, task),
                )
                keep = [i for i in range(len(inputs)) if i not in set(bad)]
                new_inputs = more.value.inputs[: len(bad)] if more.value else []
                if more.value and more.value.targets:
                    new_targets = more.value.targets[: len(bad)]
                else:
                    new_targets = [task.target_skills[0]] * len(new_inputs)
                inputs = [inputs[i] for i in keep] + new_inputs
                targets = [targets[i] for i in keep] + new_targets
                expected = compute_expected(task, inputs, env.sandbox)
                added = expected.results[len(keep) :] if expected.usable else []
                refill = {
                    "replaced": len(bad),
                    "proposed": len(new_inputs),
                    "valid": sum(r.ok for r in added),
                    "reasons": reason_counts(r.error for r in added if not r.ok),
                }
                env.tracer.event("refill_inputs", **refill)
                out["refill"] = refill
        else:
            env.tracer.event(
                "expected",
                n_inputs=len(inputs),
                n_invalid=len(inputs),
                reasons={"reference_unusable": len(inputs)},
                fallback_to_examples=res.value is None,
            )
        out.update(
            {
                "inputs": inputs,
                "targets": targets,
                "expected": _exec_to_dict(expected),
                "repairs": 0,
            }
        )
        return out

    def judge_node(state: EpisodeState) -> EpisodeState:
        task = TaskSpec.model_validate(state["task"])
        report = judge(
            task,
            state["code"],
            state["inputs"],
            state["targets"],
            env.sandbox,
            expected=_exec_from_dict(state["expected"]),
        )
        env.tracer.event(
            "judge",
            repair_round=state.get("repairs", 0),
            n_valid=report.n_valid,
            n_invalid=report.n_invalid,
            n_passed=report.n_passed,
        )
        out: EpisodeState = {"report": report.model_dump()}
        if "first_report" not in state:
            out["first_report"] = report.model_dump()
        return out

    def after_judge(state: EpisodeState) -> str:
        report = JudgeReport.model_validate(state["report"])
        if report.n_valid == 0 or report.all_passed:
            return "score"
        if state.get("repairs", 0) >= env.cfg.loop.max_repairs:
            return "score"
        return "repair"

    def repair(state: EpisodeState) -> EpisodeState:
        task = TaskSpec.model_validate(state["task"])
        report = JudgeReport.model_validate(state["report"])
        n = state.get("repairs", 0) + 1
        res = _call(
            env,
            "coder",
            "repair",
            prompts.coder_repair(
                task=task,
                previous_code=state["code"],
                feedback=failure_feedback(report),
                lessons=lessons_text(state.get("coder_lessons", [])),
                round_no=n,
                max_rounds=env.cfg.loop.max_repairs,
            ),
            CoderSolution,
            validator=lambda s: validate_solution(s, task, coder_known_ids),
        )
        new = {"repairs": n}
        if res.value is not None:
            new["code"] = res.value.code
            new["cited"] = sorted(set(state.get("cited", [])) | set(res.value.cited_lessons))
        return new

    def score(state: EpisodeState) -> EpisodeState:
        first = JudgeReport.model_validate(state["first_report"])
        final = JudgeReport.model_validate(state["report"])
        s = score_task(first, final, state.get("repairs", 0))
        reason = (
            "no_valid_tests"
            if final.n_valid == 0
            else "solved"
            if s.solved
            else "repairs_exhausted"
        )
        env.tracer.event("score", **s.__dict__, end_reason=reason)
        return {"score": s.__dict__, "end_reason": reason}

    def _duplicate_of(skill: str, text: str) -> tuple[str, float] | None:
        """Optional (memory.write_dedup): the closest stored lesson at or above the threshold."""
        threshold = env.cfg.memory.write_dedup
        if threshold is None:
            return None
        live = [
            m
            for m in env.store.lessons()
            if m.status in (LessonStatus.PENDING, LessonStatus.APPROVED)
        ]
        if not live:
            return None
        vecs = env.embedder.embed([f"{m.skill} {m.text}" for m in live])
        q = env.embedder.embed([f"{skill} {text}"])[0]
        scores = vecs @ q
        best = max(range(len(live)), key=lambda i: float(scores[i]))
        if float(scores[best]) >= threshold:
            return live[best].id, float(scores[best])
        return None

    def _save_lessons(role: str, user: str, evidence: dict, task_id: str) -> list[str]:
        res = _call(env, role, f"reflect_{role}", user, ReflectionOutput)
        if res.value is None:
            return []
        author = role if env.cfg.mode == AgentMode.PAIR else "solo"
        ids = []
        for lp in res.value.lessons[:1]:
            dup = _duplicate_of(lp.skill, lp.text)
            if dup is not None:
                env.tracer.event(
                    "lesson_duplicate", role=role, of=dup[0], similarity=round(dup[1], 3)
                )
                continue
            lesson = env.store.add_lesson(
                author=author,
                generation=env.generation,
                text=lp.text,
                skill=lp.skill,
                source_task=task_id,
                evidence=json.dumps(evidence),
            )
            ids.append(lesson.id)
        return ids

    def reflect(state: EpisodeState) -> EpisodeState:
        task = TaskSpec.model_validate(state["task"])
        first = JudgeReport.model_validate(state["first_report"])
        sc = state["score"]
        proposed: list[str] = []
        sources: dict[str, str] = {}
        failed = failure_feedback(first, limit=6)
        kills = [f"{o.args!r} (target {o.target})" for o in first.valid_outcomes if not o.passed][
            :6
        ]
        invalid = [f"{o.args!r}: {o.error}" for o in first.outcomes if not o.valid][:6]
        base = {
            "task": state["task_id"],
            "first_pass_rate": sc["coder_first_pass_rate"],
            "kills": len(kills),
            "invalid": len(invalid),
        }

        def evidence(outcome: str) -> dict:
            # Without the optional sources, evidence stays exactly as before this option.
            if not label_sources:
                return base
            return {**base, "outcome": outcome, "valid_tests": first.n_valid}

        jobs = []
        if not env.cfg.uses_memory:
            # condition B: lessons would never be read, so do not pay for reflection
            env.tracer.event("reflect", proposed=[], skipped="no_memory")
            return {"proposed_lessons": []}
        if first.n_valid and not first.all_passed:
            jobs.append(
                (
                    "coder",
                    prompts.coder_reflect(
                        task=task,
                        first_feedback=failed,
                        solved=sc["solved"],
                        repairs=sc["repairs_used"],
                    ),
                    "coder_failed",
                )
            )
        if kills or invalid:
            jobs.append(
                (
                    "tester",
                    prompts.tester_reflect(task=task, kills=kills, invalid=invalid),
                    "tester_kill" if kills else "tester_invalid",
                )
            )
        trusted_success = (
            loop_cfg.reflect_on_success
            and first.all_passed
            and first.n_valid >= loop_cfg.success_min_tests
        )
        if trusted_success:
            jobs.append(
                (
                    "coder",
                    prompts.coder_reflect_success(
                        task=task, code=state.get("code", ""), n_tests=first.n_valid
                    ),
                    "solved",
                )
            )
            if not invalid:  # with invalid inputs the Tester already reflects above
                inputs = [repr(o.args) for o in first.valid_outcomes][:8]
                jobs.append(
                    (
                        "tester",
                        prompts.tester_reflect_no_kill(
                            task=task, inputs=inputs, n_tests=first.n_valid
                        ),
                        "solved",
                    )
                )
        for role, user, outcome in jobs:
            for lid in _save_lessons(role, user, evidence(outcome), state["task_id"]):
                proposed.append(lid)
                sources[lid] = outcome
        if label_sources:
            env.tracer.event("reflect", proposed=proposed, sources=sources)
        else:
            env.tracer.event("reflect", proposed=proposed)
        return {"proposed_lessons": proposed}

    def reflect_rejected(state: EpisodeState) -> EpisodeState:
        """Optional (loop.reflect_on_rejected): one Tester lesson from a dropped task."""
        task = TaskSpec.model_validate(state["task"])
        errors = state.get("task_errors", [])
        ev = {
            "task": state["task_id"],
            "outcome": "rejected",
            "reference_errors": len(errors),
            "reference_retries": state.get("reference_retries", 0),
        }
        ids = _save_lessons(
            "tester",
            prompts.tester_reflect_rejected(
                task=task, errors=errors, retries=state.get("reference_retries", 0)
            ),
            ev,
            state["task_id"],
        )
        env.tracer.event("reflect", proposed=ids, sources={i: "rejected" for i in ids})
        return {"proposed_lessons": ids}

    g = StateGraph(EpisodeState)
    g.add_node("propose", propose)
    g.add_node("retrieve", retrieve_node)
    g.add_node("code", code)
    g.add_node("attack", attack)
    g.add_node("judge", judge_node)
    g.add_node("repair", repair)
    g.add_node("score", score)
    g.add_node("reflect", reflect)
    g.set_entry_point("propose")
    g.add_node("reflect_rejected", reflect_rejected)
    g.add_conditional_edges(
        "propose",
        after_propose,
        {"end": END, "retrieve": "retrieve", "reflect_rejected": "reflect_rejected"},
    )
    g.add_edge("reflect_rejected", END)
    g.add_edge("retrieve", "code")
    g.add_edge("code", "attack")
    g.add_edge("attack", "judge")
    g.add_conditional_edges("judge", after_judge, {"repair": "repair", "score": "score"})
    g.add_edge("repair", "judge")
    g.add_edge("score", "reflect")
    g.add_edge("reflect", END)
    return g.compile()


def run_episode(env: EpisodeEnv) -> EpisodeState:
    task_id = f"g{env.generation:02d}-{uuid.uuid4().hex[:6]}"
    env.tracer.bind(generation=env.generation, task_id=task_id)
    graph = build_episode_graph(env)
    # recursion_limit bounds the graph even if a bug made the repair loop spin
    limit = 10 + 2 * (env.cfg.loop.max_repairs + 1)
    state: EpisodeState = graph.invoke({"task_id": task_id}, config={"recursion_limit": limit})
    state["task_id"] = task_id
    _persist(env, state)
    return state


def _persist(env: EpisodeEnv, state: EpisodeState) -> None:
    task = state.get("task")
    valid = bool(task) and not state.get("task_errors")
    sc = state.get("score") or invalid_task_score().__dict__
    env.store.record_task(
        {
            "id": state["task_id"],
            "generation": env.generation,
            "spec": task,
            "valid": int(valid),
            "difficulty": task["difficulty"] if task else None,
            "skills": task["target_skills"] if task else [],
            "tester_score": sc["tester"],
            "kills": sc["kills"],
            "invalid_tests": sc["invalid_tests"],
            "first_pass_rate": sc["coder_first_pass_rate"] if valid else None,
            "final_pass_rate": sc["coder_final_pass_rate"] if valid else None,
            "repairs": sc["repairs_used"],
            "solved": int(sc["solved"]),
            "cited_lessons": state.get("cited", []),
            "retrieved_lessons": state.get("coder_lessons", []),
            "end_reason": state.get("end_reason", "unknown"),
        }
    )
    if valid and state.get("first_report"):
        first = JudgeReport.model_validate(state["first_report"])
        per_skill: dict[str, list[int]] = {}
        for o in first.valid_outcomes:
            skill = (
                (o.target or (task["target_skills"][0] if task else "general"))
                .strip()
                .lower()
                .replace(" ", "_")
            )
            agg = per_skill.setdefault(skill, [0, 0])
            agg[0] += 1
            agg[1] += int(o.passed)
        for skill, (n_valid, n_passed) in per_skill.items():
            env.store.record_skill(env.generation, state["task_id"], skill, n_valid, n_passed)
