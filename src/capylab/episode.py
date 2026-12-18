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
from dataclasses import dataclass, field
from typing import Any, TypedDict

# langgraph/langchain-core print a pending-deprecation warning on import and install their
# own warning filter while doing so; silence just that import.
with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
    warnings.simplefilter("ignore")
    from langgraph.graph import END, StateGraph

from capylab.agents import prompts
from capylab.config import AgentMode, ExperimentConfig
from capylab.judge import check_reference, compute_expected, failure_feedback, judge
from capylab.llm.base import LLMClient, Message
from capylab.llm.structured import structured_call
from capylab.memory.categories import classify_coder, classify_tester
from capylab.memory.retrieval import Embedder, render_lessons, retrieve, visible_to
from capylab.memory.store import RunStore
from capylab.sandbox.base import ExecResult, Sandbox, encode_expected, values_equal
from capylab.schemas import (
    AttackTests,
    CoderSolution,
    JudgeReport,
    Lesson,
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
    # per lesson id: repeats / helpful / harmful counts as of the end of the previous generation
    memory_stats: dict[str, dict[str, int]] = field(default_factory=dict)


class EpisodeState(TypedDict, total=False):
    task_id: str
    task: dict[str, Any] | None
    task_errors: list[str]
    tester_lessons: list[str]
    coder_lessons: list[str]
    code: str
    cited: list[str]
    first_code: str
    first_cited: list[str]
    inputs: list[list[Any]]
    targets: list[str]
    expected: dict[str, Any]
    first_report: dict[str, Any]
    report: dict[str, Any]
    repairs: int
    end_reason: str
    score: dict[str, Any]
    proposed_lessons: list[str]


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


def _pool(env: EpisodeEnv, role: str) -> list[Lesson]:
    return visible_to(env.memory, role, env.cfg.memory.scope)


def _lessons_for(env: EpisodeEnv, query: str, role: str) -> list[Lesson]:
    return retrieve(
        query,
        _pool(env, role),
        k=env.cfg.memory.k,
        mode=env.cfg.memory.retrieval,
        embedder=env.embedder,
        rng=env.rng,
        per_category=env.cfg.memory.per_category,
        repeats={i: st["repeats"] for i, st in env.memory_stats.items()},
    )


def misread_example(task: TaskSpec, code: str, sandbox: Sandbox) -> bool:
    """True when ``code`` runs but returns a wrong value on one of the task's public examples."""
    res = sandbox.run(code, task.function_name, [ex.args for ex in task.examples])
    if not res.usable:
        return False
    return any(
        r.ok and not values_equal(r.value, encode_expected(ex.expected))
        for ex, r in zip(task.examples, res.results, strict=True)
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
    # decoy texts carry ids D0..D9; citing them is allowed (they are what the Coder was shown)
    decoys = {f"D{i}" for i in range(10)}
    coder_known_ids = {m.id for m in _pool(env, "coder")} | decoys
    tester_reads = env.cfg.memory.tester_reads
    tester_known_ids = ({m.id for m in _pool(env, "tester")} | decoys) if tester_reads else set()

    def propose(state: EpisodeState) -> EpisodeState:
        query = "task design attack"
        if env.cfg.feedback.weakness_map:
            # only steer retrieval by the weakness map when the Tester is allowed to see it
            query += " " + " ".join(env.weakness_map.splitlines()[1:4])
        tester_mem = _lessons_for(env, query, "tester") if tester_reads else []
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
            ),
            TaskSpec,
            validator=lambda t: validate_task(
                t,
                difficulty_range=env.difficulty_range,
                known_lesson_ids=tester_known_ids,
                past_descriptions=env.store.past_descriptions(),
                forced_skill=env.cfg.loop.forced_skill,
            ),
        )
        if res.value is None:
            return {
                "task": None,
                "task_errors": res.errors[-1] if res.errors else ["no task"],
                "end_reason": "task_schema_failed",
            }
        task = res.value
        ref_errors = check_reference(task, env.sandbox)
        env.tracer.event("check_reference", errors=ref_errors)
        if ref_errors:
            return {
                "task": task.model_dump(),
                "task_errors": ref_errors,
                "end_reason": "task_invalid",
            }
        return {
            "task": task.model_dump(),
            "task_errors": [],
            "tester_lessons": [m.id for m in tester_mem],
        }

    def after_propose(state: EpisodeState) -> str:
        return "end" if state.get("task_errors") else "retrieve"

    def retrieve_node(state: EpisodeState) -> EpisodeState:
        task = TaskSpec.model_validate(state["task"])
        lessons = _lessons_for(env, f"{task.description} {' '.join(task.target_skills)}", "coder")
        env.tracer.event(
            "retrieve", retrieved=[m.id for m in lessons], mode=env.cfg.memory.retrieval.value
        )
        return {"coder_lessons": [m.id for m in lessons]}

    def lessons_text(ids: list[str]) -> str:
        by_id = {m.id: m for m in env.memory}
        if env.cfg.memory.retrieval.value == "decoy":
            # decoys are not in the store; re-sample deterministically per call
            return render_lessons(_lessons_for(env, "decoy", "coder"))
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
            stub = f"def {task.function_name}(*args):\n    raise NotImplementedError\n"
            return {"code": stub, "cited": [], "first_code": stub, "first_cited": []}
        return {
            "code": res.value.code,
            "cited": res.value.cited_lessons,
            "first_code": res.value.code,
            "first_cited": res.value.cited_lessons,
        }

    def attack(state: EpisodeState) -> EpisodeState:
        task = TaskSpec.model_validate(state["task"])
        own = state["code"] if env.cfg.mode == AgentMode.SOLO else None
        res = _call(
            env,
            "tester",
            "attack",
            prompts.tester_attack(
                task=task, lessons=lessons_text(state.get("tester_lessons", [])), coder_code=own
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
        return {
            "inputs": inputs,
            "targets": targets,
            "expected": _exec_to_dict(expected),
            "repairs": 0,
        }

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

    def reflect(state: EpisodeState) -> EpisodeState:
        task = TaskSpec.model_validate(state["task"])
        first = JudgeReport.model_validate(state["first_report"])
        sc = state["score"]
        proposed: list[str] = []
        failed = failure_feedback(first, limit=6)
        kills = [f"{o.args!r} (target {o.target})" for o in first.valid_outcomes if not o.passed][
            :6
        ]
        invalid = [f"{o.args!r}: {o.error}" for o in first.outcomes if not o.valid][:6]
        evidence = json.dumps(
            {
                "task": state["task_id"],
                "first_pass_rate": sc["coder_first_pass_rate"],
                "kills": len(kills),
                "invalid": len(invalid),
            }
        )
        jobs = []
        if not env.cfg.uses_memory:
            # condition B: lessons would never be read, so do not pay for reflection
            env.tracer.event("reflect", proposed=[], skipped="no_memory")
            return {"proposed_lessons": []}
        if first.n_valid and not first.all_passed:
            # the example check costs one sandbox run, so only when no exception decides it
            raised = any(o.error for o in first.valid_outcomes if not o.passed)
            misread = not raised and misread_example(task, state.get("first_code", ""), env.sandbox)
            category = classify_coder(first, misread_example=misread)
            jobs.append(
                (
                    "coder",
                    category,
                    prompts.coder_reflect(
                        task=task,
                        first_feedback=failed,
                        solved=sc["solved"],
                        repairs=sc["repairs_used"],
                    ),
                )
            )
        if kills or invalid:
            n_kills = sum(1 for o in first.valid_outcomes if not o.passed)
            jobs.append(
                (
                    "tester",
                    classify_tester(n_kills, first.n_invalid),
                    prompts.tester_reflect(task=task, kills=kills, invalid=invalid),
                )
            )
        for role, category, user in jobs:
            res = _call(env, role, f"reflect_{role}", user, ReflectionOutput)
            if res.value is None:
                continue
            author = role if env.cfg.mode == AgentMode.PAIR else "solo"
            for lp in res.value.lessons[:1]:
                lesson = env.store.add_lesson(
                    author=author,
                    generation=env.generation,
                    text=lp.text,
                    skill=lp.skill,
                    source_task=state["task_id"],
                    evidence=evidence,
                    category=category,
                )
                proposed.append(lesson.id)
        env.tracer.event("reflect", proposed=proposed, categories=[j[1] for j in jobs])
        return {"proposed_lessons": proposed}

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
    g.add_conditional_edges("propose", after_propose, {"end": END, "retrieve": "retrieve"})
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
        _record_use(env, state, first)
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


def _record_use(env: EpisodeEnv, state: EpisodeState, first: JudgeReport) -> None:
    """Helpful / harmful events for the lessons each role used on this task.

    Coder: the lessons it cited in its FIRST attempt; helpful when that attempt passed every
    valid test. Tester: the lessons it was shown when proposing; helpful when its tests exposed
    a bug, harmful when they exposed none and some were invalid. Anything else is neutral.
    """
    if first.n_valid == 0:
        return
    known = {m.id for m in env.memory}
    task_id = state["task_id"]
    coder_kind = "helpful" if first.all_passed else "harmful"
    for lesson_id in state.get("first_cited", []):
        if lesson_id in known:
            env.store.record_event(
                lesson_id, generation=env.generation, task_id=task_id, kind=coder_kind
            )
    kills = sum(1 for o in first.valid_outcomes if not o.passed)
    tester_kind = "helpful" if kills else "harmful" if first.n_invalid else None
    if tester_kind is None:
        return
    for lesson_id in state.get("tester_lessons", []):
        if lesson_id in known:
            env.store.record_event(
                lesson_id, generation=env.generation, task_id=task_id, kind=tester_kind
            )
