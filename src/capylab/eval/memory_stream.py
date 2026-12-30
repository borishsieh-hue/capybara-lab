"""Build memory by solving benchmark problems in date order (``capylab stream``).

The ReasoningBank-style protocol, with our two roles: for each problem, oldest first,

1. run the paired protocol (Coder, Tester's tests, up to 3 repairs) with the lessons written so
   far (top-k retrieval, as in condition C);
2. decide whether the problem counts as solved, using the Tester's visible tests
   (``judge: tester``, no ground truth) or the hidden tests (``judge: hidden``, upper bound);
3. let both roles reflect on what they could see and write at most one lesson each;
4. approve the lessons at once: problem *i* is generation *i*, so the next problem sees them.

The output directory holds ``run.db`` (usable as ``--memory-run`` with
``--memory-generation <last>`` for condition C on a later window), ``trace.jsonl``,
``stream.json`` (one row per problem) and ``summary.json``.

Run on an earlier window, this builds memory for a later test window ("learn, then test").
Run on the test window itself, the per-problem hidden results are the online ("learn while
testing") result, to compare with a run without memory on the same problems.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from capylab.agents import prompts
from capylab.config import PairedConfig, StreamConfig
from capylab.eval.frozen_memory import FrozenMemory
from capylab.eval.heldout import HeldoutProblem, load_heldout
from capylab.eval.paired import Pair
from capylab.judge import failure_feedback
from capylab.llm.base import LLMClient, LLMError, Message, make_client
from capylab.llm.structured import extract_json
from capylab.memory.retrieval import Embedder, make_embedder
from capylab.memory.store import RunStore
from capylab.sandbox import make_sandbox
from capylab.schemas import LessonStatus, ReflectionOutput
from capylab.tracing import Tracer


def _save(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


class StreamBuilder:
    def __init__(
        self,
        cfg: PairedConfig,
        client: LLMClient,
        sandbox: Any,
        store: RunStore,
        trace: Tracer,
        embedder: Embedder,
    ):
        self.cfg = cfg
        self.stream: StreamConfig = cfg.stream or StreamConfig()
        self.client = client
        self.sandbox = sandbox
        self.store = store
        self.trace = trace
        self.embedder = embedder
        self.usd = 0.0
        self._judge_source: str | None = None

    # ------------------------------------------------------------------ reflection
    def _ask(self, prompt: str, role: str) -> ReflectionOutput | None:
        llm = self.cfg.llm
        messages = [
            Message("system", f"{prompts.UNTRUSTED_RULE} {prompts.JSON_RULE}"),
            Message("user", prompt),
        ]
        options = dict(temperature=llm.temperature, max_tokens=llm.max_tokens, seed=self.cfg.seed)
        self.trace.event("request", role=f"reflect_{role}", messages=[asdict(m) for m in messages])
        try:
            response = self.client.complete(messages, **options)
        except LLMError as exc:
            if exc.category == "model_mismatch":
                raise
            self.trace.event("api_failure", role=f"reflect_{role}", error=type(exc).__name__)
            return None
        if response.usage_known and self.cfg.rates:
            a, b = self.cfg.rates
            self.usd += (response.input_tokens * a + response.output_tokens * b) / 1_000_000
        self.trace.event(
            "response",
            role=f"reflect_{role}",
            body=response.raw or {"content": response.text},
            served_model=getattr(response, "served_model", None),
        )
        try:
            return ReflectionOutput.model_validate(extract_json(response.text))
        except (ValueError, RecursionError):
            self.trace.event("malformed", role=f"reflect_{role}")
            return None

    def _duplicate_of(self, skill: str, text: str) -> tuple[str, float] | None:
        threshold = self.stream.write_dedup
        if threshold is None:
            return None
        live = [
            m
            for m in self.store.lessons()
            if m.status in (LessonStatus.PENDING, LessonStatus.APPROVED)
        ]
        if not live:
            return None
        vecs = self.embedder.embed([f"{m.skill} {m.text}" for m in live])
        q = self.embedder.embed([f"{skill} {text}"])[0]
        scores = vecs @ q
        best = max(range(len(live)), key=lambda i: float(scores[i]))
        return (live[best].id, float(scores[best])) if float(scores[best]) >= threshold else None

    def jobs(self, pair: Pair, row: dict) -> tuple[list[tuple[str, str, dict]], str | None]:
        """Reflection prompts for one problem, and the judged outcome for the Coder."""
        st, p = self.stream, pair.problem
        report = pair.first_report
        n_valid = report.n_valid if report else 0
        common = dict(problem_prompt=p.prompt, limit=st.problem_chars)
        out: list[tuple[str, str, dict]] = []

        # The Coder: solved or failed, by the chosen judge
        examples_failure = ""
        source: str | None = None
        if st.judge == "hidden":
            judged, source = ("solved" if row["A"] else "failed"), "hidden"
        elif report is not None and n_valid:
            judged = (
                "solved"
                if report.all_passed and n_valid >= st.success_min_tests
                else "failed"
                if not report.all_passed
                else None  # passed, but too few tests to trust
            )
            source = "tester" if judged else None
        else:
            judged = None  # no usable visible tests
        if st.judge == "tester" and (
            (judged is None and st.examples_fallback) or (judged == "solved" and st.examples_gate)
        ):
            n_ex, ok, examples_failure = pair.check_examples(row["initial"], "coder_examples")
            if n_ex:
                if judged is None:
                    judged, source = ("solved" if ok else "failed"), "examples"
                    n_valid = n_ex
                elif not ok:
                    judged, source = "failed", "tester+examples"
                else:
                    source = "tester+examples"
        self._judge_source = source
        if judged == "failed":
            feedback = (
                failure_feedback(report)[:3000]
                if report and not report.all_passed
                else examples_failure[:3000]
                or "The solution was wrong (no visible failing test is available)."
            )
            out.append(
                ("coder", "coder_failed", dict(code=row["initial"], feedback=feedback, **common))
            )
        elif judged == "solved" and st.reflect_on_success:
            out.append(("coder", "solved", dict(code=row["initial"], n_tests=n_valid, **common)))

        # The Tester: its own tests decide (it never sees the hidden tests)
        if row.get("reference_rejected"):
            if st.reflect_on_rejected:
                failure = getattr(pair, "_examples_failure", "the examples did not match")
                out.append(
                    (
                        "tester",
                        "rejected",
                        dict(code=pair.reference_code, feedback=failure[:3000], **common),
                    )
                )
        elif report is not None and n_valid:
            if not report.all_passed:
                out.append(
                    (
                        "tester",
                        "tester_kill",
                        dict(feedback=failure_feedback(report)[:3000], **common),
                    )
                )
            elif n_valid >= st.success_min_tests and st.reflect_on_success:
                inputs = [repr(a) for a in pair.visible_inputs][:8]
                out.append(("tester", "solved", dict(inputs=inputs, n_tests=n_valid, **common)))
        return out, judged

    def reflect(self, pair: Pair, row: dict, generation: int) -> tuple[list[dict], str | None]:
        jobs, judged = self.jobs(pair, row)
        written = []
        for role, outcome, kwargs in jobs:
            result = self._ask(prompts.stream_reflect(role=role, outcome=outcome, **kwargs), role)
            if result is None:
                continue
            for lp in result.lessons[:1]:
                if not prompts.stream_lesson_ok(lp.text):
                    self.trace.event(
                        "lesson_rejected", role=role, reason="form", text=lp.text[:300]
                    )
                    written.append(dict(role=role, outcome=outcome, rejected="form"))
                    continue
                dup = self._duplicate_of(lp.skill, lp.text)
                if dup is not None:
                    self.trace.event(
                        "lesson_duplicate", role=role, of=dup[0], similarity=round(dup[1], 3)
                    )
                    written.append(dict(role=role, outcome=outcome, duplicate_of=dup[0]))
                    continue
                lesson = self.store.add_lesson(
                    author=role,
                    generation=generation,
                    text=lp.text,
                    skill=lp.skill,
                    source_task=pair.problem.task_id,
                    evidence=json.dumps(
                        dict(
                            outcome=outcome,
                            judge=self.stream.judge,
                            judged_by=self._judge_source if role == "coder" else "tester",
                            visible_tests=pair.first_report.n_valid if pair.first_report else 0,
                        )
                    ),
                )
                self.store.approve(lesson.id, by="stream", generation=generation)
                written.append(dict(role=role, outcome=outcome, id=lesson.id))
        self.trace.event("reflect", lessons=written, judged=judged)
        return written, judged

    # ------------------------------------------------------------------ one problem
    def step(self, index: int, problem: HeldoutProblem) -> dict:
        st = self.stream
        memory = FrozenMemory(
            lessons=self.store.snapshot(index - 1),
            mode="relevant",
            k=st.k,
            tester_reads=st.tester_reads,
            seed=self.cfg.seed,
            embedder=self.embedder,
            rerank=st.rerank,
            candidates=st.candidates,
            pools=st.pools,
            query=st.query,
        )
        self.trace.bind(task=problem.task_id)
        start = time.monotonic()
        pair = Pair(self.cfg, self.client, self.sandbox, self.trace, problem, memory=memory)
        row = pair.run()
        out = dict(
            index=index,
            task=problem.task_id,
            contest_date=problem.contest_date,
            difficulty=problem.difficulty,
            interface=problem.interface,
            status=row["status"],
            memory_size=len(memory.lessons),
            memory_ids=row.get("memory_ids", []),
        )
        if row["status"] == "complete":
            report = pair.first_report
            written, judged = self.reflect(pair, row, index)
            out.update(
                A=row["A"],  # hidden tests: recorded for analysis, never shown to the agents
                B=row["B"],
                visible_tests=report.n_valid if report else 0,
                visible_first_pass=report.all_passed if report and report.n_valid else None,
                reference_rejected=bool(row.get("reference_rejected")),
                judged=judged,
                judged_by=self._judge_source,
                code=row.get("initial") or "",
                lessons=written,
            )
        else:
            out["error"] = row.get("error")
        self.store.record_generation(
            dict(
                generation=index,
                status="complete",
                valid_tasks=int(row["status"] == "complete"),
                invalid_tasks=int(row["status"] != "complete"),
                end_reason=row["status"],
            )
        )
        out["usd_est"] = sum(c.get("usd_est") or 0 for c in row.get("calls", []))
        out["wall_s"] = time.monotonic() - start
        return out


def summarize_stream(rows: list[dict]) -> dict:
    done = [r for r in rows if r["status"] == "complete"]
    lessons = [w for r in done for w in r.get("lessons", []) if "id" in w]
    judged = [r for r in done if r.get("judged") in ("solved", "failed")]
    said_solved = [r for r in judged if r["judged"] == "solved"]
    said_failed = [r for r in judged if r["judged"] == "failed"]
    return dict(
        problems=len(rows),
        complete=len(done),
        first_attempt_solved=sum(bool(r["A"]) for r in done),
        final_solved=sum(bool(r["B"]) for r in done),
        lessons=len(lessons),
        lessons_by_source=dict(Counter(f"{w['role']}:{w['outcome']}" for w in lessons)),
        duplicates_skipped=sum(
            1 for r in done for w in r.get("lessons", []) if "duplicate_of" in w
        ),
        no_lesson_problems=sum(1 for r in done if not any("id" in w for w in r.get("lessons", []))),
        lessons_rejected_form=sum(
            1 for r in done for w in r.get("lessons", []) if w.get("rejected") == "form"
        ),
        # how often the judge's verdict matched the hidden tests (false successes matter most)
        judged_solved=len(said_solved),
        judged_solved_but_wrong=sum(1 for r in said_solved if not r["A"]),
        judged_failed=len(said_failed),
        judged_failed_but_right=sum(1 for r in said_failed if r["A"]),
        unjudged=len(done) - len(judged),
        # per judge source: problems, and verdicts the hidden tests disagree with
        judged_by={
            src: dict(
                problems=sum(1 for r in judged if r.get("judged_by") == src),
                solved_but_wrong=sum(
                    1 for r in said_solved if r.get("judged_by") == src and not r["A"]
                ),
                failed_but_right=sum(
                    1 for r in said_failed if r.get("judged_by") == src and r["A"]
                ),
            )
            for src in sorted({r.get("judged_by") or "?" for r in judged})
        },
        usd_est=round(sum(r.get("usd_est") or 0 for r in rows), 4),
    )


def run_stream(
    cfg: PairedConfig,
    out: Path,
    *,
    allow_paid: bool = False,
    resume: bool = False,
    client: LLMClient | None = None,  # tests inject a scripted client
) -> dict:
    if cfg.llm.provider != "mock" and not allow_paid:
        raise ValueError("Live inference requires --allow-paid")
    stream = cfg.stream or StreamConfig()
    tasks = load_heldout(cfg.source, limit=cfg.limit, seed=cfg.seed, max_inputs=cfg.max_inputs)
    tasks = sorted(tasks, key=lambda p: (p.contest_date or "", p.task_id))  # oldest first
    if not tasks:
        raise ValueError("no problems in the window")
    client = client or make_client(cfg.llm)
    sandbox = make_sandbox(cfg.sandbox)
    if resume:
        if not (out / "stream.json").is_file():
            raise ValueError(f"nothing to resume in {out}")
    else:
        out.mkdir(parents=True, exist_ok=False, mode=0o700)
    manifest = dict(
        config=cfg.model_dump(mode="json"),
        tasks=[p.task_id for p in tasks],
        stream=stream.model_dump(),
    )
    if resume:
        saved = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        if saved != manifest:
            raise ValueError("configuration or problems changed since the run started")
        rows = json.loads((out / "stream.json").read_text(encoding="utf-8"))
    else:
        _save(out / "manifest.json", manifest)
        rows = []
    store = RunStore(out / "run.db")
    with store.tx() as c:  # drop lessons from a problem that was interrupted mid-way
        c.execute("DELETE FROM lessons WHERE generation > ?", (len(rows),))
        c.execute("DELETE FROM generations WHERE generation > ?", (len(rows),))
    trace = Tracer(out / "trace.jsonl", out.name, key_env=cfg.llm.api_key_env)
    builder = StreamBuilder(cfg, client, sandbox, store, trace, make_embedder(stream.embedder))
    try:
        for index, problem in enumerate(tasks, start=1):
            if index <= len(rows):
                continue
            rows.append(builder.step(index, problem))
            _save(out / "stream.json", rows)
            summary = summarize_stream(rows)
            summary["usd_est"] = round(summary["usd_est"] + builder.usd, 4)
            _save(out / "summary.json", summary)
    finally:
        store.close()
    summary = summarize_stream(rows)
    summary["usd_est"] = round(summary["usd_est"] + builder.usd, 4)
    summary["last_generation"] = len(rows)
    _save(out / "summary.json", summary)
    return summary
