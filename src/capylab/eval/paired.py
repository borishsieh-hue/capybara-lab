"""One independent fixed-task observation. No generation loop or memory store."""

from __future__ import annotations

import ast
import doctest
import json
import textwrap
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field

from capylab.agents import prompts
from capylab.config import PairedConfig
from capylab.diagnostics import reason_counts
from capylab.eval.frozen_memory import FrozenMemory
from capylab.eval.heldout import HeldoutProblem
from capylab.eval.text_output import TEXT_HELPERS, normalize_text
from capylab.eval.unicode_fix import repair_lookalikes
from capylab.judge import compare_results, failure_feedback, values_equal
from capylab.llm.base import LLMClient, LLMError, Message
from capylab.llm.structured import extract_json
from capylab.memory.query import parse_picks, pick_messages, query_messages
from capylab.sandbox.base import CallResult, ExecResult, Sandbox
from capylab.schemas import AttackTests, CoderSolution, JudgeReport
from capylab.tracing import Tracer
from capylab.validation import matches_type

EMPTY_MEMORY = {
    "retrieval": False,
    "writes": False,
    "lessons": [],
    "weakness_map": {},
    "scores": [],
    "titles": [],
    "history": [],
    "curation": [],
}


class SandboxFailure(RuntimeError):
    pass


def _inputs(
    reply: dict,
    problem: HeldoutProblem,
    rejected: list[tuple[object, str]] | None = None,
    *,
    cap: int = 12,
    max_chars: int = 1500,
) -> tuple[int, list[list]]:
    """Keep valid siblings of malformed cases. Check available public type hints.

    When ``rejected`` is given, every dropped item is appended to it with a short reason
    (``malformed``, ``too_large``, ``arg_count``, ``type``, ``duplicate``, ``over_limit``).
    """
    proposed = reply.get("inputs")
    if not isinstance(proposed, list):
        return 0, []
    drop = rejected.append if rejected is not None else (lambda item: None)
    try:
        fn = next(
            n
            for n in ast.parse(problem.prompt).body
            if isinstance(n, ast.FunctionDef) and n.name == problem.entry_point
        )
    except (StopIteration, SyntaxError):
        fn = None
    inputs = []
    for item in proposed[cap:]:
        drop((item, "over_limit"))
    for item in proposed[:cap]:
        try:
            args = AttackTests(inputs=[item]).inputs[0]
            if len(json.dumps(args, allow_nan=False)) > max_chars:
                drop((item, "too_large"))
                continue
        except ValueError:
            drop((item, "malformed"))
            continue
        if fn:
            params = fn.args.posonlyargs + fn.args.args
            if len(args) < len(params) - len(fn.args.defaults) or (
                not fn.args.vararg and len(args) > len(params)
            ):
                drop((item, "arg_count"))
                continue
            if any(
                p.annotation and not matches_type(v, ast.unparse(p.annotation))
                for p, v in zip(params, args, strict=False)
            ):
                drop((item, "type"))
                continue
        if args not in inputs:
            inputs.append(args)
        else:
            drop((item, "duplicate"))
    return len(proposed), inputs


_REASON_TEXT = {
    "malformed": "not a list of positional arguments",
    "too_large": "too large",
    "arg_count": "wrong number of arguments for the signature",
    "type": "an argument has the wrong type for the signature",
    "duplicate": "duplicate of another input",
    "over_limit": "beyond the first 12 inputs",
}


def _solution(reply: dict) -> str:
    try:
        return CoderSolution.model_validate(reply).code
    except ValueError:
        return ""


def _reference(reply: dict) -> str:
    code = reply.get("reference")
    return code if isinstance(code, str) and 10 <= len(code) <= 6000 else ""


EXAMPLES_ENTRY = "_capylab_public_examples"
_SAME = """
def _capylab_same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(a - b) <= 1e-6 * max(1.0, abs(b))
        except TypeError:
            return False
    return a == b
"""


def public_examples(prompt: str, entry: str) -> list[str]:
    """Assertions for the worked examples in the public prompt (doctest or ``assert`` lines).

    Only public text is used. Examples that do not call ``entry`` or do not parse are skipped.
    """
    checks: list[str] = []
    try:
        examples = doctest.DocTestParser().get_examples(prompt)
    except ValueError:
        examples = []
    for ex in examples:
        # A docstring often closes right after the last expected output: drop the quotes.
        lines = []
        for line in ex.want.splitlines():
            if line.strip().startswith(('"""', "'''")):
                break
            lines.append(line)
        source, want = ex.source.strip(), "\n".join(lines).strip()
        if entry in source and want:
            checks.append(f"assert _capylab_same(({source}), ({want}))")
    for line in prompt.splitlines():
        line = line.strip()
        if line.startswith("assert ") and entry in line:
            checks.append(line)
    valid = []
    for check in checks:
        try:
            ast.parse(check)
        except SyntaxError:
            continue
        if check not in valid:
            valid.append(check)
    return valid


def examples_program(reference: str, checks: list[str]) -> str:
    body = "\n".join(textwrap.indent(c, "    ") for c in checks)
    helpers = _SAME + (TEXT_HELPERS if any("_capylab_text_eq" in c for c in checks) else "")
    return f"{reference}\n{helpers}\n\ndef {EXAMPLES_ENTRY}():\n{body}\n    return True\n"


TRACE_VALUE_CHARS = 2000


def _compact(result: dict) -> dict:
    """Large printed outputs (LiveCodeBench) would bloat the trace: keep a prefix of each."""
    for r in result.get("results", []):
        text = json.dumps(r.get("value"), default=str)
        if len(text) > TRACE_VALUE_CHARS:
            r["value"] = {"__truncated__": text[:TRACE_VALUE_CHARS], "chars": len(text)}
    return result


def given_expected(problem: HeldoutProblem) -> ExecResult:
    """Hidden expected outputs supplied by the benchmark (no canonical solution to run)."""
    return ExecResult(results=[CallResult(ok=True, value=v) for v in problem.expected or []])


@dataclass
class Pair:
    cfg: PairedConfig
    client: LLMClient
    sandbox: Sandbox
    trace: Tracer
    problem: HeldoutProblem
    calls: list[dict] = field(default_factory=list)
    sandbox_s: dict[str, float] = field(default_factory=dict)
    role_wall_s: dict[str, float] = field(default_factory=dict)
    memory: FrozenMemory | None = None  # condition C; None is condition B
    _lessons: dict[str, str] | None = None  # rendered lessons per role
    unicode_repairs: int = 0  # executions whose look-alike punctuation was repaired
    probe_args: list | None = None  # perf_probe: the maximum-size input, if the Tester gave one
    seed_offset: int = 0  # strategy: resample — each fresh solution gets its own sampling seed
    # What the agents could see, kept for memory building (capylab.eval.memory_stream)
    first_report: JudgeReport | None = None
    visible_inputs: list[list] = field(default_factory=list)
    reference_code: str = ""

    @contextmanager
    def timed(self, role: str):
        start = time.monotonic()
        try:
            yield
        finally:
            self.role_wall_s[role] = self.role_wall_s.get(role, 0.0) + time.monotonic() - start

    @property
    def tester_reference(self) -> bool:
        return self.cfg.expected_from == "tester"

    def ask(self, role: str, **context: str) -> dict:
        """One generation per request, including malformed or truncated replies."""
        p = self.problem
        sees_memory = self.memory is not None and (role != "tester" or self.memory.tester_reads)
        role_key = "tester" if role.startswith("tester") else "coder"
        prompt = prompts.paired_prompt(
            p.prompt,
            p.entry_point,
            role,
            with_reference=self.tester_reference,
            shape=self.cfg.input_shape_hint,
            lessons=(self._lessons or {}).get(role_key) if sees_memory else None,
            lessons_header=getattr(self.memory, "header", None),
            **context,
        )
        messages = [
            Message("system", f"{prompts.UNTRUSTED_RULE} {prompts.JSON_RULE}"),
            Message("user", prompt),
        ]
        return self.call(role, messages)

    def pick_lessons(self, candidates: dict[str, list], statement: str | None = None) -> dict:
        """rerank: llm. The model picks k lessons from each pool's candidates (one call each)."""
        statement = statement or self.problem.prompt
        k, picked, done = self.memory.k, {}, {}
        for role, cands in candidates.items():
            key = tuple(x.id for x in cands)
            if not cands:
                picked[role] = []
            elif key in done:  # shared pool: both roles read the same pick
                picked[role] = done[key]
            else:
                try:
                    obj = self.call("pick", pick_messages(statement, cands, k))
                except LLMError as exc:
                    if exc.category == "model_mismatch":
                        raise
                    obj = {}
                picked[role] = done[key] = parse_picks(obj, cands, k)
        return picked

    def call(self, role: str, messages: list[Message]) -> dict:
        """Send one request, trace and meter it; the parsed JSON object, or {}."""
        llm = self.cfg.llm
        seed = self.cfg.seed
        if seed is not None and self.seed_offset:
            seed += self.seed_offset
        options = dict(temperature=llm.temperature, max_tokens=llm.max_tokens, seed=seed)
        call = dict(
            role=role,
            call_id=len(self.calls),
            input_tokens=None,
            output_tokens=None,
            api_s=None,
            usd_est=None,
        )
        self.calls.append(call)
        self.trace.event(
            "request",
            call=call,
            model=self.client.model,
            messages=[asdict(m) for m in messages],
            **options,
            **llm.parameters,
        )
        started = time.monotonic()
        try:
            response = self.client.complete(messages, **options)
        except LLMError as exc:
            call["api_s"] = time.monotonic() - started
            self.trace.event(
                "api_failure", call=call, error=type(exc).__name__, category=exc.category
            )
            raise
        call["api_s"] = response.latency_s
        call["served_model"] = getattr(response, "served_model", None)
        if response.usage_known:
            i, o = response.input_tokens, response.output_tokens
            self.trace.meter.add(i, o, response.latency_s)
            call.update(input_tokens=i, output_tokens=o)
            if self.cfg.rates:
                a, b = self.cfg.rates
                call["usd_est"] = (i * a + o * b) / 1_000_000
        self.trace.event(
            "response",
            call=call,
            body=response.raw or {"content": response.text},
            finish_reason=response.finish_reason,
        )
        if response.finish_reason not in ("length", "max_tokens"):
            try:
                obj = extract_json(response.text)
                if isinstance(obj, dict):
                    return obj
            except (ValueError, RecursionError):
                pass
        self.trace.event("malformed", role=role)
        return {}

    def execute(
        self, stage: str, code: str, inputs: list[list], entry: str | None = None
    ) -> ExecResult:
        if not code:
            return ExecResult(load_error="malformed solution")
        code, repaired = repair_lookalikes(code)
        if repaired:
            self.unicode_repairs += 1
            self.trace.event("unicode_repaired", stage=stage)
        result = self.sandbox.run(code, entry or self.problem.entry_point, inputs)
        if self.problem.output_kind == "text" and entry is None and result.usable:
            # standard-input tasks: compare what would be printed, not the raw string
            result.results = [
                CallResult(ok=True, value=normalize_text(r.value)) if r.ok else r
                for r in result.results
            ]
        self.sandbox_s[stage] = self.sandbox_s.get(stage, 0.0) + result.wall_s
        self.trace.event("execution", stage=stage, result=_compact(asdict(result)))
        if (result.fatal_error or "").startswith("docker failed") or (
            result.usable and len(result.results) != len(inputs)
        ):
            raise SandboxFailure
        return result

    def judge(
        self, stage: str, code: str, inputs: list[list], reference: ExecResult
    ) -> JudgeReport:
        valid = [args for args, r in zip(inputs, reference.results, strict=True) if r.ok]
        result = self.execute(stage, code, valid) if valid else None
        return compare_results(inputs, [], reference, result)

    def check_examples(self, code: str, stage: str) -> tuple[int, bool, str]:
        """Run ``code`` on the statement's public worked examples: (count, all pass, failure).

        These examples are part of the problem statement, visible to any contestant; the
        benchmark's hidden tests are never used here.
        """
        p = self.problem
        checks = p.examples if p.examples is not None else public_examples(p.prompt, p.entry_point)
        if not checks:
            return 0, True, ""
        if not code:
            return len(checks), False, "No solution was produced."
        result = self.execute(stage, examples_program(code, checks), [[]], EXAMPLES_ENTRY)
        ok = result.usable and result.results[0].ok and result.results[0].value is True
        failure = ""
        if not ok:
            error = result.load_error or result.fatal_error
            if not error and result.results:
                error = result.results[0].error or f"returned {result.results[0].value!r}"
            failure = "\n".join(
                ["Worked examples checked:", *checks, f"Result: {error or 'failed'}"]
            )
        return len(checks), ok, failure

    def examples_pass(self, reference: str) -> tuple[int, bool]:
        """Run the Tester's reference on the public worked examples, if the prompt has any."""
        n, ok, failure = self.check_examples(reference, "reference_examples")
        if not ok:
            self._examples_failure = failure
        return n, ok

    def score_expected(self, row: dict, inputs: list[list], ref: ExecResult) -> None:
        """Compare the Tester's expected outputs with the canonical ones. Metrics only:
        nothing computed here reaches a prompt."""
        if not ref.usable or not any(r.ok for r in ref.results):
            return
        if not self.problem.canonical_solution:
            return  # no canonical solution (LiveCodeBench): nothing to check against
        oracle = self.execute("oracle_check", self.problem.canonical_solution, inputs)
        if not oracle.usable:
            return
        for mine, true in zip(ref.results, oracle.results, strict=True):
            if mine.ok and true.ok:
                row["expected_checked"] += 1
                row["expected_correct"] += values_equal(mine.value, true.value)
            elif mine.ok:
                row["expected_on_invalid"] += 1

    def suite(self, row: dict) -> tuple[list[list], ExecResult]:
        """The Tester's visible suite and the expected outputs B is shown."""
        p = self.problem
        stress = self.cfg.stress and self.tester_reference
        if stress:
            reply = self.ask("tester", kind="stress_probe" if self.cfg.perf_probe else "stress")
        else:
            reply = self.ask("tester")
        rejected: list[tuple[object, str]] = []
        generated, inputs = _inputs(reply, p, rejected)
        if stress:
            inputs = self.stress_inputs(reply, inputs, row)
            if self.cfg.perf_probe:
                self.probe_args = self.probe_input(reply, row)
        row.update(generated=generated + row.get("stress_generated", 0))
        for reason, n in Counter(r for _, r in rejected).items():
            row[f"rejected_{reason}"] = n
        if not self.tester_reference:
            ref = (
                self.execute("tester_reference", p.canonical_solution, inputs)
                if inputs
                else ExecResult()
            )
            return inputs, ref
        reference = _reference(reply)
        row.update(
            expected_checked=0,
            expected_correct=0,
            expected_on_invalid=0,
            examples_checked=0,
            reference_rejected=False,
        )
        self.trace.event("reference", code=reference)
        self.reference_code = reference
        refill = self.cfg.refill_invalid_inputs and bool(rejected)
        if not reference or not (inputs or refill):
            return inputs, ExecResult()
        checked, ok = self.examples_pass(reference)
        row["examples_checked"] = checked
        # Optional bounded correction (reference_retries, default 0 = reject).
        if self.cfg.reference_retries:
            row["reference_retries"] = 0
        while not ok and row.get("reference_retries", 0) < self.cfg.reference_retries:
            row["reference_retries"] += 1
            fixed = _reference(
                self.ask(
                    "tester",
                    kind="fix",
                    previous=reference,
                    feedback=getattr(self, "_examples_failure", "failed")[:3000],
                )
            )
            self.trace.event("reference_retry", attempt=row["reference_retries"], code=fixed)
            if not fixed:
                continue
            reference = fixed
            checked, ok = self.examples_pass(reference)
            self.trace.event("reference_retry_result", attempt=row["reference_retries"], ok=ok)
        if not ok:
            row["reference_rejected"] = True
            return inputs, ExecResult()
        ref = self.execute("tester_reference", reference, inputs) if inputs else ExecResult()
        bad = (
            [(a, r.error) for a, r in zip(inputs, ref.results, strict=True) if not r.ok]
            if ref.usable and ref.results
            else []
        )
        for reason, n in reason_counts(e for _, e in bad).items():
            row[f"rejected_reference_{reason}"] = n
        # Optional single refill round (refill_invalid_inputs, default off).
        if self.cfg.refill_invalid_inputs and (rejected or bad):
            lines = [f"- {item!r}: {_REASON_TEXT[why]}" for item, why in rejected]
            lines += [f"- {args!r}: a correct implementation raised {err}" for args, err in bad]
            more_rejected: list[tuple[object, str]] = []
            n_more, more = _inputs(
                self.ask("tester", kind="refill", feedback="\n".join(lines[:12])),
                p,
                more_rejected,
            )
            more = [m for m in more if m not in inputs][:8]
            row.update(refill_generated=n_more, refill_kept=len(more))
            row["generated"] += n_more
            if more:
                inputs = inputs + more
                ref = self.execute("tester_reference_refill", reference, inputs)
            row["refill_valid"] = (
                sum(r.ok for r in ref.results[len(inputs) - len(more) :]) if more else 0
            )
            self.trace.event(
                "refill",
                proposed=n_more,
                kept=len(more),
                valid=row["refill_valid"],
                rejected=dict(Counter(r for _, r in more_rejected)),
            )
        if inputs and ref.usable:
            self.score_expected(row, inputs, ref)
        return inputs, ref

    def stress_inputs(self, reply: dict, inputs: list[list], row: dict) -> list[list]:
        """Add the inputs the Tester's random generator produces (differential testing)."""
        code = reply.get("generator")
        if not isinstance(code, str) or "def gen" not in code:
            row["stress_generator"] = "missing"
            return inputs
        n = self.cfg.stress_inputs
        result = self.execute("stress_generator", code, [[seed] for seed in range(n)], "gen")
        if not result.usable:
            row["stress_generator"] = "failed"
            return inputs
        made = [r.value for r in result.results if r.ok]
        rejected: list[tuple[object, str]] = []
        _, valid = _inputs({"inputs": made}, self.problem, rejected, cap=n, max_chars=3000)
        fresh = [a for a in valid if a not in inputs]
        row.update(stress_generator="ok", stress_generated=len(made), stress_kept=len(fresh))
        self.trace.event("stress_inputs", generated=len(made), kept=len(fresh))
        return inputs + fresh

    def probe_input(self, reply: dict, row: dict) -> list | None:
        """One maximum-size input from the Tester's big(), for the speed check."""
        code = reply.get("big")
        if not isinstance(code, str) or "def big" not in code:
            row["probe"] = "missing"
            return None
        result = self.execute("probe_generator", code, [[]], "big")
        if not result.usable or not result.results or not result.results[0].ok:
            row["probe"] = "failed"
            return None
        args = result.results[0].value
        if not isinstance(args, list):
            row["probe"] = "malformed"
            return None
        row["probe"] = "ok"
        row["probe_chars"] = len(json.dumps(args, default=str))
        return args

    def probe_failure(self, code: str, row: dict) -> str | None:
        """None if the solution finishes on the maximum-size input, else feedback text."""
        if self.probe_args is None:
            return None
        result = self.execute("probe", code, [self.probe_args])
        row["probe_runs"] = row.get("probe_runs", 0) + 1
        if result.usable and result.results and result.results[0].ok:
            return None
        error = result.load_error or result.fatal_error
        if not error and result.results:
            error = result.results[0].error
        row["probe_failures"] = row.get("probe_failures", 0) + 1
        self.trace.event("probe_failed", error=str(error)[:200])
        if error == "timeout" or "timeout" in str(error):
            return (
                "Your code passes the small tests but is TOO SLOW: on an input at the maximum "
                "sizes allowed by the constraints it did not finish within the time limit. Use a "
                "more efficient algorithm (check the constraints and the complexity)."
            )
        return (
            "Your code passes the small tests but fails on an input at the maximum sizes allowed "
            f"by the constraints: {str(error)[:300]}"
        )

    def interact(self, row: dict) -> None:
        """The only stopping signal here is from the fixed, generated suite."""
        with self.timed("initial"):
            initial = _solution(self.ask("initial"))
        row.update(initial=initial, terminal=initial, repairs=0, detected=False)
        self.trace.event("initial", code=initial)
        with self.timed("tester"):
            inputs, ref = self.suite(row)
            valid = sum(r.ok for r in ref.results) if ref.usable else 0
        row.update(valid=valid)
        self.visible_inputs = inputs
        self.trace.event("suite", generated=row["generated"], inputs=inputs, valid=valid)
        if not valid:
            row["stop"] = (
                "reference_failed_examples" if row.get("reference_rejected") else "no_usable_tests"
            )
            return
        if self.cfg.strategy == "resample":
            self.resample(row, inputs, ref)
            return
        while True:
            stage = "repair" if row["repairs"] else "initial"
            with self.timed(stage):
                report = self.judge(stage, row["terminal"], inputs, ref)
            if self.first_report is None:
                self.first_report = report
            self.trace.event(
                "visible",
                round=row["repairs"],
                code=row["terminal"],
                outcomes=report.model_dump()["outcomes"],
            )
            feedback = None
            if report.all_passed:
                feedback = self.probe_failure(row["terminal"], row) if self.cfg.perf_probe else None
                if feedback is None:
                    row["stop"] = "visible_success"
                    return
            row["detected"] = True
            if row["repairs"] >= self.cfg.max_repairs:
                row["stop"] = "repair_limit"
                return
            with self.timed("repair"):
                text = (feedback or failure_feedback(report))[:3000]
                if self.memory is not None and getattr(self.memory, "when", "start") == "repair":
                    self.repair_lessons(text, row)
                reply = self.ask("repair", previous=row["terminal"], feedback=text)
                row.update(terminal=_solution(reply), repairs=row["repairs"] + 1)

    def repair_lessons(self, feedback: str, row: dict) -> None:
        """memory.when: repair. Lessons for this problem and its failing tests (Coder only)."""
        query = f"{self.problem.prompt}\n\nThe current solution fails these tests:\n{feedback}"
        lessons = self.memory.for_problem(self.problem.task_id, query, "coder")
        if self.memory.rerank == "llm" and self.memory.mode == "relevant":
            lessons = self.pick_lessons({"coder": lessons}, statement=query)["coder"]
        self._lessons = {"coder": self.memory.render(lessons)}
        ids = [x.id for x in lessons]
        row.setdefault("repair_memory_ids", []).append(ids)
        self.trace.event("repair_memory", lessons=ids)

    def resample(self, row: dict, inputs: list[list], ref) -> None:
        """strategy: resample. Fresh solutions instead of repairs; keep the first that passes."""
        best, best_passed = row["initial"], -1
        tried = 0
        while True:
            code = row["initial"] if tried == 0 else None
            if code is None:
                self.seed_offset = 1000 * tried
                with self.timed("repair"):
                    code = _solution(self.ask("initial"))
                self.seed_offset = 0
            stage = "repair" if tried else "initial"
            with self.timed(stage):
                report = self.judge(stage, code, inputs, ref)
            if self.first_report is None:
                self.first_report = report
            self.trace.event(
                "visible", round=tried, code=code, outcomes=report.model_dump()["outcomes"]
            )
            passed = sum(o.passed for o in report.valid_outcomes)
            ok = report.all_passed and (
                not self.cfg.perf_probe or self.probe_failure(code, row) is None
            )
            if ok:
                row.update(terminal=code, repairs=tried, resample_pick=tried)
                row["stop"] = "visible_success"
                return
            row["detected"] = True
            if passed > best_passed:
                best, best_passed, row["resample_pick"] = code, passed, tried
            if tried >= self.cfg.max_repairs:
                row.update(terminal=best, repairs=tried)
                row["stop"] = "repair_limit"
                return
            tried += 1

    def run(self) -> dict:
        p = self.problem
        start = time.monotonic()
        row = dict(
            task=p.task_id, calls=self.calls, sandbox_s=self.sandbox_s, role_wall_s=self.role_wall_s
        )
        self.trace.bind(task=p.task_id)
        snapshot = EMPTY_MEMORY
        at_repair = self.memory is not None and getattr(self.memory, "when", "start") == "repair"
        if at_repair:
            snapshot = dict(EMPTY_MEMORY, retrieval=True, mode=self.memory.mode, when="repair")
        if self.memory is not None and not at_repair:
            query = p.prompt
            if self.memory.query == "summary" and self.memory.mode == "relevant":
                try:
                    obj = self.call("query", query_messages(p.prompt))
                except LLMError as exc:
                    if exc.category == "model_mismatch":
                        raise
                    obj = {}
                summary = obj.get("query") if isinstance(obj.get("query"), str) else None
                query = summary.strip() if summary and summary.strip() else p.prompt
                row["memory_query"] = query
            by_role = self.memory.for_roles(p.task_id, query)
            if self.memory.rerank == "llm" and self.memory.mode == "relevant":
                by_role = self.pick_lessons(by_role)
            self._lessons = {r: self.memory.render(ls) for r, ls in by_role.items()}
            ids = [lesson.id for ls in by_role.values() for lesson in ls]
            row["memory_ids"] = list(dict.fromkeys(ids))
            row["memory_ids_by_role"] = {r: [x.id for x in ls] for r, ls in by_role.items()}
            snapshot = dict(
                EMPTY_MEMORY,
                retrieval=True,
                lessons=row["memory_ids"],
                lessons_by_role=row["memory_ids_by_role"],
                mode=self.memory.mode,
                tester_reads=self.memory.tester_reads,
                pools=self.memory.pools,
            )
        self.trace.event("memory_before", snapshot=snapshot)
        try:
            if p.expected is not None:
                ref = given_expected(p)
            else:
                ref = (
                    self.execute("hidden_reference", p.canonical_solution, p.inputs)
                    if p.inputs
                    else ExecResult()
                )
            if not p.inputs or not ref.usable or not all(r.ok for r in ref.results):
                row.update(status="preparation_failure")
            else:
                self.interact(row)
                self.trace.event("stopped", reason=row["stop"])
                a = self.judge("judge_A", row["initial"], p.inputs, ref).all_passed
                b = (
                    a
                    if row["initial"] == row["terminal"]
                    else self.judge("judge_B", row["terminal"], p.inputs, ref).all_passed
                )
                row.update(status="complete", A=a, B=b, unicode_repairs=self.unicode_repairs)
                self.trace.event("evaluation", A=a, B=b, shared=row["initial"] == row["terminal"])
        except (LLMError, SandboxFailure, OSError) as exc:
            if isinstance(exc, LLMError) and exc.category == "model_mismatch":
                raise  # the provider answered with a different model: stop the run
            row.update(status="infrastructure_failure", error=type(exc).__name__)
        self.trace.event("memory_after", snapshot=snapshot)  # read only: never changes
        row["wall_s"] = time.monotonic() - start
        return row
