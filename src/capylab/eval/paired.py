"""One independent fixed-task observation. No generation loop or memory store."""

from __future__ import annotations

import ast
import json
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field

from capylab.agents import prompts
from capylab.config import PairedConfig
from capylab.eval.heldout import HeldoutProblem
from capylab.judge import compare_results, failure_feedback
from capylab.llm.base import LLMClient, LLMError, Message
from capylab.llm.structured import extract_json
from capylab.sandbox.base import ExecResult, Sandbox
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


def _inputs(reply: dict, problem: HeldoutProblem) -> tuple[int, list[list]]:
    """Keep valid siblings of malformed cases. Check available public type hints."""
    proposed = reply.get("inputs")
    if not isinstance(proposed, list):
        return 0, []
    try:
        fn = next(
            n
            for n in ast.parse(problem.prompt).body
            if isinstance(n, ast.FunctionDef) and n.name == problem.entry_point
        )
    except (StopIteration, SyntaxError):
        fn = None
    inputs = []
    for item in proposed[:12]:
        try:
            args = AttackTests(inputs=[item]).inputs[0]
            if len(json.dumps(args, allow_nan=False)) > 1500:
                continue
        except ValueError:
            continue
        if fn:
            params = fn.args.posonlyargs + fn.args.args
            if len(args) < len(params) - len(fn.args.defaults) or (
                not fn.args.vararg and len(args) > len(params)
            ):
                continue
            if any(
                p.annotation and not matches_type(v, ast.unparse(p.annotation))
                for p, v in zip(params, args, strict=False)
            ):
                continue
        if args not in inputs:
            inputs.append(args)
    return len(proposed), inputs


def _solution(reply: dict) -> str:
    try:
        return CoderSolution.model_validate(reply).code
    except ValueError:
        return ""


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

    @contextmanager
    def timed(self, role: str):
        start = time.monotonic()
        try:
            yield
        finally:
            self.role_wall_s[role] = self.role_wall_s.get(role, 0.0) + time.monotonic() - start

    def ask(self, role: str, **context: str) -> dict:
        """One generation per request, including malformed or truncated replies."""
        p, llm = self.problem, self.cfg.llm
        messages = [
            Message("system", f"{prompts.UNTRUSTED_RULE} {prompts.JSON_RULE}"),
            Message("user", prompts.paired_prompt(p.prompt, p.entry_point, role, **context)),
        ]
        options = dict(temperature=llm.temperature, max_tokens=llm.max_tokens, seed=self.cfg.seed)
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

    def execute(self, stage: str, code: str, inputs: list[list]) -> ExecResult:
        if not code:
            return ExecResult(load_error="malformed solution")
        result = self.sandbox.run(code, self.problem.entry_point, inputs)
        self.sandbox_s[stage] = self.sandbox_s.get(stage, 0.0) + result.wall_s
        self.trace.event("execution", stage=stage, result=asdict(result))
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

    def interact(self, row: dict) -> None:
        """The only stopping signal here is from the fixed, generated suite."""
        p = self.problem
        with self.timed("initial"):
            initial = _solution(self.ask("initial"))
        row.update(initial=initial, terminal=initial, repairs=0, detected=False)
        self.trace.event("initial", code=initial)
        with self.timed("tester"):
            generated, inputs = _inputs(self.ask("tester"), p)
            ref = (
                self.execute("tester_reference", p.canonical_solution, inputs)
                if inputs
                else ExecResult()
            )
            valid = sum(r.ok for r in ref.results) if ref.usable else 0
        row.update(generated=generated, valid=valid)
        self.trace.event("suite", generated=generated, inputs=inputs, valid=valid)
        if not valid:
            row["stop"] = "no_usable_tests"
            return
        while True:
            stage = "repair" if row["repairs"] else "initial"
            with self.timed(stage):
                report = self.judge(stage, row["terminal"], inputs, ref)
            self.trace.event(
                "visible",
                round=row["repairs"],
                code=row["terminal"],
                outcomes=report.model_dump()["outcomes"],
            )
            if report.all_passed:
                row["stop"] = "visible_success"
                return
            row["detected"] = True
            if row["repairs"] >= self.cfg.max_repairs:
                row["stop"] = "repair_limit"
                return
            with self.timed("repair"):
                reply = self.ask(
                    "repair", previous=row["terminal"], feedback=failure_feedback(report)[:3000]
                )
                row.update(terminal=_solution(reply), repairs=row["repairs"] + 1)

    def run(self) -> dict:
        p = self.problem
        start = time.monotonic()
        row = dict(
            task=p.task_id, calls=self.calls, sandbox_s=self.sandbox_s, role_wall_s=self.role_wall_s
        )
        self.trace.bind(task=p.task_id)
        self.trace.event("memory_before", snapshot=EMPTY_MEMORY)
        try:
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
                row.update(status="complete", A=a, B=b)
                self.trace.event("evaluation", A=a, B=b, shared=row["initial"] == row["terminal"])
        except (LLMError, SandboxFailure, OSError) as exc:
            row.update(status="infrastructure_failure", error=type(exc).__name__)
        self.trace.event("memory_after", snapshot=EMPTY_MEMORY)
        row["wall_s"] = time.monotonic() - start
        return row
