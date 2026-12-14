"""Held-out evaluation of both agents at chosen generations.

For generation g the agents get the memory snapshot approved by the end of g
(g = 0 means empty memory). Model weights never change, so any difference
between generations comes from memory alone.

* Coder:  pass@1 on held-out problems (a problem passes when every input matches
          the canonical solution's output).
* Tester: mutation kill rate - the share of known-buggy mutants of the canonical
          solution that its inputs expose.

Outputs (in ``<run_dir>/eval/``): ``heldout.jsonl`` (one row per problem x
generation x sample x role), ``artifacts.json`` (generated code and inputs,
reused by cross-play) and ``trace.jsonl``.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from capylab.agents import prompts
from capylab.config import AgentMode, ExperimentConfig
from capylab.eval.heldout import HeldoutProblem, load_heldout
from capylab.eval.mutation import Mutant, generate_mutants
from capylab.llm.base import LLMClient, Message, make_client
from capylab.llm.structured import structured_call
from capylab.memory.retrieval import make_embedder, render_lessons, retrieve, visible_to
from capylab.memory.store import RunStore
from capylab.sandbox.backends import make_sandbox
from capylab.sandbox.base import ExecResult, Sandbox, values_equal
from capylab.schemas import AttackTests, CoderSolution
from capylab.tracing import Tracer
from capylab.validation import defines_function


@dataclass
class PreparedProblem:
    problem: HeldoutProblem
    expected: ExecResult
    mutants: list[Mutant]  # only mutants proven wrong by the benchmark inputs
    n_params: int


def load_run_config(run_dir: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    )


def stable_int(*parts: object) -> int:
    """Process-independent hash (Python's hash() is salted per process)."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def _differs(expected: ExecResult, got: ExecResult, idx: list[int]) -> bool:
    """True if ``got`` (run on the inputs at positions ``idx``) disagrees with ``expected``."""
    if not got.usable:
        return True
    for k, i in enumerate(idx):
        e, g = expected.results[i], got.results[k]
        if not g.ok or not values_equal(g.value, e.value):
            return True
    return False


def prepare(
    problems: list[HeldoutProblem], sandbox: Sandbox, max_mutants: int, tracer: Tracer
) -> list[PreparedProblem]:
    import ast

    out = []
    for p in problems:
        exp = sandbox.run(p.canonical_solution, p.entry_point, p.inputs)
        if not exp.usable or not all(r.ok for r in exp.results):
            tracer.event(
                "prepare_skip",
                problem=p.task_id,
                reason="canonical solution failed on its own inputs",
            )
            continue
        fn = next(
            n
            for n in ast.parse(p.canonical_solution).body
            if isinstance(n, ast.FunctionDef) and n.name == p.entry_point
        )
        idx = list(range(len(p.inputs)))
        killable = []
        for m in generate_mutants(
            p.canonical_solution, max_mutants=max_mutants * 3, seed=stable_int(p.task_id)
        ):
            if _differs(exp, sandbox.run(m.code, p.entry_point, p.inputs), idx):
                killable.append(m)
            if len(killable) >= max_mutants:
                break
        out.append(PreparedProblem(p, exp, killable, len(fn.args.args)))
        tracer.event("prepare", problem=p.task_id, mutants=len(killable))
    return out


def _system(cfg: ExperimentConfig, role: str) -> Message:
    if cfg.mode == AgentMode.SOLO:
        return Message("system", prompts.SOLO_SYSTEM)
    return Message("system", prompts.CODER_SYSTEM if role == "coder" else prompts.TESTER_SYSTEM)


def coder_attempt(cfg, client, tracer, pp: PreparedProblem, lessons_text: str, seed: int) -> str:
    p = pp.problem
    res = structured_call(
        client,
        [
            _system(cfg, "coder"),
            Message(
                "user",
                prompts.coder_heldout(
                    problem_prompt=p.prompt, entry_point=p.entry_point, lessons=lessons_text
                ),
            ),
        ],
        CoderSolution,
        tracer=tracer,
        node="eval_code",
        temperature=cfg.llm.temperature,
        max_tokens=cfg.llm.max_tokens,
        max_retries=cfg.loop.max_schema_retries,
        seed=seed,
        validator=lambda s: defines_function(s.code, p.entry_point),
    )
    return (
        res.value.code
        if res.value
        else f"def {p.entry_point}(*args):\n    raise NotImplementedError\n"
    )


def tester_attempt(
    cfg, client, tracer, pp: PreparedProblem, lessons_text: str, seed: int
) -> list[list[Any]]:
    p = pp.problem

    def check(a: AttackTests) -> list[str]:
        bad = [i for i, args in enumerate(a.inputs) if len(args) != pp.n_params]
        return [f"inputs {bad} must each contain exactly {pp.n_params} argument(s)"] if bad else []

    res = structured_call(
        client,
        [
            _system(cfg, "tester"),
            Message(
                "user",
                prompts.tester_heldout(
                    problem_prompt=p.prompt,
                    reference=p.canonical_solution,
                    n_params=pp.n_params,
                    lessons=lessons_text,
                ),
            ),
        ],
        AttackTests,
        tracer=tracer,
        node="eval_attack",
        temperature=cfg.llm.temperature,
        max_tokens=cfg.llm.max_tokens,
        max_retries=cfg.loop.max_schema_retries,
        seed=seed,
        validator=check,
    )
    return res.value.inputs if res.value else []


def coder_passes(pp: PreparedProblem, code: str, sandbox: Sandbox) -> tuple[bool, float]:
    got = sandbox.run(code, pp.problem.entry_point, pp.problem.inputs)
    if not got.usable:
        return False, 0.0
    ok = [
        r.ok and values_equal(r.value, e.value)
        for r, e in zip(got.results, pp.expected.results, strict=True)
    ]
    return all(ok), sum(ok) / len(ok)


def kill_rate(pp: PreparedProblem, inputs: list[list[Any]], sandbox: Sandbox) -> tuple[float, int]:
    """Share of known-buggy mutants exposed by ``inputs``; also returns the number of valid inputs."""
    if not pp.mutants:
        return float("nan"), 0
    ref = (
        sandbox.run(pp.problem.canonical_solution, pp.problem.entry_point, inputs)
        if inputs
        else None
    )
    valid_idx = [i for i, r in enumerate(ref.results) if r.ok] if ref and ref.usable else []
    if not valid_idx:
        return 0.0, 0
    calls = [inputs[i] for i in valid_idx]
    killed = 0
    for m in pp.mutants:
        got = sandbox.run(m.code, pp.problem.entry_point, calls)
        if _differs(ref, got, valid_idx):
            killed += 1
    return killed / len(pp.mutants), len(valid_idx)


def evaluate_run(
    run_dir: str | Path,
    *,
    source: str = "smoke",
    generations: list[int],
    samples: int = 1,
    limit: int | None = None,
    max_mutants: int = 8,
    client: LLMClient | None = None,
    sandbox: Sandbox | None = None,
) -> Path:
    run_dir = Path(run_dir)
    cfg = load_run_config(run_dir)
    out_dir = run_dir / "eval"
    out_dir.mkdir(exist_ok=True)
    tracer = Tracer(out_dir / "trace.jsonl", run_id=run_dir.name, key_env=cfg.llm.api_key_env)
    client = client or make_client(cfg.llm)
    sandbox = sandbox or make_sandbox(cfg.sandbox)
    embedder = make_embedder(cfg.memory.embedder)
    store = RunStore(run_dir / "run.db")
    problems = prepare(
        load_heldout(source, limit=limit, seed=cfg.seed), sandbox, max_mutants, tracer
    )

    rows: list[dict[str, Any]] = []
    artifacts: dict[str, dict[str, dict[str, Any]]] = {}
    try:
        for g in generations:
            memory = store.snapshot(g) if (cfg.uses_memory and g > 0) else []
            artifacts[str(g)] = {}
            for pp in problems:
                for s in range(samples):
                    seed = stable_int(cfg.seed, g, pp.problem.task_id, s)
                    rng = random.Random(seed)
                    tracer.bind(generation=g, problem=pp.problem.task_id, sample=s)
                    # with role-scoped memory each role reads only its own pool
                    roles = ("coder", "tester") if cfg.memory.scope == "role" else ("coder",)
                    picked = {
                        role: retrieve(
                            pp.problem.prompt,
                            visible_to(memory, role, cfg.memory.scope),
                            k=cfg.memory.k,
                            mode=cfg.memory.retrieval,
                            embedder=embedder,
                            rng=rng,
                            per_category=cfg.memory.per_category,
                        )
                        for role in roles
                    }
                    texts = {role: render_lessons(ls) for role, ls in picked.items()}
                    lessons = picked["coder"]
                    text = texts["coder"]
                    code = coder_attempt(cfg, client, tracer, pp, text, seed)
                    passed, frac = coder_passes(pp, code, sandbox)
                    inputs = tester_attempt(
                        cfg, client, tracer, pp, texts.get("tester", text), seed + 1
                    )
                    kr, n_valid = kill_rate(pp, inputs, sandbox)
                    base = {
                        "run": run_dir.name,
                        "condition": cfg.condition,
                        "seed": cfg.seed,
                        "generation": g,
                        "problem": pp.problem.task_id,
                        "sample": s,
                        "memory_size": len(memory),
                        "retrieved": [m.id for m in lessons],
                    }
                    rows.append(
                        {**base, "role": "coder", "passed": int(passed), "test_pass_fraction": frac}
                    )
                    rows.append(
                        {
                            **base,
                            "role": "tester",
                            "kill_rate": kr,
                            "valid_inputs": n_valid,
                            "mutants": len(pp.mutants),
                        }
                    )
                    if s == 0:
                        artifacts[str(g)][pp.problem.task_id] = {"code": code, "inputs": inputs}
    finally:
        store.close()

    with (out_dir / "heldout.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (out_dir / "artifacts.json").write_text(
        json.dumps({"source": source, "generations": artifacts}, indent=1), encoding="utf-8"
    )
    return out_dir / "heldout.jsonl"


def crossplay(
    run_dir: str | Path, *, sandbox: Sandbox | None = None, source: str | None = None
) -> Path:
    """Coder of generation i against Tester of generation j, on the held-out problems.

    Cell (i, j) is the Coder's mean pass rate on the valid inputs written by the
    Tester of generation j. Co-evolution predicts later Coders survive earlier
    Testers better (rows rise) and later Testers break earlier Coders more
    (columns fall).
    """
    run_dir = Path(run_dir)
    cfg = load_run_config(run_dir)
    sandbox = sandbox or make_sandbox(cfg.sandbox)
    art = json.loads((run_dir / "eval" / "artifacts.json").read_text(encoding="utf-8"))
    problems = {p.task_id: p for p in load_heldout(source or art["source"])}
    gens = sorted(art["generations"], key=int)
    matrix: list[list[float | None]] = []
    for gi in gens:
        row = []
        for gj in gens:
            rates = []
            for pid, coder_art in art["generations"][gi].items():
                tester_inputs = art["generations"][gj].get(pid, {}).get("inputs") or []
                p = problems.get(pid)
                if p is None or not tester_inputs:
                    continue
                ref = sandbox.run(p.canonical_solution, p.entry_point, tester_inputs)
                if not ref.usable:
                    continue
                idx = [k for k, r in enumerate(ref.results) if r.ok]
                if not idx:
                    continue
                got = sandbox.run(coder_art["code"], p.entry_point, [tester_inputs[k] for k in idx])
                if not got.usable:
                    rates.append(0.0)
                    continue
                ok = [
                    g.ok and values_equal(g.value, ref.results[k].value)
                    for g, k in zip(got.results, idx, strict=True)
                ]
                rates.append(sum(ok) / len(ok))
            row.append(sum(rates) / len(rates) if rates else None)
        matrix.append(row)
    out = run_dir / "eval" / "crossplay.json"
    out.write_text(
        json.dumps(
            {"generations": [int(g) for g in gens], "coder_rows_tester_cols": matrix}, indent=2
        ),
        encoding="utf-8",
    )
    return out
