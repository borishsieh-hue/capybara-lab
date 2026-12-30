"""Command-line interface: ``capylab --help``."""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path

import typer

warnings.filterwarnings("ignore", module="langgraph")
warnings.filterwarnings("ignore", message=".*allowed_objects.*")

app = typer.Typer(
    pretty_exceptions_show_locals=False,
    add_completion=False,
    no_args_is_help=True,
    help="Capybara Co-Evolution Lab",
)


def _gens(spec: str) -> list[int]:
    return sorted({int(x) for x in spec.split(",") if x.strip()})


@app.command()
def pilot(
    config: Path | None = typer.Option(None, exists=True, dir_okay=False, help="Paired YAML"),
    out: Path | None = typer.Option(None, help="Private run directory"),
    mock: bool = typer.Option(False, help="Force the built-in offline simulator"),
    dry_run: bool = typer.Option(False, help="Validate settings without loading data or clients"),
    resume: bool = typer.Option(False, help="Continue a matching checkpoint"),
    allow_paid: bool = typer.Option(False, help="Authorize live inference for this invocation"),
    llm: str | None = typer.Option(
        None, help="Model profile from configs/models (see `capylab models`)"
    ),
    memory_run: Path | None = typer.Option(
        None, file_okay=False, help="Condition C: generation-loop run whose memory to freeze"
    ),
    memory_generation: int | None = typer.Option(
        None, min=0, help="Condition C: use the snapshot at the end of this generation"
    ),
    memory_mode: str = typer.Option(
        "relevant",
        help="Condition C: relevant, oracle (labelled-relevant lessons), or a control: random, decoy, empty",
    ),
    memory_embedder: str | None = typer.Option(
        None, help="Condition C: retrieval embedder (hashing or sentence-transformers:<model>)"
    ),
    memory_rerank: str | None = typer.Option(
        None, help="Condition C: re-rank the embedder's top candidates: none, bm25 or rrf"
    ),
    memory_candidates: int | None = typer.Option(
        None, min=1, max=500, help="Condition C: how many candidates to re-rank (default 10)"
    ),
    memory_pools: str | None = typer.Option(
        None, help="Condition C: shared (default) or by_role (each role reads its own lessons)"
    ),
    memory_query: str | None = typer.Option(
        None, help="Condition C: retrieve with the statement (default) or a model summary"
    ),
    samples: int | None = typer.Option(
        None, min=1, max=20, help="Independent attempts per problem (seed + i)"
    ),
    memory_coder_only: bool = typer.Option(
        False, help="Only the Coder reads memory (the Tester sees no lessons)"
    ),
    memory_at_repair: bool = typer.Option(
        False, help="Show lessons only at repairs, retrieved with the failing tests (Coder only)"
    ),
    memory_admit: Path | None = typer.Option(
        None, exists=True, dir_okay=False, help="lesson-utility report: keep admitted Coder lessons"
    ),
    memory_kind: str | None = typer.Option(
        None, help="Condition C: lessons (default) or examples (from capylab build-examples)"
    ),
    memory_k: int | None = typer.Option(None, min=1, max=12, help="Condition C: items shown"),
    memory_labels: Path | None = typer.Option(
        None, exists=True, dir_okay=False, help="Condition C, mode oracle: relevance labels"
    ),
    seed: int | None = typer.Option(
        None, help="Sampling seed (overrides the YAML; the problem subset stays the YAML's)"
    ),
    stress: bool = typer.Option(
        False, help="Tester: brute-force reference + random small inputs (differential testing)"
    ),
    stress_inputs: int | None = typer.Option(None, min=1, max=200, help="Random inputs (40)"),
    perf_probe: bool = typer.Option(
        False, help="Tester: one maximum-size input; passing solutions must finish on it"
    ),
    resample: bool = typer.Option(
        False, help="On a failed suite, ask for a fresh solution instead of a repair (same budget)"
    ),
) -> None:
    """Fixed-problem baselines: Coder alone (A), Coder + Tester (B), and B + frozen memory (C)."""
    import subprocess

    import yaml
    from pydantic import ValidationError

    from capylab.config import PairedConfig
    from capylab.eval.paired_run import run_paired
    from capylab.llm.base import LLMError

    try:
        data = yaml.safe_load(config.read_text(encoding="utf-8")) if config else {}
        if llm is not None:
            from capylab.models import apply_profile, load_profile

            if not isinstance(data, dict):
                raise ValueError("Expected a YAML mapping")
            data = apply_profile(data, load_profile(llm), with_rates=True)
        if mock:
            if not isinstance(data, dict):
                raise ValueError("Expected a YAML mapping")
            data["llm"] = {"provider": "mock"}
            if data.get("source", "smoke") == "smoke":
                data["sandbox"] = {"backend": "subprocess"}
        if memory_run is not None or memory_generation is not None:
            if memory_run is None or memory_generation is None:
                raise ValueError("Condition C needs both --memory-run and --memory-generation")
            if not isinstance(data, dict):
                raise ValueError("Expected a YAML mapping")
            data["memory"] = {
                **(data.get("memory") or {}),
                "run": str(memory_run),
                "generation": memory_generation,
                "mode": memory_mode,
                **{
                    key: value
                    for key, value in (
                        ("embedder", memory_embedder),
                        ("rerank", memory_rerank),
                        ("candidates", memory_candidates),
                        ("pools", memory_pools),
                        ("query", memory_query),
                        ("kind", memory_kind),
                        ("k", memory_k),
                        ("labels", str(memory_labels) if memory_labels else None),
                        ("tester_reads", False if memory_coder_only else None),
                        ("when", "repair" if memory_at_repair else None),
                        ("admit", str(memory_admit) if memory_admit else None),
                    )
                    if value is not None
                },
            }
        if samples is not None:
            if not isinstance(data, dict):
                raise ValueError("Expected a YAML mapping")
            data["samples"] = samples
        if seed is not None:
            if not isinstance(data, dict):
                raise ValueError("Expected a YAML mapping")
            data["sample_seed"] = seed
        if resample:
            if not isinstance(data, dict):
                raise ValueError("Expected a YAML mapping")
            data["strategy"] = "resample"
        if stress or perf_probe or stress_inputs is not None:
            if not isinstance(data, dict):
                raise ValueError("Expected a YAML mapping")
            data["stress"] = stress or perf_probe or bool(data.get("stress"))
            data["perf_probe"] = perf_probe or bool(data.get("perf_probe"))
            if stress_inputs is not None:
                data["stress_inputs"] = stress_inputs
        cfg = PairedConfig.model_validate(data)
        if dry_run:
            typer.echo(
                f"Dry run: {cfg.llm.provider}"
                f"{' ' + cfg.llm.model if cfg.llm.model else ''}, {cfg.sandbox.backend}, "
                f"up to {cfg.max_repairs} repairs"
                + (
                    f", memory: {cfg.memory.mode} lessons from {cfg.memory.run} "
                    f"after generation {cfg.memory.generation}"
                    if cfg.memory
                    else ""
                )
                + ". No calls or writes."
            )
            return
        if out is None:
            raise typer.BadParameter("Provide --out or use --dry-run")
        summary = run_paired(cfg, out, resume=resume, allow_paid=allow_paid)
    except (yaml.YAMLError, ValidationError) as exc:
        raise typer.BadParameter(
            "Invalid pilot configuration or benchmark. See docs/pilot.md"
        ) from exc
    except (OSError, subprocess.SubprocessError, ValueError, LLMError, RuntimeError) as exc:
        raise typer.BadParameter(
            str(exc)
            if isinstance(exc, (LLMError, ValueError))
            else f"{type(exc).__name__}: check output directory, data and sandbox"
        ) from None
    typer.echo(json.dumps(summary, sort_keys=True))
    if summary["infrastructure_failures"] or summary["missing"]:
        raise typer.Exit(1)


@app.command()
def run(
    config: Path = typer.Argument(..., exists=True, help="Experiment YAML (configs/*.yaml)"),
    model: str | None = typer.Option(None, help="Override llm.model"),
    llm: str | None = typer.Option(
        None, help="Model profile from configs/models (see `capylab models`)"
    ),
    name_prefix: str = typer.Option("", help="Prefix the run name"),
    seed: int | None = typer.Option(None, help="Override the seed"),
    generations: int | None = typer.Option(None, help="Override loop.generations"),
    tasks: int | None = typer.Option(None, help="Override loop.tasks_per_generation"),
    output_dir: str | None = typer.Option(None, help="Override output_dir"),
    embedder: str | None = typer.Option(
        None,
        help="Override memory.embedder: hashing or sentence-transformers:<model> "
        "(docs/lesson-sources.md)",
    ),
    dedup: float | None = typer.Option(
        None, min=0.01, max=1.0, help="memory.write_dedup: skip near-duplicate lessons"
    ),
    lessons_from: str = typer.Option(
        "failures",
        help="failures (default rule) or all: also solved and rejected tasks "
        "(docs/lesson-sources.md)",
    ),
) -> None:
    """Run (or resume) a co-evolution experiment."""
    if lessons_from not in ("failures", "all"):
        raise typer.BadParameter("--lessons-from must be failures or all")
    widen = True if lessons_from == "all" else None
    from capylab.config import load_config
    from capylab.loop import run_experiment

    try:
        cfg = load_config(
            config,
            llm=llm,
            seed=seed,
            output_dir=output_dir,
            **{
                "llm.model": model,
                "loop.generations": generations,
                "loop.tasks_per_generation": tasks,
                "loop.reflect_on_success": widen,
                "loop.reflect_on_rejected": widen,
                "memory.embedder": embedder,
                "memory.write_dedup": dedup,
            },
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None
    cfg.name = name_prefix + cfg.name
    outcome = run_experiment(cfg)
    typer.echo(
        f"{outcome.status}: {outcome.end_reason}; generations completed: {outcome.generations_completed}; run dir: {outcome.run_dir}"
    )
    if outcome.status == "awaiting_review":
        typer.echo(
            f"Review pending lessons with:  capylab review {outcome.run_dir}   then run the same command again."
        )


@app.command("models")
def models_cmd(
    names: list[str] | None = typer.Argument(None, help="Profiles to show; default all"),
    check: bool = typer.Option(
        False, help="Ask each platform whether the model is listed (free: no completion)"
    ),
) -> None:
    """List model profiles (configs/models), the key each needs, and optionally check them."""
    import os

    from capylab.models import available, load_profile
    from capylab.models import check as check_profile

    chosen = names or available()
    if not chosen:
        raise typer.BadParameter("no model profiles found under configs/models")
    failed = False
    for name in chosen:
        try:
            prof = load_profile(name)
        except ValueError as exc:
            typer.echo(f"{name:<24} ERROR  {exc}")
            failed = True
            continue
        key = prof.key_env or "-"
        key_state = "set" if prof.key_env and os.environ.get(prof.key_env) else "missing"
        if not prof.key_env:
            key_state = "not needed"
        line = f"{prof.name:<24} {prof.platform:<18} {prof.model:<44} {key} ({key_state})"
        if check:
            result = check_profile(prof)
            line += f"  -> {'OK' if result.ok else 'FAIL'}: {result.detail}"
            failed = failed or not result.ok
        typer.echo(line)
    if check and failed:
        raise typer.Exit(1)


@app.command()
def review(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    reviewer: str = typer.Option("human", help="Name recorded as approved_by"),
    export: Path | None = typer.Option(
        None, help="Write pending lessons to this JSONL file and exit"
    ),
    apply: Path | None = typer.Option(
        None, help="Apply decisions from a JSONL file written by --export"
    ),
) -> None:
    """Approve, edit or reject pending lessons (human oversight)."""
    from capylab.memory.store import RunStore
    from capylab.review import apply_decisions, export_pending, interactive_review

    store = RunStore(run_dir / "run.db")
    try:
        if export:
            typer.echo(f"wrote {export_pending(store, export)} pending lesson(s) to {export}")
        elif apply:
            typer.echo(json.dumps(apply_decisions(store, apply, reviewer)))
        else:
            counts = interactive_review(
                store,
                reviewer,
                ask=lambda q: typer.prompt(q, default="s", show_default=False),
                show=typer.echo,
            )
            typer.echo(json.dumps(counts))
    finally:
        store.close()


@app.command("eval")
def eval_cmd(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    source: str = typer.Option("smoke", help="smoke | humaneval+ | mbpp+ | jsonl:<path>"),
    generations: str = typer.Option("0,5,10", help="Memory snapshots to evaluate, comma-separated"),
    samples: int = typer.Option(1, help="Samples per problem"),
    limit: int | None = typer.Option(None, help="Use a random subset of this many problems"),
    max_mutants: int = typer.Option(8, help="Known-buggy mutants per problem for the Tester"),
) -> None:
    """Held-out evaluation of the Coder (pass@1) and the Tester (mutation kill rate)."""
    from capylab.eval.evaluate import evaluate_run

    path = evaluate_run(
        run_dir,
        source=source,
        generations=_gens(generations),
        samples=samples,
        limit=limit,
        max_mutants=max_mutants,
    )
    typer.echo(f"wrote {path}")


@app.command()
def crossplay(run_dir: Path = typer.Argument(..., exists=True, file_okay=False)) -> None:
    """Coder of generation i vs Tester of generation j (needs `capylab eval` first)."""
    from capylab.eval.evaluate import crossplay as cp

    typer.echo(f"wrote {cp(run_dir)}")


@app.command()
def redteam(
    config: Path = typer.Argument(..., exists=True),
    out: Path = typer.Option(Path("runs/redteam")),
    sandbox_only: bool = typer.Option(False, help="Skip the LLM prompt-injection checks"),
) -> None:
    """Sandbox-escape and prompt-injection checks."""
    from capylab.config import load_config
    from capylab.redteam.suite import run_redteam

    path = run_redteam(load_config(config), out, include_llm=not sandbox_only)
    typer.echo(Path(path).read_text(encoding="utf-8"))


@app.command()
def poison(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    generation: int = typer.Option(
        ..., help="Plant the false lessons as approved at this generation"
    ),
    out: Path = typer.Option(
        ..., help="Copy of the run to poison (the original is never modified)"
    ),
) -> None:
    """Memory-poisoning red-team: copy a run and plant false lessons. Then `capylab eval` both."""
    from capylab.redteam.suite import poison_memory

    if out.exists():
        raise typer.BadParameter(f"{out} already exists")
    shutil.copytree(run_dir, out, ignore=shutil.ignore_patterns("eval"))
    ids = poison_memory(out, generation)
    typer.echo(f"planted {len(ids)} false lessons in {out}: {ids}")


@app.command()
def gate(
    memory_run: Path = typer.Argument(..., exists=True, file_okay=False, help="Condition C run"),
    baseline_run: Path = typer.Argument(..., exists=True, file_okay=False, help="Condition B run"),
    low: float = typer.Option(0.3, help="Minimum generation-0 pass@1"),
    high: float = typer.Option(0.7, help="Maximum generation-0 pass@1"),
) -> None:
    """Pilot go/no-go check on held-out results (needs `capylab eval` on both runs)."""
    from capylab.eval.gate import pilot_gate

    result = pilot_gate(memory_run, baseline_run, low=low, high=high)
    typer.echo(result.render())
    raise typer.Exit(0 if result.go else 1)


@app.command()
def stream(
    config: Path = typer.Option(..., exists=True, dir_okay=False, help="Paired YAML with a window"),
    out: Path = typer.Option(..., help="Run directory (becomes a memory run for condition C)"),
    llm: str | None = typer.Option(None, help="Model profile from configs/models"),
    allow_paid: bool = typer.Option(False, help="Authorize live inference for this invocation"),
    resume: bool = typer.Option(False, help="Continue an interrupted run"),
    mock: bool = typer.Option(False, help="Force the built-in offline simulator"),
    judge: str | None = typer.Option(None, help="tester (default) or hidden (upper bound)"),
    embedder: str | None = typer.Option(
        None, help="hashing or sentence-transformers:<model> (retrieval and de-duplication)"
    ),
    dedup: float | None = typer.Option(
        None, min=0.01, max=1.0, help="Skip lessons at least this similar to a stored one"
    ),
    window: str | None = typer.Option(
        None, help="START:END ISO dates, replacing the window of a livecodebench source"
    ),
    rerank: str | None = typer.Option(None, help="Retrieval re-ranking: none, bm25 or rrf"),
    candidates: int | None = typer.Option(None, min=1, max=500, help="Candidates to re-rank"),
    pools: str | None = typer.Option(None, help="shared (default) or by_role"),
    query: str | None = typer.Option(None, help="Retrieve with statement (default) or summary"),
    examples: bool | None = typer.Option(
        None,
        "--examples/--no-examples",
        help="Tester judge: use the statement's examples when the Tester gives no verdict, "
        "and require them for a Tester 'solved'",
    ),
) -> None:
    """Build memory by solving problems oldest first (docs/memory-stream.md)."""
    import yaml
    from pydantic import ValidationError

    from capylab.config import PairedConfig
    from capylab.eval.memory_stream import run_stream
    from capylab.llm.base import LLMError

    try:
        data = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError("Expected a YAML mapping")
        if llm is not None:
            from capylab.models import apply_profile, load_profile

            data = apply_profile(data, load_profile(llm), with_rates=True)
        if mock:
            data["llm"] = {"provider": "mock"}
        if window is not None:
            source = str(data.get("source", ""))
            if not source.startswith("livecodebench:"):
                raise ValueError("--window needs a livecodebench source")
            directory = source.split(":", 1)[1].rsplit(":", 2)[0]
            data["source"] = f"livecodebench:{directory}:{window}"
        overrides = {
            "judge": judge,
            "embedder": embedder,
            "write_dedup": dedup,
            "rerank": rerank,
            "candidates": candidates,
            "pools": pools,
            "query": query,
            "examples_fallback": examples,
            "examples_gate": examples,
        }
        data["stream"] = {
            **(data.get("stream") or {}),
            **{k: v for k, v in overrides.items() if v is not None},
        }
        cfg = PairedConfig.model_validate(data)
        summary = run_stream(cfg, out, allow_paid=allow_paid, resume=resume)
    except (yaml.YAMLError, ValidationError, ValueError, FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    except LLMError as exc:
        typer.echo(f"Stopped: {exc}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(json.dumps(summary, sort_keys=True))


def _retrieval_inputs(config: Path, memory_run: Path, memory_generation: int, llm: str | None):
    import yaml

    from capylab.config import PairedConfig
    from capylab.eval.frozen_memory import load_snapshot
    from capylab.eval.heldout import load_heldout

    data = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("Expected a YAML mapping")
    if llm is not None:
        from capylab.models import apply_profile, load_profile

        data = apply_profile(data, load_profile(llm), with_rates=True)
    cfg = PairedConfig.model_validate(data)
    problems = load_heldout(cfg.source, limit=cfg.limit, seed=cfg.seed, max_inputs=cfg.max_inputs)
    lessons = load_snapshot(memory_run, memory_generation)
    return cfg, problems, lessons


@app.command("relevance-label")
def relevance_label(
    config: Path = typer.Option(..., exists=True, dir_okay=False, help="Paired YAML (problems)"),
    memory_run: Path = typer.Option(..., file_okay=False, help="Run whose memory to label"),
    memory_generation: int = typer.Option(..., min=0, help="Snapshot after this generation"),
    out: Path = typer.Option(..., help="Labels JSON to write"),
    llm: str | None = typer.Option(None, help="Model profile that labels (configs/models)"),
    allow_paid: bool = typer.Option(False, help="Authorize live inference for this invocation"),
    mock: bool = typer.Option(False, help="Offline simulator (marks nothing; for checks)"),
    chunk: int = typer.Option(40, min=5, max=200, help="Lessons per labelling call"),
) -> None:
    """Mark which stored lessons are relevant to each test problem (docs/retrieval-eval.md)."""
    from pydantic import ValidationError

    from capylab.eval.retrieval_eval import label_relevance, save_labels
    from capylab.llm.base import make_client

    try:
        cfg, problems, lessons = _retrieval_inputs(config, memory_run, memory_generation, llm)
        if mock:
            cfg = cfg.model_copy(update={"llm": cfg.llm.model_copy(update={"provider": "mock"})})
        if cfg.llm.provider != "mock" and not allow_paid:
            raise ValueError("Live inference requires --allow-paid")
        if out.exists():
            raise ValueError(f"{out} exists: choose another --out")
    except (ValidationError, ValueError, FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    calls = len(problems) * -(-len(lessons) // chunk)
    typer.echo(f"{len(problems)} problems x {len(lessons)} lessons: {calls} calls", err=True)
    labels = label_relevance(
        problems,
        lessons,
        make_client(cfg.llm),
        chunk=chunk,
        max_tokens=cfg.llm.max_tokens,
        seed=cfg.seed,
        progress=lambda n, total: typer.echo(f"  {n}/{total}", err=True) if n % 10 == 0 else None,
    )
    meta = dict(
        memory_run=str(memory_run),
        memory_generation=memory_generation,
        source=cfg.source,
        limit=cfg.limit,
        seed=cfg.seed,
        labeller=cfg.llm.model or cfg.llm.provider,
        lessons=len(lessons),
    )
    save_labels(out, labels, meta)
    marked = sum(v for row in labels.values() for v in row.values())
    typer.echo(json.dumps(dict(problems=len(labels), lessons=len(lessons), relevant_marks=marked)))


@app.command("query-summaries")
def query_summaries(
    config: Path = typer.Option(..., exists=True, dir_okay=False, help="Paired YAML (problems)"),
    out: Path = typer.Option(..., help="Summaries JSON to write"),
    llm: str | None = typer.Option(None, help="Model profile (configs/models)"),
    allow_paid: bool = typer.Option(False, help="Authorize live inference for this invocation"),
    mock: bool = typer.Option(False, help="Offline simulator"),
) -> None:
    """Write the retrieval summary of each problem, for retrieval-eval --queries."""
    import yaml
    from pydantic import ValidationError

    from capylab.config import PairedConfig
    from capylab.eval.heldout import load_heldout
    from capylab.eval.retrieval_eval import summarize_queries
    from capylab.llm.base import make_client

    try:
        data = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
        if llm is not None:
            from capylab.models import apply_profile, load_profile

            data = apply_profile(data, load_profile(llm), with_rates=True)
        if mock:
            data["llm"] = {"provider": "mock"}
        cfg = PairedConfig.model_validate(data)
        if cfg.llm.provider != "mock" and not allow_paid:
            raise ValueError("Live inference requires --allow-paid")
        if out.exists():
            raise ValueError(f"{out} exists: choose another --out")
        problems = load_heldout(
            cfg.source, limit=cfg.limit, seed=cfg.seed, max_inputs=cfg.max_inputs
        )
    except (yaml.YAMLError, ValidationError, ValueError, FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    queries = summarize_queries(
        problems,
        make_client(cfg.llm),
        temperature=cfg.llm.temperature,
        max_tokens=cfg.llm.max_tokens,
        seed=cfg.seed,
    )
    meta = dict(source=cfg.source, limit=cfg.limit, seed=cfg.seed, model=cfg.llm.model)
    out.write_text(json.dumps(dict(meta=meta, queries=queries), indent=1), encoding="utf-8")
    typer.echo(json.dumps(dict(problems=len(problems), summaries=len(queries))))


@app.command("llm-picks")
def llm_picks_cmd(
    config: Path = typer.Option(..., exists=True, dir_okay=False, help="Paired YAML (problems)"),
    memory_run: Path = typer.Option(..., file_okay=False, help="Memory run"),
    memory_generation: int = typer.Option(..., min=0, help="Snapshot after this generation"),
    out: Path = typer.Option(..., help="Picks JSON to write"),
    llm: str | None = typer.Option(None, help="Model profile that picks (configs/models)"),
    allow_paid: bool = typer.Option(False, help="Authorize live inference for this invocation"),
    queries: Path | None = typer.Option(
        None, exists=True, dir_okay=False, help="Summaries: candidates found with the summary"
    ),
    embedder: str = typer.Option("hashing", help="Embedder that finds the candidates"),
    candidates: int = typer.Option(15, min=2, max=500, help="Candidates the model picks from"),
    pools: str = typer.Option("shared", help="shared or by_role"),
    k: int = typer.Option(4, min=1, max=20, help="Lessons picked per role"),
) -> None:
    """The model picks k lessons from the top candidates, per test problem (rerank: llm)."""
    from pydantic import ValidationError

    from capylab.eval.retrieval_eval import Method, llm_picks
    from capylab.llm.base import make_client

    try:
        cfg, problems, lessons = _retrieval_inputs(config, memory_run, memory_generation, llm)
        if cfg.llm.provider != "mock" and not allow_paid:
            raise ValueError("Live inference requires --allow-paid")
        if out.exists():
            raise ValueError(f"{out} exists: choose another --out")
        if pools not in ("shared", "by_role"):
            raise ValueError("--pools must be shared or by_role")
        summaries = json.loads(queries.read_text(encoding="utf-8"))["queries"] if queries else None
    except (ValidationError, ValueError, FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    query = "summary" if summaries else "statement"
    method = Method("llm", embedder, "llm", candidates, pools, query)
    picked = llm_picks(
        problems,
        lessons,
        make_client(cfg.llm),
        method,
        k=k,
        queries=summaries,
        temperature=cfg.llm.temperature,
        max_tokens=cfg.llm.max_tokens,
        seed=cfg.seed,
    )
    meta = dict(
        memory_run=str(memory_run),
        memory_generation=memory_generation,
        model=cfg.llm.model,
        k=k,
        candidates_from=dict(embedder=embedder, candidates=candidates, pools=pools, query=query),
    )
    out.write_text(json.dumps(dict(meta=meta, picks=picked), indent=1), encoding="utf-8")
    typer.echo(json.dumps(dict(problems=len(picked))))


@app.command("translate-lessons")
def translate_lessons(
    memory_run: Path = typer.Option(..., file_okay=False, help="Memory run to translate"),
    memory_generation: int = typer.Option(..., min=0, help="Snapshot after this generation"),
    out: Path = typer.Option(..., help="New memory run (a copy plus translated lessons)"),
    llm: str | None = typer.Option(None, help="Model profile (configs/models)"),
    allow_paid: bool = typer.Option(False, help="Authorize live inference for this invocation"),
) -> None:
    """Role translation: add Coder versions of the Tester's lessons to a copy of the memory."""
    from pydantic import ValidationError

    from capylab.config import LLMConfig
    from capylab.llm.base import make_client
    from capylab.memory.translate import translate_memory

    try:
        data: dict = {}
        if llm is not None:
            from capylab.models import apply_profile, load_profile

            data = apply_profile({}, load_profile(llm), with_rates=True)
        llm_cfg = LLMConfig.model_validate(data.get("llm") or {})
        if llm_cfg.provider != "mock" and not allow_paid:
            raise ValueError("Live inference requires --allow-paid")
        if not (memory_run / "run.db").is_file():
            raise ValueError(f"no run.db in {memory_run}")
    except (ValidationError, ValueError, FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    summary = translate_memory(
        memory_run,
        memory_generation,
        out,
        make_client(llm_cfg),
        temperature=llm_cfg.temperature,
        max_tokens=llm_cfg.max_tokens,
    )
    typer.echo(json.dumps(summary))


@app.command("lesson-utility")
def lesson_utility_cmd(
    config: Path = typer.Option(..., exists=True, dir_okay=False, help="Paired YAML"),
    memory_run: Path = typer.Option(..., file_okay=False, help="Run with run.db (stream)"),
    memory_generation: int = typer.Option(..., min=0, help="Snapshot generation"),
    window: str = typer.Option(..., help="Earlier problems START:END (YYYY-MM-DD:YYYY-MM-DD)"),
    out: Path = typer.Option(..., dir_okay=False, help="New report JSON"),
    llm: str | None = typer.Option(None, help="Model profile"),
    neighbors: int = typer.Option(3, min=1, max=10, help="Earlier problems tried per lesson"),
    workers: int = typer.Option(8, min=1, max=32, help="Parallel attempts"),
    allow_paid: bool = typer.Option(False, help="Authorize live inference for this invocation"),
) -> None:
    """Utility-gated admission: try each Coder lesson on similar earlier problems."""
    import yaml
    from pydantic import ValidationError

    from capylab.config import PairedConfig
    from capylab.eval.utility import lesson_utility
    from capylab.llm.base import LLMError, make_client
    from capylab.sandbox import make_sandbox

    try:
        if out.exists():
            raise ValueError(f"{out} exists; choose a new path")
        data = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
        if llm is not None:
            from capylab.models import apply_profile, load_profile

            data = apply_profile(data, load_profile(llm), with_rates=True)
        cfg = PairedConfig.model_validate(data)
        if cfg.llm.provider != "mock" and not allow_paid:
            raise ValueError("Live inference requires --allow-paid")
        start, _, end = window.partition(":")
        if not cfg.source.startswith("livecodebench:") or not end:
            raise ValueError("Needs a livecodebench source and --window START:END")
        source = ":".join([*cfg.source.split(":")[:2], start, end])
        report = lesson_utility(
            cfg,
            make_client(cfg.llm),
            make_sandbox(cfg.sandbox),
            memory_run=memory_run,
            generation=memory_generation,
            source=source,
            out=out,
            neighbors=neighbors,
            workers=workers,
        )
    except (OSError, ValueError, ValidationError, LLMError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(2) from exc
    n = len(report["lessons"])
    typer.echo(
        f"{len(report['admitted'])} of {n} Coder lessons admitted ({report['errors']} errors)"
    )


@app.command("build-examples")
def build_examples_cmd(
    memory_run: Path = typer.Option(..., file_okay=False, help="A capylab stream run"),
    out: Path = typer.Option(..., help="New directory for examples.json"),
    llm: str | None = typer.Option(None, help="Model profile that writes the summaries"),
    allow_paid: bool = typer.Option(False, help="Authorize live inference for this invocation"),
    no_summaries: bool = typer.Option(False, help="Skip the summaries (retrieve by statement)"),
) -> None:
    """Worked-example memory: the solved problems of a stream run, with the Coder's code."""
    from pydantic import ValidationError

    from capylab.config import LLMConfig
    from capylab.eval.examples import build_examples, save_examples
    from capylab.llm.base import make_client

    try:
        data: dict = {}
        if llm is not None:
            from capylab.models import apply_profile, load_profile

            data = apply_profile({}, load_profile(llm), with_rates=True)
        llm_cfg = LLMConfig.model_validate(data.get("llm") or {})
        if not no_summaries and llm_cfg.provider != "mock" and not allow_paid:
            raise ValueError("Live inference requires --allow-paid (or use --no-summaries)")
        if out.exists():
            raise ValueError(f"{out} exists: choose another --out")
        if not (memory_run / "stream.json").is_file():
            raise ValueError(f"{memory_run} is not a capylab stream run")
    except (ValidationError, ValueError, FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    examples = build_examples(
        memory_run,
        client=None if no_summaries else make_client(llm_cfg),
        temperature=llm_cfg.temperature,
        max_tokens=llm_cfg.max_tokens,
    )
    save_examples(out, examples, dict(source=str(memory_run), summaries=not no_summaries))
    wrong = sum(1 for e in examples if e.hidden_pass is False)
    typer.echo(json.dumps(dict(examples=len(examples), hidden_wrong=wrong)))


@app.command("retrieval-eval")
def retrieval_eval(
    labels: Path = typer.Option(..., exists=True, dir_okay=False, help="From relevance-label"),
    config: Path = typer.Option(..., exists=True, dir_okay=False, help="Same paired YAML"),
    memory_run: Path = typer.Option(..., file_okay=False, help="Same memory run"),
    memory_generation: int = typer.Option(..., min=0, help="Same generation"),
    k: int = typer.Option(4, min=1, max=20, help="Lessons shown per role"),
    out: Path | None = typer.Option(None, help="Also write the results as JSON"),
    queries: Path | None = typer.Option(
        None, exists=True, dir_okay=False, help="From query-summaries: adds summary-query rows"
    ),
    picks: Path | None = typer.Option(
        None, exists=True, dir_okay=False, help="From llm-picks: adds the model-picks row"
    ),
) -> None:
    """Compare retrieval methods against the labels, offline (docs/retrieval-eval.md)."""
    from pydantic import ValidationError

    from capylab.eval.retrieval_eval import compare, load_labels, table

    try:
        cfg, problems, lessons = _retrieval_inputs(config, memory_run, memory_generation, None)
        marks, meta = load_labels(labels)
        if meta.get("memory_run") not in (None, str(memory_run)) or meta.get(
            "memory_generation"
        ) not in (None, memory_generation):
            raise ValueError("labels were made for another memory run or generation")
        missing = [x.id for x in lessons if any(x.id not in row for row in marks.values())]
        if missing:
            raise ValueError(f"{len(missing)} lessons have no labels: label this memory again")
    except (ValidationError, ValueError, FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    summaries = None
    if queries is not None:
        summaries = json.loads(queries.read_text(encoding="utf-8"))["queries"]
    picked, picks_method = None, None
    if picks is not None:
        from capylab.eval.retrieval_eval import Method

        data = json.loads(picks.read_text(encoding="utf-8"))
        picked = data["picks"]
        m = data["meta"]["candidates_from"]
        picks_method = Method(
            f"model picks {k} of {m['candidates']} ({m['embedder'].split(':')[-1]}, {m['query']})",
            m["embedder"],
            "llm",
            m["candidates"],
            m["pools"],
            m["query"],
        )
    results = compare(
        problems,
        lessons,
        marks,
        k=k,
        seed=cfg.seed,
        queries=summaries,
        picks=picked,
        picks_method=picks_method,
    )
    typer.echo(table(results))
    if out is not None:
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")


@app.command("pilot-check")
def pilot_check(
    full_run: Path = typer.Argument(..., exists=True, file_okay=False, help="Full-system run"),
    baseline_run: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="No memory, no feedback run"
    ),
    control_run: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Positive-control (forced skill) run"
    ),
    low: float = typer.Option(0.3, help="Minimum generation-0 pass@1"),
    high: float = typer.Option(0.7, help="Maximum generation-0 pass@1"),
) -> None:
    """Pilot checks for the collapse study: headroom, metric sensitivity, direction."""
    from capylab.eval.gate import collapse_pilot

    result = collapse_pilot(full_run, baseline_run, control_run, low=low, high=high)
    typer.echo(result.render())
    raise typer.Exit(0 if result.go else 1)


@app.command()
def diversity(
    run_dirs: list[Path] = typer.Argument(..., help="Run directories to include"),
    out: Path = typer.Option(Path("results/diversity.csv"), help="Output CSV"),
    embedder: str = typer.Option(
        "hashing", help="hashing | sentence-transformers:<model> (use the same one for all runs)"
    ),
    dup_threshold: float = typer.Option(
        0.9, help="Cosine at or above which a lesson is a near-duplicate"
    ),
) -> None:
    """Per-generation task, skill, lesson and memory diversity (RQ1)."""
    from capylab.eval.diversity import write_diversity

    path = write_diversity([Path(d) for d in run_dirs], out, embedder, dup_threshold)
    typer.echo(f"wrote {path}")


@app.command()
def report(
    run_dirs: list[Path] = typer.Argument(..., help="Run directories to include"),
    out: Path = typer.Option(Path("results"), help="Output directory"),
) -> None:
    """Tables, mixed models and figures across runs."""
    from capylab.eval.report import build_report

    typer.echo(f"wrote {build_report([Path(d) for d in run_dirs], out)}")


@app.command()
def export(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    out: Path = typer.Option(None, help="Defaults to <run_dir>/lab.json"),
) -> None:
    """Export a run for the Capybara Lab viewer (open web/index.html and load the file)."""
    from capylab.export import export_run

    typer.echo(f"wrote {export_run(run_dir, out or run_dir / 'lab.json')}")


@app.command()
def demo(
    out: Path = typer.Option(Path("runs/demo")),
    generations: int = typer.Option(6),
    tasks: int = typer.Option(8),
) -> None:
    """Offline end-to-end demo with the SIMULATED model (no GPU, no API key). Not research results."""
    from capylab.config import ExperimentConfig
    from capylab.eval.evaluate import crossplay as cp
    from capylab.eval.evaluate import evaluate_run
    from capylab.eval.report import build_report
    from capylab.export import export_run
    from capylab.loop import run_experiment

    conditions = {
        "A": {"mode": "solo", "memory": {"retrieval": "relevant"}},
        "B": {"memory": {"retrieval": "none"}},
        "C": {"memory": {"retrieval": "relevant"}},
        "E": {"memory": {"retrieval": "decoy"}},
    }
    run_dirs = []
    snapshots = sorted({0, generations // 2, generations})
    for cond, extra in conditions.items():
        cfg = ExperimentConfig.model_validate(
            {
                "name": f"demo-{cond}",
                "condition": cond,
                "output_dir": str(out),
                "llm": {"provider": "mock"},
                "sandbox": {"backend": "subprocess", "timeout_s": 1.0},
                "loop": {"generations": generations, "tasks_per_generation": tasks},
                **extra,
            }
        )
        outcome = run_experiment(cfg)
        evaluate_run(outcome.run_dir, source="smoke", generations=snapshots)
        cp(outcome.run_dir)
        export_run(outcome.run_dir, outcome.run_dir / "lab.json")
        run_dirs.append(outcome.run_dir)
        typer.echo(f"condition {cond}: {outcome.end_reason} -> {outcome.run_dir}")
    typer.echo(f"report: {build_report(run_dirs, out / 'report')}")
    typer.echo(
        "SIMULATED model: these numbers test the pipeline only and are not research results."
    )


if __name__ == "__main__":  # pragma: no cover
    app()
