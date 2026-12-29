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
        "relevant", help="Condition C: relevant, or a control: random, decoy, empty"
    ),
    memory_embedder: str | None = typer.Option(
        None, help="Condition C: retrieval embedder (hashing or sentence-transformers:<model>)"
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
                **({"embedder": memory_embedder} if memory_embedder else {}),
            }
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
        overrides = {"judge": judge, "embedder": embedder, "write_dedup": dedup}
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
