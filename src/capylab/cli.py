"""Command-line interface: ``capylab --help``."""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path

import typer

warnings.filterwarnings("ignore", module="langgraph")
warnings.filterwarnings("ignore", message=".*allowed_objects.*")

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Capybara Co-Evolution Lab")


def _gens(spec: str) -> list[int]:
    return sorted({int(x) for x in spec.split(",") if x.strip()})


@app.command()
def run(
    config: Path = typer.Argument(..., exists=True, help="Experiment YAML (configs/*.yaml)"),
    seed: int | None = typer.Option(None, help="Override the seed"),
    generations: int | None = typer.Option(None, help="Override loop.generations"),
    tasks: int | None = typer.Option(None, help="Override loop.tasks_per_generation"),
    output_dir: str | None = typer.Option(None, help="Override output_dir"),
) -> None:
    """Run (or resume) a co-evolution experiment."""
    from capylab.config import load_config
    from capylab.loop import run_experiment

    cfg = load_config(
        config,
        seed=seed,
        output_dir=output_dir,
        **{"loop.generations": generations, "loop.tasks_per_generation": tasks},
    )
    outcome = run_experiment(cfg)
    typer.echo(
        f"{outcome.status}: {outcome.end_reason}; generations completed: {outcome.generations_completed}; run dir: {outcome.run_dir}"
    )
    if outcome.status == "awaiting_review":
        typer.echo(
            f"Review pending lessons with:  capylab review {outcome.run_dir}   then run the same command again."
        )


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
