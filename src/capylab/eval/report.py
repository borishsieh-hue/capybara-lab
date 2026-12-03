"""Build ``report.md`` and figures from one or more run directories."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from capylab.eval.diversity import run_diversity, write_diversity
from capylab.eval.stats import fit_models, load_rows, summarise
from capylab.memory.store import RunStore


def training_metrics(run_dir: Path) -> dict:
    store = RunStore(run_dir / "run.db")
    try:
        tasks = store.tasks()
        gens = store.generations()
        cond = store.get_meta("condition", "?")
    finally:
        store.close()
    valid = [t for t in tasks if t["valid"] and t["first_pass_rate"] is not None]
    failing_first = [t for t in valid if t["first_pass_rate"] < 1.0]
    recovered = [t for t in failing_first if t["solved"]]
    solved = [t for t in valid if t["solved"]]
    tokens = sum(g["tokens"] or 0 for g in gens)
    latency = sum(g["latency_s"] or 0 for g in gens)
    cite_hits = cite_total = 0
    for t in valid:
        retrieved = set(json.loads(t["retrieved_lessons"] or "[]"))
        cited = set(json.loads(t["cited_lessons"] or "[]"))
        if retrieved:
            cite_total += len(retrieved)
            cite_hits += len(retrieved & cited)
    reasons: dict[str, int] = {}
    for t in tasks:
        reasons[t["end_reason"]] = reasons.get(t["end_reason"], 0) + 1
    return {
        "run": run_dir.name,
        "condition": cond,
        "tasks": len(tasks),
        "invalid_task_rate": 1 - len(valid) / len(tasks) if tasks else float("nan"),
        "mean_repairs": statistics.fmean([t["repairs"] for t in valid]) if valid else float("nan"),
        "recovery_rate": len(recovered) / len(failing_first) if failing_first else float("nan"),
        "tokens_per_solved_task": tokens / len(solved) if solved else float("nan"),
        "latency_per_task_s": latency / len(tasks) if tasks else float("nan"),
        "lesson_citation_rate": cite_hits / cite_total if cite_total else float("nan"),
        "end_reasons": reasons,
        "generations": gens,
    }


def _fmt(x: float) -> str:
    return "-" if x != x else f"{x:.3f}"  # NaN check


def _plot(
    summary: list[dict], training: list[dict], crossplays: dict[str, dict], out_dir: Path
) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    figs = []
    for role, ylabel in (("coder", "held-out pass@1"), ("tester", "mutation kill rate")):
        fig, ax = plt.subplots(figsize=(6, 4))
        for cond in sorted({s["condition"] for s in summary}):
            pts = sorted(
                (s for s in summary if s["condition"] == cond and s["role"] == role),
                key=lambda s: s["generation"],
            )
            if not pts:
                continue
            x = [p["generation"] for p in pts]
            y = [p["mean"] for p in pts]
            err = [[p["mean"] - p["ci_low"] for p in pts], [p["ci_high"] - p["mean"] for p in pts]]
            ax.errorbar(x, y, yerr=err, marker="o", capsize=3, label=f"condition {cond}")
        ax.set_xlabel("generation (memory snapshot)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
        ax.legend()
        name = f"heldout_{role}.png"
        fig.tight_layout()
        fig.savefig(out_dir / name, dpi=150)
        plt.close(fig)
        figs.append(name)

    fig, ax = plt.subplots(figsize=(6, 4))
    for t in training:
        g = [r["generation"] for r in t["generations"]]
        ax.plot(
            g, [r["mean_difficulty"] for r in t["generations"]], marker=".", label=f"{t['run']}"
        )
    ax.set_xlabel("generation")
    ax.set_ylabel("mean task difficulty (training)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "training_difficulty.png", dpi=150)
    plt.close(fig)
    figs.append("training_difficulty.png")

    for run, cp in crossplays.items():
        m = [
            [float("nan") if v is None else v for v in row] for row in cp["coder_rows_tester_cols"]
        ]
        fig, ax = plt.subplots(figsize=(4.5, 4))
        im = ax.imshow(m, vmin=0, vmax=1, cmap="viridis", origin="lower")
        gens = cp["generations"]
        ax.set_xticks(range(len(gens)), [str(g) for g in gens])
        ax.set_yticks(range(len(gens)), [str(g) for g in gens])
        ax.set_xlabel("Tester generation")
        ax.set_ylabel("Coder generation")
        ax.set_title("Coder pass rate vs Tester")
        fig.colorbar(im, ax=ax)
        name = f"crossplay_{run}.png"
        fig.tight_layout()
        fig.savefig(out_dir / name, dpi=150)
        plt.close(fig)
        figs.append(name)
    return figs


def build_report(run_dirs: list[Path], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(run_dirs)
    summary = summarise(rows)
    training = [training_metrics(d) for d in run_dirs if (d / "run.db").exists()]
    crossplays = {}
    for d in run_dirs:
        f = d / "eval" / "crossplay.json"
        if f.exists():
            crossplays[d.name] = json.loads(f.read_text(encoding="utf-8"))
    models = fit_models(rows)
    figs = _plot(summary, training, crossplays, out_dir)

    lines = ["# Capybara Lab results", ""]
    lines += ["## Held-out evaluation (mean, 95% cluster-bootstrap CI over problems)", ""]
    lines += [
        "| Condition | Role | Generation | Mean | CI low | CI high | n |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in summary:
        lines.append(
            f"| {s['condition']} | {s['role']} | {s['generation']} | {_fmt(s['mean'])} | {_fmt(s['ci_low'])} | {_fmt(s['ci_high'])} | {s['n']} |"
        )
    lines += ["", "## Training-time process metrics", ""]
    lines += [
        "| Run | Cond. | Tasks | Invalid task rate | Mean repairs | Recovery rate | Tokens / solved task | Latency / task (s) | Lesson citation rate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for t in training:
        lines.append(
            f"| {t['run']} | {t['condition']} | {t['tasks']} | {_fmt(t['invalid_task_rate'])} | {_fmt(t['mean_repairs'])} | "
            f"{_fmt(t['recovery_rate'])} | {_fmt(t['tokens_per_solved_task'])} | {_fmt(t['latency_per_task_s'])} | {_fmt(t['lesson_citation_rate'])} |"
        )
    div = [r for d in run_dirs if (d / "run.db").exists() for r in run_diversity(d)]
    if div:
        write_diversity([d for d in run_dirs if (d / "run.db").exists()], out_dir / "diversity.csv")
        lines += ["", "## Curriculum and memory diversity (first -> last generation)", ""]
        lines += [
            "| Run | Cond. | Task Vendi | Skill entropy (bits) | Top-skill share | Lesson near-dup | Memory size |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for run in dict.fromkeys(r["run"] for r in div):
            rs = [r for r in div if r["run"] == run]
            a, b = rs[0], rs[-1]
            lines.append(
                f"| {run} | {a['condition']} | {_fmt(a['task_vendi'])} -> {_fmt(b['task_vendi'])} | "
                f"{_fmt(a['skill_entropy'])} -> {_fmt(b['skill_entropy'])} | "
                f"{_fmt(a['top_skill_share'])} -> {_fmt(b['top_skill_share'])} | "
                f"{_fmt(a['lesson_near_dup'])} -> {_fmt(b['lesson_near_dup'])} | "
                f"{a['memory_size']} -> {b['memory_size']} |"
            )
        lines += ["", "Per-generation values: `diversity.csv`."]
    lines += ["", "Task end reasons:", ""]
    for t in training:
        lines.append(
            f"- {t['run']}: " + ", ".join(f"{k} {v}" for k, v in sorted(t["end_reasons"].items()))
        )
    for name, cp in crossplays.items():
        lines += [
            "",
            f"## Cross-play: {name}",
            "",
            "Rows: Coder generation. Columns: Tester generation. Cells: Coder pass rate on that Tester's valid inputs.",
            "",
        ]
        gens = cp["generations"]
        lines.append("| Coder \\ Tester | " + " | ".join(str(g) for g in gens) + " |")
        lines.append("| --- " * (len(gens) + 1) + "|")
        for g, row in zip(gens, cp["coder_rows_tester_cols"], strict=True):
            lines.append(
                f"| {g} | " + " | ".join("-" if v is None else f"{v:.2f}" for v in row) + " |"
            )
    lines += ["", "## Mixed models", ""]
    for k, v in models.items():
        lines += [f"### {k}", "", "```", v, "```", ""]
    if figs:
        lines += ["## Figures", ""] + [f"![{f}]({f})" for f in figs]
    path = out_dir / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps({"heldout": summary, "training": training}, indent=2, default=str),
        encoding="utf-8",
    )
    return path
