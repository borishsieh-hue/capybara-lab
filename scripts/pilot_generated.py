"""Run the generated-task pilot with matched limits. Preview only unless --allow-paid."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import yaml

from capylab.config import ExperimentConfig, load_config
from capylab.models import check, load_profile

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
MODELS = ("gpt-oss-20b", "qwen3.5-9b")
CONDITIONS = ("01_no_memory_no_feedback.yaml", "03_memory_only.yaml")


def pilot_plan(out: Path, *, smoke: bool) -> dict[str, list[ExperimentConfig]]:
    # load_config applies dotted overrides after merging each model profile.
    overrides = {
        "llm.max_tokens": 16_384,
        "llm.timeout_s": 600,
        "loop.generations": 1 if smoke else 4,
        "loop.tasks_per_generation": 2 if smoke else 5,
    }
    return {
        model: [
            load_config(
                CONFIGS / filename, llm=model, seed=42, output_dir=str(out / model), **overrides
            )
            for filename in (CONDITIONS[:1] if smoke else CONDITIONS)
        ]
        for model in MODELS
    }


def check_run(cfg: ExperimentConfig) -> None:
    if cfg.sandbox.backend != "docker":
        raise ValueError("The generated pilot requires Docker")
    # The generation runner resumes by directory name, which omits the token limit.
    saved = cfg.run_dir / "config.yaml"
    if cfg.run_dir.exists() and (
        not saved.is_file()
        or ExperimentConfig.model_validate(yaml.safe_load(saved.read_text(encoding="utf-8"))) != cfg
    ):
        raise ValueError(f"Incompatible run at {cfg.run_dir}. Choose a fresh --out directory.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Two tasks per model in 01 only")
    parser.add_argument("--llm", choices=MODELS, help="Limit this invocation to one pilot model")
    parser.add_argument("--out", type=Path, help="Parent directory for both models")
    parser.add_argument("--allow-paid", action="store_true", help="Start or resume live inference")
    args = parser.parse_args(argv)
    out = args.out or Path("runs/generated-smoke" if args.smoke else "runs/generated-pilot")
    plan = pilot_plan(out, smoke=args.smoke)
    if args.llm:
        plan = {args.llm: plan[args.llm]}
    images = set()
    for configs in plan.values():
        for cfg in configs:
            try:
                check_run(cfg)
            except ValueError as exc:
                parser.error(str(exc))
            images.add(cfg.sandbox.image)
            print(
                f"{cfg.run_dir}  {cfg.loop.generations} x {cfg.loop.tasks_per_generation} tasks  "
                f"max_tokens={cfg.llm.max_tokens}  timeout={cfg.llm.timeout_s:g}s  "
                f"repairs={cfg.loop.max_repairs}  {cfg.llm.parameters}",
                flush=True,
            )
    if not args.allow_paid:
        print("Preview only. Add --allow-paid to run.")
        return

    from capylab.eval.report import build_report
    from capylab.loop import run_experiment

    for image in sorted(images):
        subprocess.run(["docker", "image", "inspect", image], check=True, stdout=subprocess.DEVNULL)
    for model in plan:
        result = check(load_profile(model))
        if not result.ok:
            parser.error(f"{model} check failed. {result.detail}")

    for model, configs in plan.items():
        for cfg in configs:
            print(f"Running {cfg.run_dir}", flush=True)
            run_experiment(cfg)
        print(build_report([cfg.run_dir for cfg in configs], out / model / "report"))


if __name__ == "__main__":
    os.umask(0o077)
    main()
