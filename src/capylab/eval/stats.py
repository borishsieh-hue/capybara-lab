"""Statistics over held-out evaluation rows from many runs.

* cluster bootstrap CIs (resampling problems) per condition x generation
* Coder:  Bayesian logistic mixed model  passed ~ generation * condition + (1 | problem)
* Tester: linear mixed model             kill_rate ~ generation * condition + (1 | problem)

The question "did they improve?" is answered by the generation slope (and its
interaction with condition), never by training-time scores.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_rows(run_dirs: list[Path]) -> list[dict]:
    rows = []
    for d in run_dirs:
        f = Path(d) / "eval" / "heldout.jsonl"
        if f.exists():
            rows += [
                json.loads(line)
                for line in f.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
    return rows


def bootstrap_ci(
    values_by_problem: dict[str, list[float]], n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and 95% CI, resampling problems (each problem's values stay together)."""
    keys = list(values_by_problem)
    if not keys:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    flat = [v for k in keys for v in values_by_problem[k]]
    mean = float(np.mean(flat))
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        sample = [v for i in pick for v in values_by_problem[keys[i]]]
        boots.append(np.mean(sample))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, float(lo), float(hi)


def summarise(rows: list[dict]) -> list[dict]:
    """One row per (condition, role, generation) with mean and CI."""
    groups: dict[tuple, dict[str, list[float]]] = {}
    for r in rows:
        value = r.get("passed") if r["role"] == "coder" else r.get("kill_rate")
        if value is None or (isinstance(value, float) and np.isnan(value)):
            continue
        key = (r["condition"], r["role"], r["generation"])
        groups.setdefault(key, {}).setdefault(r["problem"], []).append(float(value))
    out = []
    for (cond, role, gen), by_problem in sorted(groups.items()):
        mean, lo, hi = bootstrap_ci(by_problem)
        out.append(
            {
                "condition": cond,
                "role": role,
                "generation": gen,
                "mean": mean,
                "ci_low": lo,
                "ci_high": hi,
                "n": sum(len(v) for v in by_problem.values()),
            }
        )
    return out


def fit_models(rows: list[dict]) -> dict[str, str]:
    """Fit the mixed models; returns printable summaries (or the reason they were skipped)."""
    try:
        import pandas as pd
        import statsmodels.formula.api as smf
        from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    except ImportError:
        return {"note": "install capylab[analysis] for mixed models"}
    out: dict[str, str] = {}
    df = pd.DataFrame(rows)
    if df.empty:
        return {"note": "no evaluation rows"}
    multi = df["condition"].nunique() > 1
    rhs = "generation * C(condition)" if multi else "generation"

    coder = df[df["role"] == "coder"].dropna(subset=["passed"])
    if coder["passed"].nunique() > 1 and coder["problem"].nunique() > 1:
        try:
            model = BinomialBayesMixedGLM.from_formula(
                f"passed ~ {rhs}", {"problem": "0 + C(problem)"}, coder
            )
            out["coder_logistic_mixed"] = str(model.fit_vb().summary())
        except Exception as exc:  # pragma: no cover - numerical failures are data-dependent
            out["coder_logistic_mixed"] = f"model failed: {exc}"
    else:
        out["coder_logistic_mixed"] = "skipped: outcome or problems do not vary"

    tester = df[df["role"] == "tester"].dropna(subset=["kill_rate"])
    if tester["kill_rate"].nunique() > 1 and tester["problem"].nunique() > 1:
        try:
            out["tester_linear_mixed"] = str(
                smf.mixedlm(f"kill_rate ~ {rhs}", tester, groups=tester["problem"]).fit().summary()
            )
        except Exception as exc:  # pragma: no cover
            out["tester_linear_mixed"] = f"model failed: {exc}"
    else:
        out["tester_linear_mixed"] = "skipped: outcome or problems do not vary"
    return out
