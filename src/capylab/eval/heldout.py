"""Held-out problems (never shown to either agent during co-evolution).

Sources:
* ``smoke``            - 8 bundled problems for CI and the demo (not for results)
* ``humaneval+``       - HumanEval+ via the ``evalplus`` package (pip install capylab[heldout])
* ``mbpp+``            - MBPP+ via ``evalplus``
* ``jsonl:<path>``     - any local JSONL file with the fields of ``HeldoutProblem``

Each problem carries a canonical solution and a list of inputs; expected
outputs are always computed by running the canonical solution in the sandbox,
exactly like training-time tests are computed from the Tester's reference.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class HeldoutProblem(BaseModel):
    task_id: str
    entry_point: str
    prompt: str  # signature + docstring shown to the agent
    canonical_solution: str  # a complete function definition
    inputs: list[list[Any]]
    skill: str = "general"


def _from_evalplus(name: str, max_inputs: int | None) -> list[HeldoutProblem]:
    try:
        from evalplus.data import get_human_eval_plus, get_mbpp_plus
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "install the optional dependency: pip install 'capylab[heldout]'"
        ) from exc
    data = get_human_eval_plus() if name == "humaneval+" else get_mbpp_plus()
    out = []
    for task_id, p in data.items():
        inputs = list(p.get("base_input", [])) + list(p.get("plus_input", []))
        rng = random.Random(task_id)
        if max_inputs is not None and len(inputs) > max_inputs:
            inputs = rng.sample(inputs, max_inputs)
        out.append(
            HeldoutProblem(
                task_id=task_id,
                entry_point=p["entry_point"],
                prompt=p["prompt"],
                canonical_solution=p["prompt"] + p["canonical_solution"],
                inputs=[list(x) for x in inputs],
            )
        )
    return out


def load_heldout(
    source: str, *, limit: int | None = None, seed: int | None = 0, max_inputs: int | None = 30
) -> list[HeldoutProblem]:
    if source == "smoke":
        from capylab.eval.smoke_set import SMOKE_PROBLEMS

        problems = list(SMOKE_PROBLEMS)
    elif source in ("humaneval+", "mbpp+"):
        problems = _from_evalplus(source, max_inputs)
    elif source.startswith("jsonl:"):
        path = Path(source.split(":", 1)[1])
        problems = [
            HeldoutProblem.model_validate(json.loads(line))
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        raise ValueError(f"unknown held-out source {source!r}")
    if limit is not None and limit < len(problems):
        problems = sorted(random.Random(seed).sample(problems, limit), key=lambda p: p.task_id)
    return problems
