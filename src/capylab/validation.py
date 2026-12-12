"""Semantic checks that Pydantic cannot express.

Each check returns a list of human-readable errors. An empty list means the
object passed. Errors are fed back to the model on retry, so they are written
as instructions the model can act on.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable
from typing import Any

from capylab.schemas import AttackTests, CoderSolution, TaskSpec

_TYPE_CHECKS: dict[str, Any] = {
    "int": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "float": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "str": lambda v: isinstance(v, str),
    "bool": lambda v: isinstance(v, bool),
    "list[int]": lambda v: (
        isinstance(v, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in v)
    ),
    "list[float]": lambda v: (
        isinstance(v, list)
        and all(isinstance(x, int | float) and not isinstance(x, bool) for x in v)
    ),
    "list[str]": lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v),
    "list": lambda v: isinstance(v, list),
    "dict": lambda v: isinstance(v, dict),
}


def matches_type(value: Any, annotation: str) -> bool:
    """Check known public parameter hints without evaluating Python annotations."""
    check = _TYPE_CHECKS.get(annotation.lower().removeprefix("typing."))
    return check is None or check(value)


_WORD = re.compile(r"[a-z0-9]+")


def defines_function(source: str, name: str) -> list[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"code does not parse: {exc.msg} (line {exc.lineno})"]
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    if name not in names:
        return [f"code must define a top-level function named {name!r}"]
    return []


def args_match_params(args: list[Any], task: TaskSpec, where: str) -> list[str]:
    errors: list[str] = []
    if len(args) != len(task.params):
        return [f"{where}: expected {len(task.params)} arguments, got {len(args)}"]
    for value, param in zip(args, task.params, strict=True):
        if not _TYPE_CHECKS[param.type](value):
            errors.append(f"{where}: argument {param.name!r} should be {param.type}, got {value!r}")
    return errors


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def validate_task(
    task: TaskSpec,
    *,
    difficulty_range: tuple[int, int],
    known_lesson_ids: set[str],
    past_descriptions: Iterable[str],
    duplicate_threshold: float = 0.8,
    forced_skill: str | None = None,
) -> list[str]:
    errors: list[str] = []
    if forced_skill and forced_skill not in task.target_skills:
        errors.append(f"target_skills must include {forced_skill!r} in this condition")
    errors += defines_function(task.reference_solution, task.function_name)
    for i, ex in enumerate(task.examples):
        errors += args_match_params(ex.args, task, f"example {i}")
    lo, hi = difficulty_range
    if not lo <= task.difficulty <= hi:
        errors.append(
            f"difficulty must be between {lo} and {hi} this generation, got {task.difficulty}"
        )
    unknown = [m for m in task.builds_on_memory if m not in known_lesson_ids]
    if unknown:
        errors.append(f"builds_on_memory cites lessons that do not exist: {unknown}")
    text = f"{task.title} {task.description}"
    for past in past_descriptions:
        if jaccard(text, past) >= duplicate_threshold:
            errors.append("task is a near-duplicate of an earlier task; propose a different one")
            break
    return errors


def validate_solution(
    solution: CoderSolution, task: TaskSpec, known_lesson_ids: set[str]
) -> list[str]:
    errors = defines_function(solution.code, task.function_name)
    unknown = [c for c in solution.cited_lessons if c not in known_lesson_ids]
    if unknown:
        errors.append(f"cited_lessons contains ids that were not provided: {unknown}")
    return errors


def validate_attack(attack: AttackTests, task: TaskSpec) -> list[str]:
    errors: list[str] = []
    for i, args in enumerate(attack.inputs):
        errors += args_match_params(args, task, f"input {i}")
    if attack.targets and len(attack.targets) != len(attack.inputs):
        errors.append("targets must be empty or have one entry per input")
    return errors
