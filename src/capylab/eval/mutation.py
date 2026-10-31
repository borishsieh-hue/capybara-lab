"""AST mutation of canonical solutions, for measuring Tester strength.

A Tester improves if its tests catch more known-buggy programs. We make those
programs by applying ONE small change to a correct solution (a "mutant") and
keep only mutants that the benchmark's own inputs prove are wrong (so we never
count an equivalent mutant as a missed bug).
"""

from __future__ import annotations

import ast
import copy
import random
from collections.abc import Iterator
from dataclasses import dataclass

_CMP_SWAP = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
}
_BIN_SWAP = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.FloorDiv,
    ast.Div: ast.FloorDiv,
    ast.FloorDiv: ast.Div,
    ast.Mod: ast.FloorDiv,
}
_BOOL_SWAP = {ast.And: ast.Or, ast.Or: ast.And}


@dataclass(frozen=True)
class Mutant:
    mutant_id: str
    operator: str
    line: int
    code: str


def _sites(tree: ast.AST) -> Iterator[tuple[str, int]]:
    """Yield (operator, ordinal) for every mutable site, in a stable walk order."""
    for i, node in enumerate(ast.walk(tree)):
        if isinstance(node, ast.Compare) and type(node.ops[0]) in _CMP_SWAP:
            yield "compare", i
        elif isinstance(node, ast.BinOp) and type(node.op) in _BIN_SWAP:
            yield "arith", i
        elif isinstance(node, ast.BoolOp) and type(node.op) in _BOOL_SWAP:
            yield "bool", i
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            yield "drop_not", i
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
        ):
            yield "const", i
        elif isinstance(node, ast.Return) and node.value is not None:
            yield "return_none", i


def _apply(tree: ast.AST, op: str, ordinal: int) -> ast.AST:
    tree = copy.deepcopy(tree)
    target = list(ast.walk(tree))[ordinal]
    if op == "compare":
        target.ops[0] = _CMP_SWAP[type(target.ops[0])]()
    elif op == "arith":
        target.op = _BIN_SWAP[type(target.op)]()
    elif op == "bool":
        target.op = _BOOL_SWAP[type(target.op)]()
    elif op == "const":
        target.value = target.value + 1
    elif op == "return_none":
        target.value = ast.Constant(value=None)
    elif op == "drop_not":
        # replace `not x` by `x` inside its parent
        for parent in ast.walk(tree):
            for field, value in ast.iter_fields(parent):
                if value is target:
                    setattr(parent, field, target.operand)
                elif isinstance(value, list) and target in value:
                    value[value.index(target)] = target.operand
    return ast.fix_missing_locations(tree)


def generate_mutants(source: str, *, max_mutants: int, seed: int) -> list[Mutant]:
    tree = ast.parse(source)
    sites = list(_sites(tree))
    random.Random(seed).shuffle(sites)
    out: list[Mutant] = []
    seen = {ast.unparse(tree)}
    for op, ordinal in sites:
        try:
            code = ast.unparse(_apply(tree, op, ordinal))
        except Exception:
            continue
        if code in seen:
            continue
        seen.add(code)
        line = getattr(list(ast.walk(tree))[ordinal], "lineno", 0)
        out.append(Mutant(f"m{len(out)}", op, line, code + "\n"))
        if len(out) >= max_mutants:
            break
    return out
