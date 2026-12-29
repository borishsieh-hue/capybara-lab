"""Comparing printed output, as for standard-input tasks (LiveCodeBench, AtCoder, Codeforces).

Output is compared line by line, ignoring surrounding whitespace and blank trailing lines;
numeric tokens are compared as numbers (integers exactly, floats with a small tolerance).
The same source runs in the host and, inside worked-example checks, in the sandbox.
"""

from __future__ import annotations

TEXT_HELPERS = r"""
import math as _capylab_math


def _capylab_norm(value):
    text = value if isinstance(value, str) else str(value)
    lines = []
    for line in text.strip().splitlines():
        tokens = []
        for tok in line.split():
            try:
                tokens.append(int(tok))
                continue
            except ValueError:
                pass
            try:
                number = float(tok)
                tokens.append(number if _capylab_math.isfinite(number) else tok)
            except ValueError:
                tokens.append(tok)
        lines.append(tokens)
    return lines


def _capylab_tok_eq(a, b):
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        try:
            return _capylab_math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)
        except OverflowError:
            return False
    return a == b


def _capylab_text_eq(got, want):
    a, b = _capylab_norm(got), _capylab_norm(want)
    return len(a) == len(b) and all(
        len(x) == len(y) and all(_capylab_tok_eq(s, t) for s, t in zip(x, y))
        for x, y in zip(a, b)
    )
"""

_ns: dict = {}
exec(TEXT_HELPERS, _ns)  # one source of truth for host and sandbox
normalize_text = _ns["_capylab_norm"]
text_equal = _ns["_capylab_text_eq"]
