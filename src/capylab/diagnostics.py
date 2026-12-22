"""Why a test input or a task was rejected, in a few stable categories.

Only used for logging and metrics. Nothing here changes what the agents see.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

_EXC = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Exit|Interrupt))\b")


def classify_error(error: str | None) -> str:
    """Map a sandbox error string to a short category.

    ``"timeout"`` and ``"RecursionError"`` come straight from the harness; other per-call
    errors look like ``"ValueError: invalid literal ..."``.
    """
    if not error:
        return "unknown"
    text = error.strip()
    if text == "timeout" or "timeout" in text.lower():
        return "timeout"
    match = _EXC.match(text)
    if match:
        return match.group(1)
    if text.startswith("reference: "):
        return classify_error(text[len("reference: ") :])
    return "other"


def reason_counts(errors: Iterable[str | None]) -> dict[str, int]:
    return dict(Counter(classify_error(e) for e in errors))


def reference_error_kinds(errors: Iterable[str]) -> dict[str, int]:
    """Categories for ``judge.check_reference`` messages.

    ``mismatch``: the reference returned a different value from the example.
    ``raised:<Type>``: the reference raised on an example.
    ``failed_to_run``: the reference did not load or the sandbox failed.
    """
    kinds: Counter[str] = Counter()
    for e in errors:
        if e.startswith("reference solution failed to run"):
            kinds["failed_to_run"] += 1
        elif e.startswith("reference raised on example"):
            kinds[f"raised:{classify_error(e.split(': ', 1)[-1])}"] += 1
        elif " but the example expects " in e:
            kinds["mismatch"] += 1
        else:
            kinds["other"] += 1
    return dict(kinds)
