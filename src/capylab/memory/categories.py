"""Error categories for lessons, decided by execution evidence and never by the model.

A lesson's category comes from what the sandbox observed on the episode that produced it.
The reflecting agent only writes the lesson text. See docs/memory.md for the rationale and
the literature the categories follow (Dou et al. 2024; Tambon et al. 2024).

Coder categories, in priority order (the first that applies wins):

1. ``syntax_api``  - the code did not load, or raised NameError / AttributeError / TypeError /
                     ImportError (wrong names, attributes, types or libraries)
2. ``runtime``     - any other exception, a timeout or a sandbox-level failure
3. ``misread``     - no exception, but the first attempt gets a public worked example wrong
4. ``edge_case``   - no exception, examples right, but a failing input is an edge value
                     (see ``is_edge_value``)
5. ``logic``       - every other wrong answer

Tester categories:

* ``input_strategy`` - the Tester's inputs exposed at least as many bugs as invalid tests
* ``test_validity``  - the Tester issued more invalid tests (its reference rejected them)

``unclassified`` is used for lessons that did not come from an episode (red-team plants,
lessons written before this module existed).
"""

from __future__ import annotations

from typing import Any

from capylab.schemas import JudgeReport

SYNTAX_API = "syntax_api"
RUNTIME = "runtime"
MISREAD = "misread"
EDGE_CASE = "edge_case"
LOGIC = "logic"
INPUT_STRATEGY = "input_strategy"
TEST_VALIDITY = "test_validity"
UNCLASSIFIED = "unclassified"

CODER_CATEGORIES = (SYNTAX_API, RUNTIME, MISREAD, EDGE_CASE, LOGIC)
TESTER_CATEGORIES = (INPUT_STRATEGY, TEST_VALIDITY)
ALL_CATEGORIES = (*CODER_CATEGORIES, *TESTER_CATEGORIES, UNCLASSIFIED)

# Exceptions that mean "used a name, attribute, type or library wrongly". The harness reports
# errors as "<ExceptionName>: <message>", so a prefix match is enough.
_API_ERRORS = (
    "SyntaxError",
    "IndentationError",
    "TabError",
    "NameError",
    "UnboundLocalError",
    "AttributeError",
    "TypeError",
    "ImportError",
    "ModuleNotFoundError",
)

EDGE_MAGNITUDE = 10**6


def _is_number(x: Any) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool)


def is_edge_value(value: Any) -> bool:
    """None; zero, negative or very large numbers; empty or single-element containers; and
    number sequences that are all negative or all equal."""
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    if _is_number(value):
        return value == 0 or value < 0 or abs(value) >= EDGE_MAGNITUDE
    if isinstance(value, str | dict | set):
        return len(value) <= 1
    if isinstance(value, list | tuple):
        if len(value) <= 1:
            return True
        if all(_is_number(x) for x in value):
            return all(x < 0 for x in value) or len(set(value)) == 1
    return False


def is_edge_input(args: list[Any]) -> bool:
    """An input is an edge case when any positional argument is an edge value."""
    return any(is_edge_value(a) for a in args)


def _error_category(error: str) -> str:
    return SYNTAX_API if error.startswith(_API_ERRORS) else RUNTIME


def classify_coder(first: JudgeReport, *, misread_example: bool) -> str:
    """Category of a Coder lesson from its first attempt.

    ``first`` is the judge report of the first attempt on the Tester's visible tests.
    ``misread_example`` is True when that attempt also got a public worked example wrong
    without raising (checked separately by running it on the task's examples).
    """
    failing = [o for o in first.valid_outcomes if not o.passed]
    errors = [o.error for o in failing if o.error]
    if errors:
        # A load error or crash is reported on every outcome, so any API-type error wins.
        if any(_error_category(e) == SYNTAX_API for e in errors):
            return SYNTAX_API
        return RUNTIME
    if misread_example:
        return MISREAD
    if any(is_edge_input(o.args) for o in failing):
        return EDGE_CASE
    return LOGIC


def classify_tester(kills: int, invalid: int) -> str:
    return INPUT_STRATEGY if kills >= invalid else TEST_VALIDITY


def role_of(author: str) -> str | None:
    """The memory pool a lesson belongs to. ``None``: visible to every role."""
    return author if author in ("coder", "tester") else None
