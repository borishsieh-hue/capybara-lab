"""LiveCodeBench problems as held-out tasks (``source: livecodebench:<dir>:<start>:<end>``).

Reads the ``test*.jsonl`` files of the ``livecodebench/code_generation_lite`` dataset from a
local directory (``scripts/fetch_livecodebench.py`` downloads them) and keeps the problems
whose contest date falls in ``[start, end]`` (ISO dates, inclusive).

Both LiveCodeBench formats become function-call tasks, so the rest of the pipeline is
unchanged:

* **Standard input** (AtCoder, Codeforces): ``def solve(stdin: str) -> str``. The whole
  input is one string and the function returns what the program would print. Outputs are
  compared as printed text (``capylab.eval.text_output``).
* **Function call** (LeetCode): the ``Solution`` method becomes a top-level function with the
  same name and parameters. Outputs are compared as values. Problems whose signature uses
  ``ListNode`` or ``TreeNode`` are skipped.

There is no canonical solution: hidden expected outputs come from the dataset's public and
private tests. The public tests (the worked examples in the statement) also serve as the
Tester's reference check.
"""

from __future__ import annotations

import ast
import base64
import io
import json
import pickle
import zlib
from datetime import date
from pathlib import Path
from typing import Any

from capylab.eval.heldout import HeldoutProblem
from capylab.eval.text_output import normalize_text

STDIN_ENTRY = "solve"
UNSUPPORTED_TYPES = ("ListNode", "TreeNode", "Node")
STDIN_NOTE = (
    "The whole standard input is passed as the string `stdin`. Return exactly what the program "
    "should print, as one string (lines separated by newlines)."
)


class _StringsOnly(pickle.Unpickler):
    """The private tests are a pickled JSON string: refuse anything that would import code."""

    def find_class(self, module: str, name: str):  # pragma: no cover - only on hostile data
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def decode_tests(field: str) -> list[dict]:
    """Public tests are JSON; private tests are JSON, or base64(zlib(pickle(JSON string)))."""
    if not field:
        return []
    try:
        return json.loads(field)
    except json.JSONDecodeError:
        raw = zlib.decompress(base64.b64decode(field.encode("utf-8")))
        text = _StringsOnly(io.BytesIO(raw)).load()
        if not isinstance(text, str):
            raise ValueError("private tests did not decode to a JSON string") from None
        return json.loads(text)


def _docstring(text: str, extra: str = "") -> str:
    body = text.strip().replace('"""', "'''")
    if extra:
        body += "\n\n" + extra
    return 'r"""\n' + body + '\n"""'


def _indent(text: str, spaces: int = 4) -> str:
    pad = " " * spaces
    return "\n".join(pad + line if line.strip() else line for line in text.splitlines())


def _method(starter: str) -> ast.FunctionDef | None:
    try:
        tree = ast.parse(starter.rstrip() + "\n        pass\n")
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "Solution":
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    return item
    return None


def _function_prompt(name: str, method: ast.FunctionDef, content: str) -> str:
    args = method.args.args[1:]  # drop self
    params = ", ".join(ast.unparse(a) for a in args)
    ret = f" -> {ast.unparse(method.returns)}" if method.returns is not None else ""
    header = "from typing import *\n\n"
    return f"{header}def {name}({params}){ret}:\n{_indent(_docstring(content))}\n"


def _stdin_prompt(content: str) -> str:
    return f"def {STDIN_ENTRY}(stdin: str) -> str:\n{_indent(_docstring(content, STDIN_NOTE))}\n"


def _parse_args(text: str) -> list[Any]:
    return [json.loads(line) for line in text.split("\n") if line.strip()]


def convert(record: dict) -> HeldoutProblem | None:
    """One dataset record to a held-out problem, or None if the format is unsupported."""
    public = decode_tests(record.get("public_test_cases", ""))
    private = decode_tests(record.get("private_test_cases", ""))
    tests = public + private
    if not tests:
        return None
    kind = tests[0].get("testtype", "stdin")
    title = record.get("question_title", "")
    content = (f"{title}\n\n" if title else "") + record.get("question_content", "")
    task_id = f"{record.get('platform', 'lcb')}/{record.get('question_id', '')}"
    meta = dict(
        contest_date=str(record.get("contest_date", ""))[:10],
        difficulty=record.get("difficulty"),
        interface="stdin" if kind == "stdin" else "functional",
    )
    if kind == "stdin":
        inputs = [[t["input"]] for t in tests]
        expected = [normalize_text(t["output"]) for t in tests]
        examples = [
            f"assert _capylab_text_eq({STDIN_ENTRY}({t['input']!r}), {t['output']!r})"
            for t in public
        ]
        return HeldoutProblem(
            task_id=task_id,
            entry_point=STDIN_ENTRY,
            prompt=_stdin_prompt(content),
            canonical_solution="",
            inputs=inputs,
            expected=expected,
            output_kind="text",
            examples=examples,
            **meta,
        )
    starter = record.get("starter_code", "") or ""
    if any(t in starter for t in UNSUPPORTED_TYPES):
        return None
    method = _method(starter)
    try:
        name = json.loads(record.get("metadata") or "{}").get("func_name") or (
            method.name if method else None
        )
    except json.JSONDecodeError:
        name = method.name if method else None
    if method is None or not name:
        return None
    try:
        inputs = [_parse_args(t["input"]) for t in tests]
        expected = [json.loads(t["output"]) for t in tests]
    except (json.JSONDecodeError, KeyError):
        return None
    if any(len(a) != len(method.args.args) - 1 for a in inputs):
        return None
    examples = [
        f"assert _capylab_same({name}(*{args!r}), {out!r})"
        for args, out in zip(inputs[: len(public)], expected[: len(public)], strict=True)
    ]
    return HeldoutProblem(
        task_id=task_id,
        entry_point=name,
        prompt=_function_prompt(name, method, content),
        canonical_solution="",
        inputs=inputs,
        expected=expected,
        output_kind="value",
        examples=examples,
        **meta,
    )


def parse_source(source: str) -> tuple[Path, date, date]:
    """``livecodebench:<dir>:<start>:<end>`` with ISO dates."""
    try:
        _, rest = source.split(":", 1)
        directory, start, end = rest.rsplit(":", 2)
        return Path(directory), date.fromisoformat(start), date.fromisoformat(end)
    except ValueError as exc:
        raise ValueError(
            "use livecodebench:<dir>:<start>:<end>, e.g. livecodebench:data/lcb:2025-02-01:2025-04-30"
        ) from exc


def load_livecodebench(source: str) -> tuple[list[HeldoutProblem], dict[str, int]]:
    """Problems in the date window, sorted by contest date, and counts of what was skipped."""
    directory, start, end = parse_source(source)
    files = sorted(directory.glob("test*.jsonl"))
    if not files:
        raise FileNotFoundError(
            f"no test*.jsonl in {directory}: run scripts/fetch_livecodebench.py first"
        )
    problems: dict[str, HeldoutProblem] = {}
    counts = {"in_window": 0, "unsupported": 0}
    for path in files:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                day = str(record.get("contest_date", ""))[:10]
                try:
                    when = date.fromisoformat(day)
                except ValueError:
                    continue
                if not start <= when <= end:
                    continue
                counts["in_window"] += 1
                problem = convert(record)
                if problem is None:
                    counts["unsupported"] += 1
                    continue
                problems[problem.task_id] = problem
    ordered = sorted(problems.values(), key=lambda p: (p.contest_date or "", p.task_id))
    return ordered, counts
