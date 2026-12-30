"""Worked-example memory: solved earlier problems with their code, instead of one-line lessons.

Lessons of one or two sentences carry little a model does not already know. This memory keeps
each earlier problem the memory-building judge counted as solved, with the Coder's code, and
shows the Coder the most similar ones on a new problem ("here is how a related problem was
solved"). The Tester sees nothing from it.

``build_examples`` reads a ``capylab stream`` run: the rows judged solved, the Coder's first
solution (from ``stream.json`` when recorded, otherwise from ``trace.jsonl``), and the problem
statements from the run's source. It writes ``examples.json``. ``ExampleMemory`` has the same
interface as ``FrozenMemory`` so the paired run can use either (``memory.kind: examples``).
Whether a stored solution was really right (hidden tests) is recorded for analysis only.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from capylab.eval.heldout import load_heldout
from capylab.llm.base import LLMClient, LLMError
from capylab.llm.structured import extract_json
from capylab.memory.query import parse_query, query_messages
from capylab.memory.retrieval import Embedder, make_embedder

EXAMPLES_HEADER = (
    "Solved earlier problems that may use related techniques (reference only: the new problem "
    "is different, so reuse ideas, not code that does not fit)"
)


class Example(BaseModel):
    id: str
    task: str
    statement: str
    summary: str = ""
    code: str
    judged_by: str | None = None
    hidden_pass: bool | None = None  # analysis only, never shown


def _code_from_reply(body: Any) -> str:
    """The "code" field of a Coder reply, from a raw API body or {"content": ...}."""
    text = ""
    if isinstance(body, dict):
        if "content" in body and isinstance(body["content"], str):
            text = body["content"]
        else:
            try:
                text = body["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError):
                text = ""
    try:
        obj = extract_json(text)
    except (ValueError, RecursionError):
        return ""
    code = obj.get("code") if isinstance(obj, dict) else None
    return code if isinstance(code, str) else ""


def first_coder_code(trace: Path) -> dict[str, str]:
    """task -> the Coder's first solution, read from a run's trace."""
    out: dict[str, str] = {}
    with trace.open(encoding="utf-8") as handle:
        for line in handle:
            if '"response"' not in line:
                continue
            event = json.loads(line)
            if event.get("node") != "response" or (event.get("call") or {}).get("role") not in (
                "initial",
                "coder",
            ):
                continue
            task = event.get("task")
            if task and task not in out:
                out[task] = _code_from_reply(event.get("body"))
    return out


def build_examples(
    run: Path,
    *,
    client: LLMClient | None = None,
    temperature: float = 0.7,
    max_tokens: int | None = None,
    seed: int | None = None,
) -> list[Example]:
    rows = json.loads((run / "stream.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    solved = [r for r in rows if r.get("status") == "complete" and r.get("judged") == "solved"]
    codes = {r["task"]: r["code"] for r in solved if r.get("code")}
    if len(codes) < len(solved):
        codes = {**first_coder_code(run / "trace.jsonl"), **codes}
    problems = {p.task_id: p for p in load_heldout(manifest["config"]["source"])}
    examples = []
    for r in solved:
        code, problem = codes.get(r["task"], ""), problems.get(r["task"])
        if not code or problem is None:
            continue
        summary = ""
        if client is not None:
            options: dict[str, Any] = dict(temperature=temperature, seed=seed)
            if max_tokens:
                options["max_tokens"] = max_tokens
            try:
                summary = (
                    parse_query(client.complete(query_messages(problem.prompt), **options).text)
                    or ""
                )
            except LLMError:
                summary = ""
        examples.append(
            Example(
                id=f"E{len(examples) + 1:04d}",
                task=r["task"],
                statement=problem.prompt,
                summary=summary,
                code=code,
                judged_by=r.get("judged_by"),
                hidden_pass=r.get("A"),
            )
        )
    return examples


def save_examples(out: Path, examples: list[Example], meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    data = dict(meta=meta, examples=[e.model_dump() for e in examples])
    (out / "examples.json").write_text(json.dumps(data, indent=1), encoding="utf-8")


def load_examples(run: str | Path) -> list[Example]:
    path = Path(run) / "examples.json"
    if not path.is_file():
        raise ValueError(f"no examples.json in {run}: run capylab build-examples first")
    return [Example(**e) for e in json.loads(path.read_text(encoding="utf-8"))["examples"]]


@dataclass
class ExampleMemory:
    """Worked examples shown to the Coder; same interface as FrozenMemory."""

    examples: list[Example]
    k: int = 2
    mode: str = "relevant"  # relevant | random | empty
    seed: int | None = None
    embedder: Embedder = field(default_factory=lambda: make_embedder("hashing"))
    query: str = "summary"
    statement_chars: int = 1500
    code_chars: int = 3000
    tester_reads: bool = False  # the Tester never sees solutions
    pools: str = "by_role"
    rerank: str = "none"
    candidates: int = 10
    header: str = EXAMPLES_HEADER

    @property
    def lessons(self) -> list[Example]:  # memory size, as for FrozenMemory
        return self.examples

    @classmethod
    def from_config(cls, cfg: Any, seed: int | None) -> ExampleMemory:
        return cls(
            examples=load_examples(cfg.run),
            k=cfg.k,
            mode=cfg.mode if cfg.mode in ("relevant", "random", "empty") else "relevant",
            seed=seed,
            embedder=make_embedder(cfg.embedder),
            query=cfg.query,
        )

    def _key(self, e: Example) -> str:
        return e.summary or e.statement[: self.statement_chars]

    def for_roles(self, task_id: str, query: str) -> dict[str, list[Example]]:
        pool = [e for e in self.examples if e.task != task_id]
        if self.mode == "empty" or not pool:
            return {"coder": [], "tester": []}
        if self.mode == "random":
            picks = random.Random(f"{self.seed}-{task_id}").sample(pool, min(self.k, len(pool)))
            return {"coder": picks, "tester": []}
        vecs = self.embedder.embed([self._key(e) for e in pool])
        q = self.embedder.embed([query])[0]
        scores = vecs @ q
        order = sorted(range(len(pool)), key=lambda i: (-float(scores[i]), pool[i].id))
        return {"coder": [pool[i] for i in order[: self.k]], "tester": []}

    def render(self, examples: list[Example]) -> str:
        if not examples:
            return "(no solved examples available)"
        parts = []
        for e in examples:
            statement = e.statement[: self.statement_chars]
            if len(e.statement) > self.statement_chars:
                statement += " ..."
            code = e.code[: self.code_chars]
            parts.append(f"[{e.id}] Problem:\n{statement}\nSolution:\n{code}")
        return "\n\n".join(parts)

    def fingerprint(self) -> dict:
        digest = hashlib.sha256()
        for e in self.examples:
            digest.update(f"{e.id}\t{e.task}\t{e.code}\n".encode())
        return dict(
            kind="examples",
            examples=len(self.examples),
            sha256=digest.hexdigest(),
            mode=self.mode,
            k=self.k,
            query=self.query,
        )
