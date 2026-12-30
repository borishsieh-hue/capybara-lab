"""How good is lesson retrieval? (``capylab relevance-label`` and ``capylab retrieval-eval``)

Two steps, so every retrieval method is measured with the same labels:

1. ``label_relevance``: an LLM reads each test problem with the stored lessons (in chunks) and
   marks which lessons would concretely help on that problem. Paid, done once per memory and
   problem set; saved as JSON.
2. ``evaluate``: for a retrieval method (embedder, re-ranking, shared or per-role pools), which
   lessons each role is shown per problem, scored against the labels. Offline and free, so
   methods can be compared side by side (``compare``).

Measures, per role and for both roles together:

* ``coverage``: problems for which at least one relevant lesson exists in the role's pool
  (the best any retrieval could do; low coverage means memory lacks the content).
* ``hit_at_k``: problems for which at least one shown lesson is relevant.
* ``precision_at_k``: share of shown lessons that are relevant.
* ``recall_at_k``: share of the pool's relevant lessons that were shown (problems with any).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from capylab.agents.prompts import UNTRUSTED_RULE
from capylab.eval.frozen_memory import FrozenMemory
from capylab.eval.heldout import HeldoutProblem
from capylab.llm.base import LLMClient, LLMError, Message
from capylab.llm.structured import extract_json
from capylab.memory.retrieval import make_embedder
from capylab.schemas import Lesson

LABEL_RULE = (
    "Reply with only a JSON object of the form "
    '{"relevant": ["<lesson id>", ...]}. Use [] when none apply.'
)


def label_prompt(problem: HeldoutProblem, lessons: list[Lesson], limit: int = 3000) -> str:
    statement = problem.prompt if len(problem.prompt) <= limit else problem.prompt[:limit] + " ..."
    listed = "\n".join(f"[{x.id}] ({x.author}, {x.skill}) {x.text}" for x in lessons)
    return (
        "A programmer must solve the problem below, and a tester must write tests that expose "
        "bugs in solutions to it. Below are lessons from earlier problems.\n\n"
        "Mark a lesson relevant only if following it would concretely help with THIS problem: "
        "its input format, the algorithm or data structure it needs, its edge cases, or the "
        "kind of tests that would break a wrong solution to it. Generic advice that fits any "
        "problem (read carefully, test edge cases) is not relevant.\n\n"
        f"<problem>\n{statement}\n</problem>\n\n<lessons>\n{listed}\n</lessons>"
    )


def label_relevance(
    problems: list[HeldoutProblem],
    lessons: list[Lesson],
    client: LLMClient,
    *,
    chunk: int = 40,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    seed: int | None = None,
    progress: Any = None,
) -> dict[str, dict[str, bool]]:
    """``labels[task_id][lesson_id]`` is True if the LLM marked the lesson relevant."""
    labels: dict[str, dict[str, bool]] = {}
    known = {x.id for x in lessons}
    for n, problem in enumerate(problems, start=1):
        marks = {x.id: False for x in lessons}
        for start in range(0, len(lessons), chunk):
            part = lessons[start : start + chunk]
            messages = [
                Message("system", f"{UNTRUSTED_RULE} {LABEL_RULE}"),
                Message("user", label_prompt(problem, part)),
            ]
            options: dict[str, Any] = dict(temperature=temperature, seed=seed)
            if max_tokens:
                options["max_tokens"] = max_tokens
            try:
                reply = client.complete(messages, **options)
                ids = extract_json(reply.text).get("relevant", [])
            except (LLMError, ValueError, AttributeError, RecursionError):
                ids = []  # unreadable reply: nothing marked for this chunk
            for i in ids if isinstance(ids, list) else []:
                if isinstance(i, str) and i in known and any(x.id == i for x in part):
                    marks[i] = True
        labels[problem.task_id] = marks
        if progress:
            progress(n, len(problems))
    return labels


@dataclass(frozen=True)
class Method:
    name: str
    embedder: str = "hashing"
    rerank: str = "none"
    candidates: int = 10
    pools: str = "shared"


STANDARD = [
    Method("word match (hashing)", "hashing"),
    Method("meaning (MiniLM)", "sentence-transformers:all-MiniLM-L6-v2"),
    Method("MiniLM top 10, BM25 re-rank", "sentence-transformers:all-MiniLM-L6-v2", "bm25"),
    Method("MiniLM top 10, fused re-rank", "sentence-transformers:all-MiniLM-L6-v2", "rrf"),
    Method("word match, per-role pools", "hashing", pools="by_role"),
    Method("MiniLM, per-role pools", "sentence-transformers:all-MiniLM-L6-v2", pools="by_role"),
    Method(
        "MiniLM + fused re-rank, per-role pools",
        "sentence-transformers:all-MiniLM-L6-v2",
        "rrf",
        pools="by_role",
    ),
]


def evaluate(
    problems: list[HeldoutProblem],
    lessons: list[Lesson],
    labels: dict[str, dict[str, bool]],
    method: Method,
    *,
    k: int = 4,
    seed: int | None = None,
    embedders: dict[str, Any] | None = None,
) -> dict:
    cache = embedders if embedders is not None else {}
    if method.embedder not in cache:
        cache[method.embedder] = make_embedder(method.embedder)
    memory = FrozenMemory(
        lessons=lessons,
        k=k,
        seed=seed,
        embedder=cache[method.embedder],
        rerank=method.rerank,
        candidates=method.candidates,
        pools=method.pools,
    )
    by_id = {x.id: x for x in lessons}
    per_role: dict[str, dict[str, float]] = {}
    for role in ("coder", "tester", "both"):
        covered = hits = shown_n = shown_rel = 0
        recalls: list[float] = []
        for p in problems:
            marks = labels.get(p.task_id)
            if marks is None:
                continue
            shown_by_role = memory.for_roles(p.task_id, p.prompt)
            if role == "both":
                shown = list(dict.fromkeys(x.id for ls in shown_by_role.values() for x in ls))
                pool = (
                    set(by_id)
                    if method.pools == "shared"
                    else {i for i, x in by_id.items() if x.author in ("coder", "tester")}
                )
            else:
                shown = [x.id for x in shown_by_role[role]]
                pool = (
                    set(by_id)
                    if method.pools == "shared"
                    else {i for i, x in by_id.items() if x.author == role}
                )
            relevant = {i for i in pool if marks.get(i)}
            covered += bool(relevant)
            rel_shown = [i for i in shown if marks.get(i)]
            hits += bool(rel_shown)
            shown_n += len(shown)
            shown_rel += len(rel_shown)
            if relevant:
                recalls.append(len(set(rel_shown)) / len(relevant))
        n = sum(1 for p in problems if p.task_id in labels)
        per_role[role] = dict(
            problems=n,
            coverage=round(covered / n, 3) if n else 0.0,
            hit_at_k=round(hits / n, 3) if n else 0.0,
            precision_at_k=round(shown_rel / shown_n, 3) if shown_n else 0.0,
            recall_at_k=round(sum(recalls) / len(recalls), 3) if recalls else 0.0,
        )
    return dict(method=asdict(method), k=k, **per_role)


def compare(
    problems: list[HeldoutProblem],
    lessons: list[Lesson],
    labels: dict[str, dict[str, bool]],
    methods: list[Method] | None = None,
    *,
    k: int = 4,
    seed: int | None = None,
) -> list[dict]:
    """Evaluate several methods; ones whose embedder cannot load are reported as skipped."""
    out, cache = [], {}
    for method in methods or STANDARD:
        try:
            out.append(evaluate(problems, lessons, labels, method, k=k, seed=seed, embedders=cache))
        except ValueError as exc:
            out.append(dict(method=asdict(method), k=k, skipped=str(exc).split("\n")[0]))
    return out


def table(results: list[dict]) -> str:
    """Plain-text table for the terminal: one row per method, both roles together."""
    head = f"{'method':42} {'coverage':>8} {'hit@k':>6} {'precision@k':>11} {'recall@k':>8}"
    lines = [head, "-" * len(head)]
    for r in results:
        name = r["method"]["name"][:42]
        if "skipped" in r:
            lines.append(f"{name:42} skipped: {r['skipped'][:60]}")
            continue
        b = r["both"]
        lines.append(
            f"{name:42} {b['coverage']:>8.0%} {b['hit_at_k']:>6.0%} "
            f"{b['precision_at_k']:>11.0%} {b['recall_at_k']:>8.0%}"
        )
    return "\n".join(lines)


def save_labels(path: Path, labels: dict, meta: dict) -> None:
    path.write_text(json.dumps(dict(meta=meta, labels=labels), indent=1), encoding="utf-8")


def load_labels(path: Path) -> tuple[dict[str, dict[str, bool]], dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["labels"], data.get("meta", {})
