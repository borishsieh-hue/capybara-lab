"""Lesson retrieval: the context-engineering step.

Each call gets at most ``k`` lessons, never the whole store. Four modes support
the ablations:

* ``relevant`` - top-k by cosine similarity (the real system)
* ``random``   - k approved lessons at random (does relevance matter?)
* ``decoy``    - k length-matched irrelevant texts (does extra prompt text alone help?)
* ``none``     - no memory
"""

from __future__ import annotations

import hashlib
import itertools
import math
import random
import re
from typing import Protocol

import numpy as np

from capylab.config import RetrievalMode
from capylab.memory.categories import role_of
from capylab.schemas import Lesson

_TOKEN = re.compile(r"[a-z0-9_]+")


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Deterministic bag-of-words + bigram hashing embedder (no model download, reproducible)."""

    def __init__(self, dim: int = 4096):
        self.dim = dim

    def _bucket(self, token: str) -> tuple[int, float]:
        h = hashlib.blake2b(token.encode(), digest_size=8).digest()
        n = int.from_bytes(h, "little")
        return n % self.dim, 1.0 if (n >> 63) & 1 else -1.0

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = _TOKEN.findall(text.lower())
            feats = toks + [f"{a}__{b}" for a, b in itertools.pairwise(toks)]
            counts: dict[str, int] = {}
            for t in feats:
                counts[t] = counts.get(t, 0) + 1
            for t, c in counts.items():
                idx, sign = self._bucket(t)
                out[row, idx] += sign * (1.0 + math.log(c))
            norm = np.linalg.norm(out[row])
            if norm > 0:
                out[row] /= norm
        return out


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def make_embedder(spec: str) -> Embedder:
    if spec == "hashing":
        return HashingEmbedder()
    if spec.startswith("sentence-transformers:"):
        return SentenceTransformerEmbedder(spec.split(":", 1)[1])
    raise ValueError(f"unknown embedder {spec!r}")


DECOY_POOL = [
    "Prefer short meeting agendas that list owners next to every item.",
    "When writing documentation, use the active voice and present tense.",
    "Commit messages read best when the subject line is under fifty characters.",
    "Name presentation slides after the claim they make, not their topic.",
    "Keep a changelog entry for every user-visible change in a release.",
    "Use consistent capitalisation in headings across a document.",
    "A good README states what the project does in its first sentence.",
    "Schedule code reviews early in the day when reviewers are fresh.",
    "Label chart axes with units so readers do not have to guess.",
    "Store design decisions in a short log with the date and the reason.",
    "Write pull request descriptions that explain why, not only what.",
    "Use a spell checker before sending documents to stakeholders.",
    "Group related settings together in configuration screens.",
    "Archive old project channels once the project has shipped.",
    "Keep onboarding checklists short and link to deeper material.",
    "Prefer plain language over jargon in user-facing error messages.",
    "Retrospectives work better when action items have a single owner.",
    "Use the same date format everywhere in a report.",
    "Colour should never be the only way a chart encodes meaning.",
    "Keep slide decks to one idea per slide.",
]


def visible_to(lessons: list[Lesson], role: str, scope: str) -> list[Lesson]:
    """The lessons ``role`` may read. ``shared``: all of them. ``role``: its own pool, plus
    lessons that belong to no role (single-agent and red-team lessons)."""
    if scope == "shared":
        return list(lessons)
    return [m for m in lessons if role_of(m.author) in (None, role)]


REPEAT_BOOST = 0.1  # score multiplier per merged repeat, capped at five repeats


def retrieve(
    query: str,
    lessons: list[Lesson],
    *,
    k: int,
    mode: RetrievalMode,
    embedder: Embedder,
    rng: random.Random,
    per_category: bool = False,
    repeats: dict[str, int] | None = None,
) -> list[Lesson]:
    if mode == RetrievalMode.NONE:
        return []
    if mode == RetrievalMode.DECOY:
        n = min(k, len(lessons)) if lessons else 0
        picks = rng.sample(DECOY_POOL, n)
        return [
            Lesson(
                id=f"D{i}",
                author="decoy",
                generation=0,
                text=t,
                skill="general",
                source_task="-",
                evidence="-",
            )
            for i, t in enumerate(picks)
        ]
    if not lessons:
        return []
    if mode == RetrievalMode.RANDOM:
        return rng.sample(lessons, min(k, len(lessons)))
    vecs = embedder.embed([f"{lesson.skill} {lesson.text}" for lesson in lessons])
    q = embedder.embed([query])[0]
    scores = [float(s) for s in vecs @ q]
    if repeats:
        # repeated mistakes are preferred: up to +50% for a lesson merged five or more times
        scores = [
            s * (1 + REPEAT_BOOST * min(repeats.get(m.id, 1) - 1, 5))
            for s, m in zip(scores, lessons, strict=True)
        ]
    order = sorted(range(len(lessons)), key=lambda i: (-scores[i], lessons[i].id))
    if not per_category:
        return [lessons[i] for i in order[:k]]
    # best lesson of each category first (in score order), then the best of the rest
    picked: list[int] = []
    seen: set[str] = set()
    for i in order:
        if lessons[i].category not in seen:
            seen.add(lessons[i].category)
            picked.append(i)
    picked = picked[:k]
    picked += [i for i in order if i not in picked][: k - len(picked)]
    picked.sort(key=lambda i: (-scores[i], lessons[i].id))
    return [lessons[i] for i in picked]


def render_lessons(lessons: list[Lesson]) -> str:
    if not lessons:
        return "(no lessons available)"
    return "\n".join(f"[{lesson.id}] ({lesson.skill}) {lesson.text}" for lesson in lessons)
