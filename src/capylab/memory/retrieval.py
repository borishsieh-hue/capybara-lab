"""Lesson retrieval: the context-engineering step.

Each call gets at most ``k`` lessons, never the whole store. Four modes support
the ablations:

* ``relevant`` - top-k by cosine similarity (the real system)
* ``random``   - k approved lessons at random (does relevance matter?)
* ``decoy``    - k length-matched irrelevant texts (does extra prompt text alone help?)
* ``none``     - no memory

``relevant`` ranks by the embedder, then optionally re-ranks the top ``candidates``
(``rerank``): ``bm25`` orders them by keyword overlap (BM25), ``rrf`` fuses the embedder's
and BM25's ranks (reciprocal rank fusion). ``authors`` restricts the pool, for per-role memory.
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
        try:
            from sentence_transformers import SentenceTransformer  # optional dependency
        except ImportError as exc:
            raise ValueError(
                "sentence-transformers is not installed: uv pip install -e '.[embeddings]' "
                "(see docs/lesson-sources.md)"
            ) from exc

        self.model = SentenceTransformer(model_name)
        self._cache: dict[str, np.ndarray] = {}  # lessons are re-embedded on every retrieval

    def embed(self, texts: list[str]) -> np.ndarray:
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            vecs = self.model.encode(missing, normalize_embeddings=True)
            for t, v in zip(missing, vecs, strict=True):
                self._cache[t] = np.asarray(v, dtype=np.float32)
        return np.stack([self._cache[t] for t in texts]) if texts else np.zeros((0, 0), np.float32)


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


RERANKERS = ("none", "bm25", "rrf")
RRF_K = 60  # standard constant for reciprocal rank fusion


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def bm25_scores(
    query: str,
    docs: list[str],
    *,
    corpus: list[str] | None = None,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Okapi BM25 of ``query`` against each doc; IDF from ``corpus`` (default: the docs)."""
    corpus_toks = [tokens(d) for d in (corpus if corpus is not None else docs)]
    n = len(corpus_toks)
    if n == 0 or not docs:
        return [0.0] * len(docs)
    df: dict[str, int] = {}
    for toks in corpus_toks:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    avgdl = sum(len(t) for t in corpus_toks) / n or 1.0
    q = set(tokens(query))
    out = []
    for doc in docs:
        toks = tokens(doc)
        tf: dict[str, int] = {}
        for t in toks:
            if t in q:
                tf[t] = tf.get(t, 0) + 1
        score = 0.0
        for t, f in tf.items():
            idf = math.log(1 + (n - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5))
            score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(toks) / avgdl))
        out.append(score)
    return out


def lesson_text(lesson: Lesson) -> str:
    return f"{lesson.skill} {lesson.text}"


def retrieve(
    query: str,
    lessons: list[Lesson],
    *,
    k: int,
    mode: RetrievalMode,
    embedder: Embedder,
    rng: random.Random,
    rerank: str = "none",
    candidates: int = 10,
    authors: tuple[str, ...] | None = None,
) -> list[Lesson]:
    if rerank == "llm":
        raise ValueError("rerank llm needs a model: use FrozenMemory in a paired run")
    if rerank not in RERANKERS:
        raise ValueError(f"unknown rerank {rerank!r}: choose from {', '.join(RERANKERS)}")
    if authors is not None:
        lessons = [lesson for lesson in lessons if lesson.author in authors]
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
    texts = [lesson_text(lesson) for lesson in lessons]
    vecs = embedder.embed(texts)
    q = embedder.embed([query])[0]
    scores = vecs @ q
    order = sorted(range(len(lessons)), key=lambda i: (-float(scores[i]), lessons[i].id))
    if rerank == "none":
        return [lessons[i] for i in order[:k]]
    pool = order[: max(candidates, k)]
    kw = bm25_scores(query, [texts[i] for i in pool], corpus=texts)
    bm25_rank = sorted(range(len(pool)), key=lambda j: (-kw[j], lessons[pool[j]].id))
    if rerank == "bm25":
        ranked = [pool[j] for j in bm25_rank]
    else:  # rrf: the embedder's rank in the pool is its position j
        fused = {j: 1 / (RRF_K + j + 1) for j in range(len(pool))}
        for r, j in enumerate(bm25_rank):
            fused[j] += 1 / (RRF_K + r + 1)
        ranked = [pool[j] for j in sorted(fused, key=lambda j: (-fused[j], lessons[pool[j]].id))]
    return [lessons[i] for i in ranked[:k]]


def render_lessons(lessons: list[Lesson]) -> str:
    if not lessons:
        return "(no lessons available)"
    return "\n".join(f"[{lesson.id}] ({lesson.skill}) {lesson.text}" for lesson in lessons)
