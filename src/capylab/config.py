"""Experiment configuration.

The paired baseline and generation loop share provider and sandbox settings.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from capylab.tracing import sanitize


class AgentMode(StrEnum):
    PAIR = "pair"  # separate Coder and Tester
    SOLO = "solo"  # one agent proposes, codes and tests itself (legacy condition A)


class RetrievalMode(StrEnum):
    RELEVANT = "relevant"  # top-k by similarity (the real system)
    RANDOM = "random"  # k approved lessons chosen at random (relevance control)
    DECOY = "decoy"  # k length-matched irrelevant texts (prompt-length control)
    NONE = "none"  # no memory (legacy condition B)


class ReviewMode(StrEnum):
    AUTO = "auto"  # every proposed lesson is approved (legacy condition C)
    HUMAN = "human"  # run pauses until a person reviews (legacy condition D)


DEEPINFRA_URL = "https://api.deepinfra.com/v1/openai"


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, allow_inf_nan=False)

    provider: Literal["openai_compat", "anthropic", "mock"] = "openai_compat"
    model: str | None = Field(None, min_length=1)
    base_url: str = DEEPINFRA_URL
    api_key_env: str | None = Field(None, pattern=r"^[A-Za-z_][A-Za-z_0-9]*$")
    temperature: float = 0.7
    max_tokens: int = Field(1500, gt=0)
    timeout_s: float = Field(120.0, gt=0)
    json_mode: bool = True
    # Retries after HTTP 429. The platform rejected the request without processing it, so a
    # retry cannot bill twice. 0 keeps the default: stop the run and resume it later.
    retry_429: int = Field(0, ge=0, le=20)
    # Compare the model the provider reports in each reply with llm.model. Some platforms
    # (DeepInfra) silently forward requests for a retired model to a replacement.
    # error: stop the run; warn: log a warning; off: skip. Aliases: other names it may report.
    served_model_check: Literal["error", "warn", "off"] = "error"
    served_model_aliases: list[str] = Field(default_factory=list, max_length=10)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    mock_script: str | None = None

    @model_validator(mode="after")
    def _provider_settings(self) -> LLMConfig:
        if self.provider == "openai_compat":
            url = urlsplit(self.base_url)
            if (
                url.scheme not in ("http", "https")
                or not url.hostname
                or url.username is not None
                or url.query
                or url.fragment
            ):
                raise ValueError("provide an endpoint without credentials, query or fragment")
            if self.base_url.rstrip("/") == DEEPINFRA_URL:
                self.api_key_env = self.api_key_env or "DEEPINFRA_API_KEY"
        elif self.provider == "anthropic":
            self.api_key_env = self.api_key_env or "ANTHROPIC_API_KEY"
        allowed = {
            "reasoning_effort",
            "reasoning",
            "chat_template_kwargs",
            "top_p",
            "top_k",
            "frequency_penalty",
            "presence_penalty",
            "stop",
            "thinking",
            "enable_thinking",  # SiliconFlow: top-level thinking switch
        }
        if sanitize(self.parameters, self.api_key_env) != self.parameters:
            raise ValueError("credentials are not permitted in model parameters")
        if self.parameters.keys() - allowed:
            raise ValueError("unsupported model parameter")
        return self


class SandboxConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: str = Field(default="docker", description="docker | subprocess (dev only)")
    image: str = "python:3.11-slim"
    timeout_s: float = 2.0
    memory_mb: int = 256
    max_output_bytes: int = 200_000


class StreamConfig(BaseModel):
    """Build memory by solving benchmark problems in date order (capylab stream).

    Each problem runs the paired protocol with the lessons written so far, then both roles
    reflect on what they could see. ``judge`` decides whether a problem counts as solved for
    writing lessons: ``tester`` uses the Tester's visible tests (no ground truth, as in
    ReasoningBank); ``hidden`` uses the benchmark's hidden tests (an upper bound, not available
    in real use). Hidden results are always recorded for analysis, never shown to the agents.
    """

    model_config = ConfigDict(extra="forbid")
    judge: Literal["tester", "hidden"] = "tester"
    k: int = Field(default=4, ge=1, le=20)
    tester_reads: bool = True
    embedder: str = "hashing"
    rerank: Literal["none", "bm25", "rrf", "llm"] = "none"
    candidates: int = Field(default=10, ge=1, le=500)
    pools: Literal["shared", "by_role"] = "shared"
    # what lessons are retrieved with: the statement, or a short model-written summary of the
    # technique and pitfalls (one extra call per problem; the agents never see it)
    query: Literal["statement", "summary"] = "statement"
    success_min_tests: int = Field(default=3, ge=1, le=50)
    # judge: tester only. The statement's public worked examples (visible to any contestant):
    # examples_fallback judges the Coder by them when the Tester gives no verdict (reference
    # rejected or too few tests); examples_gate also requires them for a Tester "solved".
    examples_fallback: bool = False
    examples_gate: bool = False
    reflect_on_success: bool = True
    reflect_on_rejected: bool = True
    write_dedup: float | None = Field(default=None, gt=0.0, le=1.0)
    problem_chars: int = Field(default=3000, ge=500, le=20000)  # statement shown when reflecting


class PairedMemory(BaseModel):
    """Condition C: lessons frozen from one generation of a generation-loop run (read only)."""

    model_config = ConfigDict(extra="forbid")
    run: str = Field(min_length=1)  # loop run directory containing run.db
    generation: int = Field(ge=0)  # snapshot as of the end of this generation
    # relevant: top-k by similarity (C). random / decoy / empty: controls, same prompt format.
    # oracle: show the lessons a relevance-label file marks relevant to the problem (an upper
    # bound for retrieval: needs `labels`)
    mode: Literal["relevant", "random", "decoy", "empty", "oracle"] = "relevant"
    labels: str | None = None  # relevance-label JSON for mode: oracle
    k: int = Field(4, ge=1, le=12)
    embedder: str = "hashing"
    tester_reads: bool = True  # the Tester sees the same lessons (shared pool, as in the loop)
    # re-rank the embedder's top `candidates` (none, bm25, rrf = fuse both ranks,
    # llm = the model picks k of them; one extra call per pool per problem)
    rerank: Literal["none", "bm25", "rrf", "llm"] = "none"
    candidates: int = Field(10, ge=1, le=500)
    # shared: one retrieval over all lessons for both roles; by_role: each role retrieves
    # from its own lessons only (Coder reads Coder lessons, Tester reads Tester lessons)
    pools: Literal["shared", "by_role"] = "shared"
    query: Literal["statement", "summary"] = "statement"  # summary: one extra call per problem
    # lessons: one-line lessons from run.db; examples: solved earlier problems with their code
    # (examples.json from capylab build-examples), shown to the Coder only
    kind: Literal["lessons", "examples"] = "lessons"
    # start: lessons are retrieved once for the problem and shown from the first attempt (as
    # before). repair: nothing is shown at first; at each repair the Coder is shown lessons
    # retrieved for the problem together with the failing tests (lessons only, Coder only)
    when: Literal["start", "repair"] = "start"
    # utility-gated admission: a capylab lesson-utility report; Coder lessons it does not admit
    # are dropped (other lessons are kept)
    admit: str | None = None


class PairedConfig(BaseModel):
    """Independent of the generation loop and all memory controls."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, allow_inf_nan=False)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    source: str = "smoke"
    limit: int | None = Field(None, gt=0)
    seed: int | None = None
    max_inputs: int | None = Field(None, gt=0)
    max_repairs: int = Field(3, ge=0, le=3)
    # independent attempts per problem (seed + i), for per-problem success rates; rows are
    # named "<task>#<i>" when samples > 1
    samples: int = Field(1, ge=1, le=20)
    # Decorrelated checks (expected_from: tester). stress: the Tester writes a brute-force
    # reference and a random small-input generator; `stress_inputs` generated inputs are added to
    # its hand-picked ones (differential testing, as in ALGO). perf_probe: the Tester also writes
    # one maximum-size input; a solution that passes the tests must finish on it within the time
    # limit, or the Coder is told it is too slow (no expected output is needed).
    stress: bool = False
    stress_inputs: int = Field(40, ge=1, le=200)
    perf_probe: bool = False
    # What to do when the Tester's suite fails a solution. repair: ask the Coder to fix it (up
    # to max_repairs times). resample: ask for a fresh, independent solution instead (same budget,
    # 1 + max_repairs Coder calls) and keep the first one that passes the suite; if none passes,
    # keep the one that passes the most tests.
    strategy: Literal["repair", "resample"] = "repair"
    # seed for the model's sampling when it should differ from `seed` (which also picks the
    # problem subset): lets several runs on the same problems run in parallel
    sample_seed: int | None = None
    # Where B's visible expected outputs come from. "tester": the Tester writes its own
    # reference and the sandbox runs it (main protocol, as in the generation loop).
    # "oracle": the benchmark's canonical solution (upper bound; the Tester never errs).
    expected_from: Literal["tester", "oracle"] = "tester"
    # Tester corrections (expected_from: tester only). On by default; see LoopConfig.
    # reference_retries: when the Tester's reference fails the problem's public examples,
    # show it the failure and let it rewrite the reference up to this many times.
    # refill_invalid_inputs: show the Tester its rejected inputs once, with reasons, and add
    # any valid replacements to the suite.
    reference_retries: int = Field(1, ge=0, le=3)
    refill_invalid_inputs: bool = True
    # Spell out the input format for the signature, with an example built from it.
    input_shape_hint: bool = True
    # Condition C: add a frozen memory snapshot (None = condition B, no memory block at all).
    memory: PairedMemory | None = None
    # Memory building (capylab stream). Ignored by capylab pilot.
    stream: StreamConfig | None = None
    # Input and output USD per million tokens, supplied together or left unknown.
    rates: tuple[float, float] | None = None

    @model_validator(mode="after")
    def _validate_pilot(self) -> PairedConfig:
        if self.source not in {"smoke", "humaneval+", "mbpp+"} and not self.source.startswith(
            ("jsonl:", "livecodebench:")
        ):
            raise ValueError("unknown benchmark source")
        if self.limit is not None and self.seed is None:
            raise ValueError("supply a sampling seed with limit")
        if self.source.startswith("livecodebench:") and self.expected_from != "tester":
            raise ValueError("livecodebench has no canonical solution: use expected_from: tester")
        if self.rates and min(self.rates) < 0:
            raise ValueError("negative token rate")
        if self.sandbox.backend != "docker" and not (
            self.sandbox.backend == "subprocess"
            and self.llm.provider == "mock"
            and self.source == "smoke"
            and not self.llm.mock_script
        ):
            raise ValueError("Docker is required except for built-in smoke fixtures")
        return self


class LoopConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generations: int = Field(default=10, ge=1, le=100)
    tasks_per_generation: int = Field(default=20, ge=1, le=500)
    max_repairs: int = Field(default=3, ge=0, le=10)
    max_schema_retries: int = Field(default=2, ge=0, le=5)
    difficulty_band: tuple[float, float] = (0.4, 0.8)
    max_difficulty_jump: int = Field(default=2, ge=1, le=9)
    stall_generations: int = Field(default=2, ge=1)
    token_budget_per_generation: int = Field(default=2_000_000, ge=1000)
    mastery_threshold: float = 0.8
    mastery_generations: int = 2
    # Positive control for metric sensitivity: every task must target this skill.
    # Not a memory condition; it shows the diversity metrics can detect a known collapse.
    forced_skill: str | None = None
    # Tester corrections, on by default since PR #17. Each correction is logged as its own
    # trace event, separate from schema retries and Coder repairs. To reproduce a run made
    # before PR #17 (or to resume one), set reference_retries: 0 and refill_invalid_inputs: false.
    # When the reference does not reproduce its own examples, show the Tester the mismatch
    # and let it correct the task up to this many times (0 = discard, the original rule).
    reference_retries: int = Field(default=1, ge=0, le=3)
    # When some attack inputs are invalid (the reference raises or times out on them), show
    # the Tester those inputs with their errors once and ask for replacements.
    refill_invalid_inputs: bool = True
    # Spell out the attack-input format for the task's signature, with an example.
    input_shape_hint: bool = True
    # The example task in the proposal prompt. rotate: one of several demos from different
    # areas, drawn per proposal (agents/task_demos.py). fixed: the original currency parser,
    # to reproduce runs made before this option.
    task_demo: Literal["rotate", "fixed"] = "rotate"
    # Where lessons come from. Off (the default), a lesson is written only after a Coder failure
    # (Coder) or a kill or invalid input (Tester), as in every run before this option. Each
    # switch adds a source, and lessons then record it in evidence["outcome"] (no label =
    # a failure lesson from the default rule). See docs/lesson-sources.md.
    # On a trusted solved task (the first solution passed every valid test, with at least
    # success_min_tests of them): the Coder notes what made its solution correct, and the Tester,
    # whose tests broke nothing, notes what might have. (ReasoningBank, ICLR 2026)
    reflect_on_success: bool = False
    success_min_tests: int = Field(default=3, ge=1, le=50)
    # On a task dropped because its reference failed its own examples: the Tester notes how to
    # write a task whose reference and examples agree.
    reflect_on_rejected: bool = False

    @model_validator(mode="after")
    def _band(self) -> LoopConfig:
        lo, hi = self.difficulty_band
        if not 0.0 <= lo < hi <= 1.0:
            raise ValueError("difficulty_band must satisfy 0 <= low < high <= 1")
        return self


class CuratorType(StrEnum):
    NONE = "none"  # every proposed lesson is approved (fully automatic memory)
    RULE = "rule"  # execution evidence + similarity cap + per-skill quota; no model calls
    LLM = "llm"  # the same model rates generality, novelty and correctness


class CuratorConfig(BaseModel):
    """The gate between reflection and shared memory (RQ3). Applies when review is auto."""

    model_config = ConfigDict(extra="forbid")

    type: CuratorType = CuratorType.NONE
    require_evidence: bool = True
    max_similarity: float = Field(default=0.85, gt=0.0, le=1.0)
    skill_quota: float = Field(default=0.25, gt=0.0, le=1.0)
    quota_min_size: int = Field(
        default=8, ge=1, description="Apply the quota only once memory holds this many lessons"
    )
    llm_context: int = Field(
        default=5, ge=0, le=10, description="Similar lessons shown to the judge"
    )


class FeedbackConfig(BaseModel):
    """Cross-generation signals other than memory, shown only to the Tester (RQ2)."""

    model_config = ConfigDict(extra="forbid")

    weakness_map: bool = True
    score_summary: bool = True


class MemoryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    retrieval: RetrievalMode = RetrievalMode.RELEVANT
    k: int = Field(default=4, ge=1, le=10)
    embedder: str = Field(default="hashing", description="hashing | sentence-transformers:<model>")
    review: ReviewMode = ReviewMode.AUTO
    tester_reads: bool = Field(
        default=True, description="False: lessons are still written, but only the Coder reads them"
    )
    curator: CuratorConfig = Field(default_factory=CuratorConfig)
    reset_after_generation: int | None = Field(
        default=None,
        ge=1,
        description="Revoke every lesson approved up to this generation before the next one starts",
    )
    # Optional write-time de-duplication (off = every reflected lesson is stored, as before).
    # A new lesson whose cosine similarity (with `embedder`) to a pending or approved lesson
    # reaches this threshold is not stored; the skip is traced as `lesson_duplicate`.
    # Use with a semantic embedder: paraphrases rarely reach a high threshold with hashing.
    write_dedup: float | None = Field(default=None, gt=0.0, le=1.0)


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    name: str
    condition: str = Field(description="Condition label (see configs/README.md)")
    mode: AgentMode = AgentMode.PAIR
    seed: int = 0
    output_dir: str = "runs"
    llm: LLMConfig = Field(default_factory=LLMConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    loop: LoopConfig = Field(default_factory=LoopConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    feedback: FeedbackConfig = Field(default_factory=FeedbackConfig)

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / f"{self.name}-seed{self.seed}"

    @property
    def uses_memory(self) -> bool:
        return self.memory.retrieval != RetrievalMode.NONE


def load_config(
    path: str | Path, *, llm: str | None = None, **overrides: object
) -> ExperimentConfig:
    """Load an experiment YAML. ``llm`` names a model profile (``configs/models/<name>.yaml``)."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if llm is not None:
        from capylab.models import apply_profile, load_profile

        data = apply_profile(data, load_profile(llm), with_rates=False)
    for dotted, value in overrides.items():
        if value is None:
            continue
        cursor = data
        parts = dotted.split(".")
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = value
    return ExperimentConfig.model_validate(data)
