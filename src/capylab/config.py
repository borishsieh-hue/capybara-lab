"""Experiment configuration.

One YAML file per experimental condition lives in ``configs/``. Every field
has a default so a config only states what differs from the baseline.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class AgentMode(StrEnum):
    PAIR = "pair"  # separate Coder and Tester
    SOLO = "solo"  # one agent proposes, codes and tests itself (condition A)


class RetrievalMode(StrEnum):
    RELEVANT = "relevant"  # top-k by similarity (the real system)
    RANDOM = "random"  # k approved lessons chosen at random (relevance control)
    DECOY = "decoy"  # k length-matched irrelevant texts (prompt-length control)
    NONE = "none"  # no memory (condition B)


class ReviewMode(StrEnum):
    AUTO = "auto"  # every proposed lesson is approved (condition C)
    HUMAN = "human"  # run pauses until a person reviews (condition D)


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str = Field(default="openai_compat", description="openai_compat | anthropic | mock")
    model: str = "qwen2.5-coder:7b-instruct"
    base_url: str = "http://localhost:11434/v1"
    api_key_env: str | None = None
    temperature: float = 0.7
    max_tokens: int = 1500
    timeout_s: float = 120.0
    # For provider=mock: path to a scripted-responses file (tests and demos).
    mock_script: str | None = None


class SandboxConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: str = Field(default="docker", description="docker | subprocess (dev only)")
    image: str = "python:3.11-slim"
    timeout_s: float = 2.0
    memory_mb: int = 256
    max_output_bytes: int = 200_000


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


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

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


def load_config(path: str | Path, **overrides: object) -> ExperimentConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for dotted, value in overrides.items():
        if value is None:
            continue
        cursor = data
        parts = dotted.split(".")
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = value
    return ExperimentConfig.model_validate(data)
