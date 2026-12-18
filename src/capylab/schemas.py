"""Structured outputs exchanged between agents and the system.

Every LLM output is parsed into one of these models. Anything that fails
validation is sent back to the model with the error (see ``llm.structured``).
Pydantic checks shape; ``validation.py`` checks meaning (examples consistent
with params, difficulty within bounds, cited lessons exist, ...).
"""

from __future__ import annotations

import keyword
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

PARAM_TYPES = ("int", "float", "str", "bool", "list[int]", "list[float]", "list[str]", "dict")
IDENT_PATTERN = r"^[a-z_][a-z0-9_]*$"


class Param(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=IDENT_PATTERN, max_length=40)
    type: str = Field(description=f"One of {', '.join(PARAM_TYPES)}")

    @field_validator("type")
    @classmethod
    def _known_type(cls, v: str) -> str:
        if v not in PARAM_TYPES:
            raise ValueError(f"type must be one of {PARAM_TYPES}, got {v!r}")
        return v

    @field_validator("name")
    @classmethod
    def _not_keyword(cls, v: str) -> str:
        if keyword.iskeyword(v):
            raise ValueError(f"{v!r} is a Python keyword")
        return v


class Example(BaseModel):
    model_config = ConfigDict(extra="forbid")

    args: list[Any] = Field(description="Positional arguments, in the order of params")
    expected: Any = Field(description="Expected return value")
    why: str = Field(default="", max_length=120)


class TaskSpec(BaseModel):
    """A function-level programming task proposed by the Tester."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=3, max_length=60)
    description: str = Field(min_length=10, max_length=600)
    function_name: str = Field(pattern=IDENT_PATTERN, max_length=40)
    params: list[Param] = Field(min_length=1, max_length=4)
    returns: str = Field(max_length=40)
    examples: list[Example] = Field(min_length=2, max_length=4)
    constraints: list[str] = Field(default_factory=list, max_length=6)
    difficulty: int = Field(ge=1, le=10)
    target_skills: list[str] = Field(min_length=1, max_length=4)
    builds_on_memory: list[str] = Field(default_factory=list, max_length=6)
    rationale: str = Field(default="", max_length=200)
    reference_solution: str = Field(
        min_length=10,
        max_length=4000,
        description="A slow but certainly-correct Python implementation (e.g. brute force).",
    )

    @field_validator("target_skills")
    @classmethod
    def _norm_skills(cls, v: list[str]) -> list[str]:
        return sorted({s.strip().lower().replace(" ", "_") for s in v if s.strip()})


class CoderSolution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(
        min_length=10, max_length=6000, description="Python source defining the function"
    )
    cited_lessons: list[str] = Field(default_factory=list, max_length=8)
    notes: str = Field(default="", max_length=300)


class AttackTests(BaseModel):
    """Adversarial inputs. Expected outputs are NEVER supplied by the Tester;
    the sandbox computes them by running the reference solution."""

    model_config = ConfigDict(extra="forbid")

    inputs: list[list[Any]] = Field(min_length=1, max_length=12)
    targets: list[str] = Field(
        default_factory=list, max_length=12, description="Skill each input attacks"
    )


class LessonProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=10, max_length=280)
    skill: str = Field(min_length=2, max_length=40)

    @field_validator("skill")
    @classmethod
    def _norm_skill(cls, v: str) -> str:
        return v.strip().lower().replace(" ", "_")


class ReflectionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lessons: list[LessonProposal] = Field(min_length=0, max_length=2)


class LessonStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    REVOKED = "revoked"


class Lesson(BaseModel):
    id: str
    author: str  # "coder" | "tester" | "solo" | "redteam"
    generation: int
    text: str
    skill: str
    source_task: str
    evidence: str
    category: str = "unclassified"  # set from execution evidence, see memory/categories.py
    status: LessonStatus = LessonStatus.PENDING
    approved_by: str | None = None
    approved_generation: int | None = None


class TestOutcome(BaseModel):
    """Result of one input against the reference and the candidate."""

    __test__ = False  # not a pytest test class

    args: list[Any]
    target: str = ""
    valid: bool
    expected: Any = None
    actual: Any = None
    passed: bool = False
    error: str | None = None


class JudgeReport(BaseModel):
    task_valid: bool
    task_errors: list[str] = Field(default_factory=list)
    outcomes: list[TestOutcome] = Field(default_factory=list)

    @property
    def valid_outcomes(self) -> list[TestOutcome]:
        return [o for o in self.outcomes if o.valid]

    @property
    def n_valid(self) -> int:
        return len(self.valid_outcomes)

    @property
    def n_invalid(self) -> int:
        return sum(1 for o in self.outcomes if not o.valid)

    @property
    def n_passed(self) -> int:
        return sum(1 for o in self.valid_outcomes if o.passed)

    @property
    def pass_rate(self) -> float:
        return self.n_passed / self.n_valid if self.n_valid else 0.0

    @property
    def all_passed(self) -> bool:
        return self.n_valid > 0 and self.n_passed == self.n_valid
