from __future__ import annotations

import pytest

from capylab.config import ExperimentConfig, SandboxConfig
from capylab.sandbox import SubprocessSandbox
from capylab.schemas import TaskSpec


@pytest.fixture
def sandbox() -> SubprocessSandbox:
    return SubprocessSandbox(SandboxConfig(backend="subprocess", timeout_s=1.0))


@pytest.fixture
def task() -> TaskSpec:
    return TaskSpec(
        title="Parse money",
        description="Parse a money string like '$1,299.50' into a float; empty returns 0.0.",
        function_name="parse_money",
        params=[{"name": "text", "type": "str"}],
        returns="float",
        examples=[{"args": ["$1,299.50"], "expected": 1299.5}, {"args": ["$5"], "expected": 5.0}],
        difficulty=2,
        target_skills=["Parsing", "empty input"],
        reference_solution=(
            "def parse_money(text):\n"
            "    t = text.strip().replace('$', '').replace(',', '')\n"
            "    return float(t) if t else 0.0\n"
        ),
    )


def sim_config(tmp_path, **overrides) -> ExperimentConfig:
    data = {
        "name": "t",
        "condition": "C",
        "output_dir": str(tmp_path),
        "llm": {"provider": "mock"},
        "sandbox": {"backend": "subprocess", "timeout_s": 1.0},
        "loop": {"generations": 3, "tasks_per_generation": 3},
    }
    for key, value in overrides.items():
        if isinstance(value, dict):
            data.setdefault(key, {}).update(value)
        else:
            data[key] = value
    return ExperimentConfig.model_validate(data)
