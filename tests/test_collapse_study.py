"""Switches and measures added for the collapse study (RQ1-RQ3)."""

import json

import numpy as np
import pytest

from capylab.config import CuratorConfig, ExperimentConfig, load_config
from capylab.eval.diversity import near_duplicate_share, run_diversity, vendi_score
from capylab.eval.gate import collapse_pilot
from capylab.llm.mock import SimulatedLLM
from capylab.loop import FEEDBACK_HIDDEN, run_experiment
from capylab.memory.curator import Curator, curate_generation, has_evidence
from capylab.memory.retrieval import HashingEmbedder
from capylab.memory.store import RunStore
from capylab.schemas import Lesson, LessonStatus
from capylab.tracing import Tracer
from tests.conftest import sim_config


class RecordingLLM(SimulatedLLM):
    """The simulator, keeping every prompt it was sent."""

    def __init__(self):
        super().__init__()
        self.prompts: list[str] = []

    def complete(self, messages, **kw):
        self.prompts.append(messages[-1].content)
        return super().complete(messages, **kw)


def _propose_prompts(client: RecordingLLM) -> list[str]:
    return [p for p in client.prompts if "Design ONE new task" in p]


def _attack_prompts(client: RecordingLLM) -> list[str]:
    return [p for p in client.prompts if "Write adversarial test INPUTS" in p]


# ------------------------------------------------------------------ RQ2 switches


def test_feedback_hidden_from_tester(tmp_path):
    client = RecordingLLM()
    cfg = sim_config(tmp_path, feedback={"weakness_map": False, "score_summary": False})
    run_experiment(cfg, client=client)
    prompts = _propose_prompts(client)
    assert prompts
    for p in prompts:
        assert p.count(FEEDBACK_HIDDEN) == 2
        assert "attack this" not in p  # weakness-map rows
        assert "Coder first-attempt pass rate" not in p  # score summary


def test_feedback_shown_by_default(tmp_path):
    client = RecordingLLM()
    run_experiment(sim_config(tmp_path), client=client)
    later = _propose_prompts(client)[-1]
    assert FEEDBACK_HIDDEN not in later
    assert "first-attempt pass rate" in later


def test_tester_blind_to_memory_but_coder_reads_it(tmp_path):
    client = RecordingLLM()
    cfg = sim_config(tmp_path, memory={"tester_reads": False}, loop={"generations": 3})
    out = run_experiment(cfg, client=client)
    store = RunStore(out.run_dir / "run.db")
    assert store.lessons(LessonStatus.APPROVED)  # lessons are still written
    store.close()
    for p in _propose_prompts(client) + _attack_prompts(client):
        assert "(no lessons available)" in p
    coder = [p for p in client.prompts if "Implement this task." in p]
    assert any("(no lessons available)" not in p for p in coder)


def test_memory_reset_revokes_earlier_lessons(tmp_path):
    cfg = sim_config(tmp_path, memory={"reset_after_generation": 2}, loop={"generations": 4})
    out = run_experiment(cfg)
    store = RunStore(out.run_dir / "run.db")
    assert store.snapshot(1)  # memory existed before the reset
    assert all(m.approved_generation > 2 for m in store.snapshot(2))
    assert all(m.approved_generation > 2 for m in store.snapshot(4))
    store.close()


def test_forced_skill_positive_control(tmp_path):
    cfg = sim_config(tmp_path, loop={"forced_skill": "parsing", "generations": 2})
    out = run_experiment(cfg)
    rows = run_diversity(out.run_dir)
    assert all(r["top_skill_share"] >= 0.5 for r in rows if r["valid_tasks"])
    store = RunStore(out.run_dir / "run.db")
    for t in store.tasks():
        if t["valid"]:
            assert "parsing" in json.loads(t["skills"])
    store.close()


# --------------------------------------------------------------------- curators


def _lesson(i: int, text: str, skill: str = "parsing", author: str = "coder", ev=None) -> Lesson:
    return Lesson(
        id=f"L{i:08x}",
        author=author,
        generation=1,
        text=text,
        skill=skill,
        source_task="t",
        evidence=json.dumps(ev or {"first_pass_rate": 0.5, "kills": 2, "invalid": 0}),
    )


def test_has_evidence_by_role():
    assert has_evidence(_lesson(1, "x" * 12, ev={"first_pass_rate": 0.5}))
    assert not has_evidence(_lesson(1, "x" * 12, ev={"first_pass_rate": 1.0}))
    assert has_evidence(_lesson(1, "x" * 12, author="tester", ev={"kills": 1, "invalid": 0}))
    assert not has_evidence(_lesson(1, "x" * 12, author="tester", ev={"kills": 0, "invalid": 0}))
    bad = _lesson(1, "x" * 12)
    bad.evidence = "-"
    assert not has_evidence(bad)


def test_rule_curator_rejects_duplicates_and_quota():
    cur = Curator(
        CuratorConfig(type="rule", max_similarity=0.9, skill_quota=0.5, quota_min_size=2),
        HashingEmbedder(),
    )
    memory = [_lesson(1, "Strip whitespace before parsing numbers from text.")]
    dup = cur.decide(_lesson(2, "Strip whitespace before parsing numbers from text."), memory)
    assert not dup.accept and "too_similar" in dup.reasons
    fresh = cur.decide(_lesson(3, "Guard against division by zero.", skill="math"), memory)
    assert fresh.accept
    memory.append(_lesson(4, "Handle empty lists before indexing.", skill="parsing"))
    over = cur.decide(_lesson(5, "Normalise currency symbols first.", skill="parsing"), memory)
    assert not over.accept and "skill_over_quota" in over.reasons


def test_llm_curator_needs_client():
    with pytest.raises(ValueError):
        Curator(CuratorConfig(type="llm"), HashingEmbedder())


def test_llm_curator_rejects_copy(tmp_path):
    cfg = sim_config(tmp_path)
    cur = Curator(
        CuratorConfig(type="llm"),
        HashingEmbedder(),
        client=SimulatedLLM(),
        llm_cfg=cfg,
        tracer=Tracer(None, run_id="t"),
    )
    text = "Strip whitespace before parsing numbers from text."
    assert not cur.decide(_lesson(2, text), [_lesson(1, text)]).accept
    d = cur.decide(_lesson(3, "Guard against division by zero.", skill="math"), [_lesson(1, text)])
    assert d.accept and d.tokens > 0


@pytest.mark.parametrize("kind", ["rule", "llm"])
def test_curated_run_records_every_decision(tmp_path, kind):
    # the hashing embedder scores the simulator's template lessons at ~0.7-0.8 cosine
    curator = {"type": kind, "max_similarity": 0.7}
    # task ids are random, so the simulator's lessons vary per run: 18 tasks make a repeat near-certain
    cfg = sim_config(
        tmp_path, memory={"curator": curator}, loop={"generations": 3, "tasks_per_generation": 6}
    )
    out = run_experiment(cfg)
    store = RunStore(out.run_dir / "run.db")
    decided = store.curation()
    lessons = store.lessons()
    assert lessons and len(decided) == len(lessons)
    assert not store.lessons(LessonStatus.PENDING)
    by_id = {m.id: m for m in lessons}
    for row in decided:
        status = by_id[row["lesson_id"]].status
        assert (row["decision"] == "approve") == (status == LessonStatus.APPROVED)
        assert row["curator"] == kind
    if kind == "rule":
        # the simulator writes near-identical lessons per skill, so the rule gate must reject some
        assert any(r["decision"] == "reject" for r in decided)
    store.close()


def test_curate_generation_compares_within_batch(tmp_path):
    store = RunStore(tmp_path / "run.db")
    for _ in range(2):
        store.add_lesson(
            author="coder",
            generation=1,
            text="Strip whitespace before parsing numbers from text.",
            skill="parsing",
            source_task="t",
            evidence=json.dumps({"first_pass_rate": 0.5}),
        )
    cur = Curator(CuratorConfig(type="rule"), HashingEmbedder())
    counts = curate_generation(store, 1, cur)
    assert counts == {"approved": 1, "rejected": 1}
    store.close()


# ---------------------------------------------------------------------- metrics


def test_vendi_score_bounds():
    same = np.ones((5, 3))
    assert vendi_score(same) == pytest.approx(1.0)
    assert vendi_score(np.eye(4)) == pytest.approx(4.0)
    assert np.isnan(vendi_score(np.zeros((0, 3))))


def test_near_duplicate_share():
    a = np.eye(3)
    assert near_duplicate_share(a, a[:1], 0.9) == pytest.approx(1 / 3)
    assert near_duplicate_share(a, np.zeros((0, 3)), 0.9) == 0.0


def test_diversity_rows_and_pilot(tmp_path):
    full = run_experiment(sim_config(tmp_path, name="full"))
    base = run_experiment(
        sim_config(
            tmp_path,
            name="base",
            memory={"retrieval": "none"},
            feedback={"weakness_map": False, "score_summary": False},
        )
    )
    ctrl = run_experiment(sim_config(tmp_path, name="ctrl", loop={"forced_skill": "parsing"}))
    rows = run_diversity(full.run_dir)
    assert [r["generation"] for r in rows] == [1, 2, 3]
    assert rows[-1]["memory_size"] >= rows[0]["memory_size"]
    result = collapse_pilot(full.run_dir, base.run_dir, ctrl.run_dir)
    names = [name for name, _, _ in result.checks]
    assert names == ["headroom", "sensitivity", "direction (info)"]
    assert dict((n, ok) for n, ok, _ in result.checks)["sensitivity"]


def test_study_configs_load():
    from pathlib import Path

    paths = sorted(Path("configs").glob("[0-9]*.yaml"))
    assert len(paths) == 8
    for p in paths:
        cfg = load_config(p)
        assert isinstance(cfg, ExperimentConfig)
        assert cfg.loop.generations == 15 and cfg.loop.tasks_per_generation == 20
