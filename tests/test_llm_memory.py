import json
import random

import pytest

from capylab.config import RetrievalMode
from capylab.llm.base import LLMResponse, Message
from capylab.llm.structured import extract_json, structured_call
from capylab.memory.retrieval import HashingEmbedder, retrieve
from capylab.memory.store import RunStore
from capylab.memory.weakness import build_weakness_map, render_weakness_map
from capylab.schemas import CoderSolution, JudgeReport, LessonStatus, TestOutcome
from capylab.scoring import BAND_PENALTY, band_adjustment, score_task
from capylab.tracing import Tracer, read_trace


class Scripted:
    model = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def complete(self, messages, *, temperature, max_tokens, seed=None):
        self.seen.append(messages)
        return LLMResponse(self.replies.pop(0), 10, 5, 0.01, self.model)


@pytest.mark.parametrize(
    "text",
    ['{"a": 1}', 'Sure!\n```json\n{"a": 1}\n```', 'prefix {"a": 1} suffix'],
)
def test_extract_json(text):
    assert extract_json(text) == {"a": 1}


def test_structured_retries_with_feedback(tmp_path):
    good = json.dumps({"code": "def f(x):\n    return x\n"})
    client = Scripted(["not json", '{"code": "x"}', good])
    tracer = Tracer(tmp_path / "t.jsonl", "r")
    res = structured_call(
        client,
        [Message("user", "go")],
        CoderSolution,
        tracer=tracer,
        node="code",
        temperature=0,
        max_tokens=10,
        max_retries=2,
    )
    assert res.value is not None and res.attempts == 3
    assert "rejected" in client.seen[1][-1].content
    assert tracer.meter.calls == 3
    assert len(read_trace(tmp_path / "t.jsonl")) == 3


def test_structured_gives_up(tmp_path):
    client = Scripted(["no"] * 3)
    res = structured_call(
        client,
        [Message("user", "go")],
        CoderSolution,
        tracer=Tracer(None, "r"),
        node="code",
        temperature=0,
        max_tokens=10,
        max_retries=2,
    )
    assert res.value is None and res.attempts == 3


def test_semantic_validator_drives_retry():
    client = Scripted(
        [json.dumps({"code": "def g():\n    pass\n"}), json.dumps({"code": "def f():\n    pass\n"})]
    )
    res = structured_call(
        client,
        [Message("user", "go")],
        CoderSolution,
        tracer=Tracer(None, "r"),
        node="code",
        temperature=0,
        max_tokens=10,
        max_retries=2,
        validator=lambda s: [] if "def f" in s.code else ["define f"],
    )
    assert res.value.code.startswith("def f") and res.attempts == 2


def test_lesson_lifecycle_and_snapshots(tmp_path):
    store = RunStore(tmp_path / "run.db")
    a = store.add_lesson(
        author="coder",
        generation=1,
        text="handle empty input first",
        skill="empty_input",
        source_task="t",
        evidence="{}",
    )
    b = store.add_lesson(
        author="tester",
        generation=1,
        text="attack whitespace runs",
        skill="whitespace",
        source_task="t",
        evidence="{}",
    )
    store.approve(a.id, by="auto", generation=1)
    store.reject(b.id, by="human")
    assert [lesson.id for lesson in store.snapshot(0)] == []
    assert [lesson.id for lesson in store.snapshot(1)] == [a.id]
    store.revoke(a.id, generation=3)
    assert [lesson.id for lesson in store.snapshot(2)] == [a.id]
    assert store.snapshot(3) == []
    assert store.get_lesson(a.id).status == LessonStatus.REVOKED
    with pytest.raises(KeyError):
        store.approve(b.id, by="x", generation=1)
    store.close()


def test_retrieval_modes(tmp_path):
    store = RunStore(tmp_path / "run.db")
    for skill, text in [
        ("empty_input", "return a default for empty lists"),
        ("whitespace", "split on any whitespace"),
        ("negative_numbers", "use abs before counting digits"),
    ]:
        lesson = store.add_lesson(
            author="coder", generation=1, text=text, skill=skill, source_task="t", evidence="{}"
        )
        store.approve(lesson.id, by="auto", generation=1)
    lessons = store.snapshot(1)
    emb, rng = HashingEmbedder(), random.Random(0)
    top = retrieve(
        "split text on whitespace and tabs",
        lessons,
        k=1,
        mode=RetrievalMode.RELEVANT,
        embedder=emb,
        rng=rng,
    )
    assert top[0].skill == "whitespace"
    assert retrieve("q", lessons, k=2, mode=RetrievalMode.NONE, embedder=emb, rng=rng) == []
    decoys = retrieve("q", lessons, k=2, mode=RetrievalMode.DECOY, embedder=emb, rng=rng)
    assert len(decoys) == 2 and all(d.author == "decoy" for d in decoys)
    assert len(retrieve("q", lessons, k=2, mode=RetrievalMode.RANDOM, embedder=emb, rng=rng)) == 2
    store.close()


def test_weakness_map_mastery():
    table = [
        {"generation": 1, "skill": "parsing", "n_valid": 4, "n_passed": 1},
        {"generation": 2, "skill": "parsing", "n_valid": 4, "n_passed": 4},
        {"generation": 3, "skill": "parsing", "n_valid": 5, "n_passed": 5},
        {"generation": 3, "skill": "whitespace", "n_valid": 4, "n_passed": 1},
    ]
    rows = build_weakness_map(table, threshold=0.8, window=2)
    assert rows[0].skill == "whitespace" and not rows[0].mastered
    assert next(r for r in rows if r.skill == "parsing").mastered
    assert "attack this" in render_weakness_map(rows)


def test_scoring():
    first = JudgeReport(
        task_valid=True,
        outcomes=[
            TestOutcome(args=[1], valid=True, passed=False),
            TestOutcome(args=[2], valid=True, passed=True),
            TestOutcome(args=[3], valid=False),
        ],
    )
    final = JudgeReport(
        task_valid=True,
        outcomes=[
            TestOutcome(args=[1], valid=True, passed=True),
            TestOutcome(args=[2], valid=True, passed=True),
        ],
    )
    s = score_task(first, final, repairs_used=1)
    assert (s.kills, s.invalid_tests, s.tester) == (1, 1, 0.0)
    assert s.coder_first_pass_rate == 0.5 and s.solved
    assert band_adjustment(0.6, (0.4, 0.8)) == 0.0
    assert band_adjustment(0.95, (0.4, 0.8)) == BAND_PENALTY


def test_simulator_routes_coder_reflection(task):
    from capylab.agents import prompts
    from capylab.llm.mock import TRAIN_BANK, SimulatedLLM

    t = TRAIN_BANK[5]  # parse_money
    spec = task.model_copy(update={"function_name": t.function_name})
    user = prompts.coder_reflect(task=spec, first_feedback="- input ['']", solved=True, repairs=1)
    reply = SimulatedLLM().complete([Message("user", user)], temperature=0, max_tokens=10)
    assert json.loads(reply.text)["lessons"][0]["skill"] == t.skill
