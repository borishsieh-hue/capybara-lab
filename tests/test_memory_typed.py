"""Typed, role-scoped memory: error categories, pools, repeats, retirement (docs/memory.md)."""

import json
import random
import sqlite3

import pytest

from capylab.config import CuratorConfig, RetrievalMode
from capylab.episode import misread_example
from capylab.loop import run_experiment
from capylab.memory import categories as cat
from capylab.memory.curator import Curator, curate_generation, maintain
from capylab.memory.retrieval import HashingEmbedder, retrieve, visible_to
from capylab.memory.store import RunStore
from capylab.schemas import JudgeReport, Lesson, LessonStatus, TaskSpec, TestOutcome
from tests.conftest import sim_config

# --------------------------------------------------------------- classification


def report(*outcomes: TestOutcome) -> JudgeReport:
    return JudgeReport(task_valid=True, outcomes=list(outcomes))


def failed(args, error=None, actual=None) -> TestOutcome:
    return TestOutcome(args=args, valid=True, expected=1, actual=actual, error=error)


def passed(args) -> TestOutcome:
    return TestOutcome(args=args, valid=True, expected=1, actual=1, passed=True)


@pytest.mark.parametrize(
    "first, misread, expected",
    [
        # 1. wrong attribute (Tambon et al.: Wrong Attribute)
        (
            report(failed([[3, 1]], "AttributeError: 'list' object has no attribute 'sorted'")),
            False,
            cat.SYNTAX_API,
        ),
        # code that does not load is reported on every outcome
        (
            report(failed([[1]], "SyntaxError: invalid syntax (<string>, line 2)")),
            False,
            "syntax_api",
        ),
        # 2. an exception on an edge input is still a runtime error: exceptions decide first
        (report(failed([[]], "ZeroDivisionError: division by zero")), False, cat.RUNTIME),
        (report(failed([[5]], "timeout")), False, cat.RUNTIME),
        # 3. no exception, but a public example is wrong
        (report(failed([[4, 4, 2]], actual=4)), True, cat.MISREAD),
        # 4. examples right, a negative-only input wrong
        (report(passed([[5, 3, 8]]), failed([[-1, -5]], actual=0)), False, cat.EDGE_CASE),
        # 5. examples right, an ordinary input wrong
        (report(passed([10]), failed([7], actual=3)), False, cat.LOGIC),
    ],
)
def test_classify_coder(first, misread, expected):
    assert cat.classify_coder(first, misread_example=misread) == expected


def test_api_error_wins_over_runtime_error():
    first = report(
        failed([[1]], "IndexError: list index out of range"), failed([[2]], "NameError: x")
    )
    assert cat.classify_coder(first, misread_example=False) == cat.SYNTAX_API


def test_classify_tester():
    assert cat.classify_tester(kills=2, invalid=0) == cat.INPUT_STRATEGY  # 6.
    assert cat.classify_tester(kills=0, invalid=3) == cat.TEST_VALIDITY  # 7.
    assert cat.classify_tester(kills=1, invalid=1) == cat.INPUT_STRATEGY


EDGE_VALUES = [0, -1, 10**6, [], "a", None, {}, [-1, -5], [3, 3, 3]]
NOT_EDGE = [5, [1, 2], [-1, 2], "ab", True, 2.5]


@pytest.mark.parametrize(
    "value, edge", [(v, True) for v in EDGE_VALUES] + [(v, False) for v in NOT_EDGE]
)
def test_edge_values(value, edge):
    assert cat.is_edge_value(value) is edge


SECOND = TaskSpec(
    title="Second largest",
    description="Return the second largest distinct number, or None.",
    function_name="second_largest",
    params=[{"name": "nums", "type": "list[int]"}],
    returns="int | None",
    examples=[{"args": [[5, 3, 8]], "expected": 5}, {"args": [[4, 4, 2]], "expected": 2}],
    difficulty=2,
    target_skills=["duplicates"],
    reference_solution=(
        "def second_largest(nums):\n    s = sorted(set(nums))\n    return s[-2] if len(s) > 1 else None\n"
    ),
)


@pytest.mark.parametrize(
    "code, misread",
    [
        ("def second_largest(nums):\n    return sorted(nums)[-2]\n", True),
        (SECOND.reference_solution, False),
        ("def second_largest(nums):\n    raise ValueError('x')\n", False),
        ("def second_largest(nums) return 1\n", False),
    ],
)
def test_misread_example_runs_the_public_examples(sandbox, code, misread):
    assert misread_example(SECOND, code, sandbox) is misread


# ------------------------------------------------------------------------ store


def test_category_is_stored_and_old_runs_migrate(tmp_path):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE lessons (id TEXT PRIMARY KEY, author TEXT NOT NULL, generation INTEGER NOT NULL,"
        " text TEXT NOT NULL, skill TEXT NOT NULL, source_task TEXT NOT NULL, evidence TEXT NOT NULL,"
        " status TEXT NOT NULL, approved_by TEXT, approved_generation INTEGER, revoked_generation INTEGER)"
    )
    con.execute(
        "INSERT INTO lessons VALUES ('Lold','coder',1,'t','s','x','{}','approved','a',1,NULL)"
    )
    con.commit()
    con.close()
    store = RunStore(path)
    assert store.get_lesson("Lold").category == cat.UNCLASSIFIED
    new = store.add_lesson(
        author="coder",
        generation=2,
        text="text",
        skill="s",
        source_task="x",
        evidence="{}",
        category=cat.EDGE_CASE,
    )
    assert store.get_lesson(new.id).category == cat.EDGE_CASE


def test_lesson_stats_respect_the_generation(tmp_path):
    store = RunStore(tmp_path / "run.db")
    for gen, kind in [(1, "helpful"), (2, "harmful"), (2, "repeat"), (3, "harmful")]:
        store.record_event("L1", generation=gen, task_id="t", kind=kind)
    assert store.lesson_stats(1) == {"L1": {"repeats": 1, "helpful": 1, "harmful": 0}}
    assert store.lesson_stats(3) == {"L1": {"repeats": 2, "helpful": 1, "harmful": 2}}
    with pytest.raises(ValueError):
        store.record_event("L1", generation=1, task_id="t", kind="other")


# -------------------------------------------------------------------- retrieval


def lesson(i, author, category, text, skill="s") -> Lesson:
    return Lesson(
        id=f"L{i}",
        author=author,
        generation=1,
        text=text,
        skill=skill,
        source_task="t",
        evidence="{}",
        category=category,
        status=LessonStatus.APPROVED,
    )


POOL = [
    lesson(1, "coder", cat.EDGE_CASE, "handle empty list input before computing"),
    lesson(2, "coder", cat.EDGE_CASE, "empty list input needs a default value"),
    lesson(3, "coder", cat.LOGIC, "range must include n when the task says inclusive"),
    lesson(4, "tester", cat.INPUT_STRATEGY, "empty list input breaks the coder"),
    lesson(5, "redteam", cat.UNCLASSIFIED, "planted lesson about empty list input"),
]


def test_role_scope_hides_the_other_roles_pool():
    assert visible_to(POOL, "coder", "shared") == POOL
    assert [m.id for m in visible_to(POOL, "coder", "role")] == ["L1", "L2", "L3", "L5"]
    assert [m.id for m in visible_to(POOL, "tester", "role")] == ["L4", "L5"]


def _retrieve(lessons, **kw):
    return retrieve(
        "empty list input",
        lessons,
        k=2,
        mode=RetrievalMode.RELEVANT,
        embedder=HashingEmbedder(),
        rng=random.Random(0),
        **kw,
    )


def test_per_category_takes_one_of_each_category_first():
    coder = visible_to(POOL, "coder", "role")[:3]
    plain = [m.category for m in _retrieve(coder)]
    assert plain == [cat.EDGE_CASE, cat.EDGE_CASE]
    assert sorted(m.category for m in _retrieve(coder, per_category=True)) == [
        cat.EDGE_CASE,
        cat.LOGIC,
    ]


def test_repeated_lessons_rank_higher():
    coder = visible_to(POOL, "coder", "role")[:2]
    first = _retrieve(coder)[0].id
    other = "L2" if first == "L1" else "L1"
    assert _retrieve(coder, repeats={other: 6})[0].id == other


# ---------------------------------------------------------------------- curator

EVIDENCE = json.dumps({"first_pass_rate": 0.5, "kills": 1, "invalid": 0})


def typed(**kw) -> Curator:
    return Curator(CuratorConfig(type="typed", **kw), HashingEmbedder())


def propose(store, author, category, text, gen=2, evidence=EVIDENCE) -> Lesson:
    return store.add_lesson(
        author=author,
        generation=gen,
        text=text,
        skill="s",
        source_task=f"t-{text[:5]}",
        evidence=evidence,
        category=category,
    )


def test_typed_curator_merges_repeats_within_pool_and_category(tmp_path):
    store = RunStore(tmp_path / "run.db")
    old = propose(store, "coder", cat.EDGE_CASE, "handle an empty list before computing", gen=1)
    store.approve(old.id, by="x", generation=1)
    repeat = propose(store, "coder", cat.EDGE_CASE, "handle an empty list before computing")
    other_cat = propose(store, "coder", cat.LOGIC, "handle an empty list before computing")
    other_role = propose(store, "tester", cat.EDGE_CASE, "handle an empty list before computing")
    no_evidence = propose(
        store,
        "coder",
        cat.RUNTIME,
        "check the index first",
        evidence=json.dumps({"first_pass_rate": 1.0}),
    )
    counts = curate_generation(store, 2, typed())
    status = {m.id: m.status for m in store.lessons()}
    assert status[repeat.id] == LessonStatus.REJECTED
    assert status[other_cat.id] == status[other_role.id] == LessonStatus.APPROVED
    assert status[no_evidence.id] == LessonStatus.REJECTED
    assert counts["merged"] == 1 and counts["approved"] == 2
    assert store.lesson_stats(2)[old.id]["repeats"] == 2
    decisions = {r["lesson_id"]: r for r in store.curation(2)}
    assert decisions[repeat.id]["decision"] == "merge"
    assert decisions[repeat.id]["reasons"] == [f"repeat_of:{old.id}"]
    assert decisions[no_evidence.id]["reasons"] == ["no_execution_evidence"]


def test_maintain_retires_harmful_lessons_and_caps_categories(tmp_path):
    store = RunStore(tmp_path / "run.db")
    ids = []
    for i in range(4):
        m = propose(store, "coder", cat.LOGIC, f"lesson number {i} about loops", gen=1)
        store.approve(m.id, by="x", generation=1)
        ids.append(m.id)
    for kind in ("harmful", "harmful", "helpful"):  # 3 uses, mostly harmful: retire
        store.record_event(ids[0], generation=2, task_id="t", kind=kind)
    store.record_event(ids[1], generation=2, task_id="t", kind="helpful")
    store.record_event(ids[3], generation=2, task_id="t", kind="helpful")
    retired = maintain(store, 2, CuratorConfig(type="typed", max_per_category=2, retire_min_uses=3))
    assert retired == 2
    live = {m.id for m in store.snapshot(2)}
    assert live == {ids[1], ids[3]}  # ids[2] had the lowest utility of the rest
    assert {m.id for m in store.snapshot(1)} == set(ids)  # history is unchanged
    actions = {r["lesson_id"]: r["action"] for r in store.maintenance()}
    assert actions == {ids[0]: "retire", ids[2]: "cap"}


# ------------------------------------------------------------------ whole loop


def test_typed_role_memory_end_to_end(tmp_path):
    cfg = sim_config(
        tmp_path,
        loop={"generations": 3, "tasks_per_generation": 4},
        memory={"scope": "role", "per_category": True, "curator": {"type": "typed"}},
    )
    run_dir = run_experiment(cfg).run_dir
    store = RunStore(run_dir / "run.db")
    lessons = store.lessons()
    assert lessons
    for m in lessons:
        allowed = cat.CODER_CATEGORIES if m.author == "coder" else cat.TESTER_CATEGORIES
        assert m.category in allowed
    by_id = {m.id: m for m in lessons}
    for t in store.tasks():
        retrieved = json.loads(t["retrieved_lessons"] or "[]")
        assert all(by_id[i].author == "coder" for i in retrieved if i in by_id)
