"""Re-ranking, per-role memory pools, and the retrieval evaluation (labels + offline scores)."""

import json
import random

import pytest

from capylab.config import RetrievalMode
from capylab.eval.frozen_memory import FrozenMemory
from capylab.eval.heldout import HeldoutProblem
from capylab.eval.paired import Pair
from capylab.eval.retrieval_eval import (
    Method,
    compare,
    evaluate,
    label_relevance,
    load_labels,
    save_labels,
    table,
)
from capylab.memory.retrieval import HashingEmbedder, bm25_scores, retrieve
from capylab.schemas import Lesson
from capylab.tracing import Tracer
from tests.test_condition_c import CFG, GOOD, PROBLEM, Script


def L(i, text, author="coder", skill="general"):
    return Lesson(
        id=f"L{i}",
        author=author,
        generation=1,
        text=text,
        skill=skill,
        source_task="t",
        evidence="{}",
    )


LESSONS = [
    L(1, "Sort the intervals by start time before merging them.", skill="intervals"),
    L(2, "Use a prefix sum array to answer range sum queries quickly.", skill="prefix_sum"),
    L(3, "Probe with an interval that touches the previous one at a single point.", "tester"),
    L(4, "Read all input at once with stdin.split() for speed.", skill="io"),
    L(5, "Test range queries where the left end equals the right end.", "tester"),
]


def test_bm25_prefers_documents_sharing_rare_query_words():
    docs = ["merge overlapping intervals", "binary search on answers", "intervals intervals graph"]
    scores = bm25_scores("merge the intervals", docs)
    assert scores[0] > scores[2] > scores[1] == 0.0


def _retrieve(query, rerank="none", authors=None, k=2, candidates=10):
    return [
        x.id
        for x in retrieve(
            query,
            LESSONS,
            k=k,
            mode=RetrievalMode.RELEVANT,
            embedder=HashingEmbedder(),
            rng=random.Random(0),
            rerank=rerank,
            candidates=candidates,
            authors=authors,
        )
    ]


def test_rerank_only_reorders_the_candidates_and_authors_filter_the_pool():
    query = "merge intervals sorted by start time"
    plain = _retrieve(query, k=5)
    assert plain[0] == "L1"
    # with one candidate, re-ranking cannot bring in anything the embedder did not pick
    assert _retrieve(query, "bm25", k=1, candidates=1) == plain[:1]
    assert set(_retrieve(query, "rrf", k=3, candidates=3)) == set(plain[:3])
    assert _retrieve(query, authors=("tester",), k=5) == [i for i in plain if i in ("L3", "L5")]
    with pytest.raises(ValueError, match="unknown rerank"):
        _retrieve(query, "magic")


def test_by_role_pools_give_each_role_its_own_lessons():
    shared = FrozenMemory(LESSONS, k=2, seed=1).for_roles("p", "range sum queries")
    assert shared["coder"] == shared["tester"]
    by_role = FrozenMemory(LESSONS, k=2, seed=1, pools="by_role").for_roles("p", "range queries")
    assert {x.author for x in by_role["coder"]} == {"coder"}
    assert {x.author for x in by_role["tester"]} == {"tester"}
    muted = FrozenMemory(LESSONS, k=2, pools="by_role", tester_reads=False).for_roles("p", "x")
    assert muted["tester"] == []


def test_paired_prompts_follow_the_role_pools(tmp_path, sandbox):
    coder_only = L(8, "Double the value by adding it to itself.", skill="arith")
    tester_only = L(9, "Probe with zero and negative numbers.", "tester", skill="edge_cases")
    memory = FrozenMemory([coder_only, tester_only], k=1, seed=1, pools="by_role")
    script = Script({"code": GOOD}, {"reference": GOOD, "inputs": [[1], [3]]})
    trace = Tracer(tmp_path / "t.jsonl", "r")
    row = Pair(CFG, script, sandbox, trace, PROBLEM, memory=memory).run()
    coder_prompt, tester_prompt = script.seen
    assert coder_only.text in coder_prompt and tester_only.text not in coder_prompt
    assert tester_only.text in tester_prompt and coder_only.text not in tester_prompt
    assert row["memory_ids_by_role"] == {"coder": ["L8"], "tester": ["L9"]}


PROBLEMS = [
    HeldoutProblem(
        task_id="a",
        prompt="Merge overlapping intervals.",
        entry_point="solve",
        canonical_solution="",
        inputs=[],
    ),
    HeldoutProblem(
        task_id="b",
        prompt="Answer range sum queries.",
        entry_point="solve",
        canonical_solution="",
        inputs=[],
    ),
    HeldoutProblem(
        task_id="c", prompt="Print hello.", entry_point="solve", canonical_solution="", inputs=[]
    ),
]


def test_labelling_reads_chunks_and_ignores_unknown_ids():
    script = Script(
        {"relevant": ["L1", "L3", "nope"]}, {"relevant": ["L3"]},  # a: L3 is not in chunk 2
        {"relevant": ["L2"]}, {"relevant": ["L5", "L1"]},  # b: L1 is not in chunk 2
        {"relevant": []}, {"relevant": []},  # c
    )  # fmt: skip
    labels = label_relevance(PROBLEMS, LESSONS, script, chunk=3)
    assert {i for i, v in labels["a"].items() if v} == {"L1", "L3"}
    assert {i for i, v in labels["b"].items() if v} == {"L2", "L5"}
    assert not any(labels["c"].values())
    assert "Merge overlapping intervals." in script.seen[0] and "[L4]" not in script.seen[0]


LABELS = {
    "a": {x.id: x.id in ("L1", "L3") for x in LESSONS},
    "b": {x.id: x.id in ("L2", "L5") for x in LESSONS},
    "c": {x.id: False for x in LESSONS},
}


def test_evaluate_scores_shown_lessons_against_the_labels(tmp_path):
    result = evaluate(PROBLEMS, LESSONS, LABELS, Method("hashing"), k=2, seed=0)
    both, coder = result["both"], result["coder"]
    assert both["problems"] == 3 and both["coverage"] == pytest.approx(2 / 3, abs=1e-3)
    assert 0 < both["hit_at_k"] <= both["coverage"]
    assert 0 <= both["precision_at_k"] <= 1 and 0 <= both["recall_at_k"] <= 1
    per_role = evaluate(PROBLEMS, LESSONS, LABELS, Method("r", pools="by_role"), k=1, seed=0)
    assert per_role["tester"]["coverage"] == pytest.approx(2 / 3, abs=1e-3)
    assert coder["coverage"] == both["coverage"]  # shared: every role sees the whole pool
    out = compare(PROBLEMS, LESSONS, LABELS, k=2)
    assert any("skipped" in r for r in out) or all("both" in r for r in out)
    assert "word match (hashing)" in table(out)
    save_labels(tmp_path / "l.json", LABELS, dict(memory_run="r"))
    assert load_labels(tmp_path / "l.json") == (LABELS, {"memory_run": "r"})
    json.dumps(out)


def test_summary_query_picks_lessons_and_is_not_shown_to_agents(tmp_path, sandbox):
    from capylab.memory.query import parse_query

    assert parse_query('{"query": " prefix sums "}') == "prefix sums"
    assert parse_query("no json") is None
    doubling = L(8, "Double the value by adding it to itself.", skill="arith")
    other = L(9, "Merge sorted intervals by start time.", skill="intervals")
    memory = FrozenMemory([other, doubling], k=1, seed=1, query="summary")
    script = Script(
        {"query": "double value adding itself arithmetic"},
        {"code": GOOD},
        {"reference": GOOD, "inputs": [[1], [3]]},
    )
    trace = Tracer(tmp_path / "t.jsonl", "r")
    row = Pair(CFG, script, sandbox, trace, PROBLEM, memory=memory).run()
    query_prompt, coder_prompt, _ = script.seen
    assert "Do not solve it" in query_prompt and PROBLEM.prompt in query_prompt
    assert row["memory_ids"] == ["L8"] and row["memory_query"].startswith("double value")
    assert "arithmetic" not in coder_prompt and doubling.text in coder_prompt
    assert row["calls"][0]["role"] == "query"


def test_summary_query_falls_back_to_the_statement_on_a_bad_reply(tmp_path, sandbox):
    memory = FrozenMemory([L(8, "Double x.", skill="arith")], k=1, seed=1, query="summary")
    script = Script("not json", {"code": GOOD}, {"reference": GOOD, "inputs": [[1], [3]]})
    row = Pair(
        CFG, script, sandbox, Tracer(tmp_path / "t.jsonl", "r"), PROBLEM, memory=memory
    ).run()
    assert row["memory_query"] == PROBLEM.prompt and row["memory_ids"] == ["L8"]


def test_retrieval_eval_uses_summaries_when_given():
    queries = {"a": "merge intervals sorted start", "b": "prefix sum range queries"}
    with pytest.raises(ValueError, match="summary query"):
        evaluate(PROBLEMS, LESSONS, LABELS, Method("s", query="summary"))
    result = evaluate(PROBLEMS, LESSONS, LABELS, Method("s", query="summary"), k=1, queries=queries)
    assert result["both"]["hit_at_k"] == pytest.approx(2 / 3, abs=1e-3)
    names = [r["method"]["name"] for r in compare(PROBLEMS, LESSONS, LABELS, queries=queries)]
    assert "word match, summary query" in names


def test_llm_rerank_picks_from_candidates_in_the_paired_run(tmp_path, sandbox):
    lessons = [L(i, f"Lesson number {i} about doubling values.", skill="arith") for i in range(6)]
    memory = FrozenMemory(lessons, k=2, seed=1, rerank="llm", candidates=5)
    script = Script(
        {"ids": ["L4", "nope", "L4", "L1"]},  # unknown and repeated ids are dropped
        {"code": GOOD},
        {"reference": GOOD, "inputs": [[1], [3]]},
    )
    row = Pair(
        CFG, script, sandbox, Tracer(tmp_path / "t.jsonl", "r"), PROBLEM, memory=memory
    ).run()
    assert row["memory_ids"] == ["L4", "L1"] and row["calls"][0]["role"] == "pick"
    assert "Choose at most 2" in script.seen[0] and script.seen[0].count("Lesson number") == 5
    with pytest.raises(ValueError, match="needs a model"):
        _retrieve("x", "llm")


def test_llm_picks_feed_retrieval_eval():
    from capylab.eval.retrieval_eval import llm_picks

    script = Script({"ids": ["L1", "L3"]}, {"ids": ["L2"]}, {"ids": []})
    method = Method("m", "hashing", "llm", 5)
    picks = llm_picks(PROBLEMS, LESSONS, script, method, k=2)
    assert picks["a"] == {"coder": ["L1", "L3"], "tester": ["L1", "L3"]}
    assert picks["c"]["coder"] == []  # the model chose none: nothing is shown
    result = evaluate(PROBLEMS, LESSONS, LABELS, method, k=2, picks=picks)
    assert result["both"]["precision_at_k"] == pytest.approx(1.0)  # a: 2/2, b: 1/1, c: none
    from capylab.memory.query import parse_picks

    assert [x.id for x in parse_picks("not json", LESSONS, 2)] == ["L1", "L2"]


def test_oracle_mode_shows_the_labelled_relevant_lessons(tmp_path, sandbox):
    from capylab.config import PairedMemory

    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"labels": {"p": {"L1": True, "L3": True, "L2": False}}}))
    oracle = {"p": {"L1", "L3"}}
    memory = FrozenMemory(LESSONS, k=4, mode="oracle", oracle=oracle, pools="by_role", seed=1)
    shown = memory.for_roles("p#2", "ignored")  # attempts share the problem's labels
    assert [x.id for x in shown["coder"]] == ["L1"] and [x.id for x in shown["tester"]] == ["L3"]
    assert memory.for_roles("other", "x") == {"coder": [], "tester": []}
    with pytest.raises(ValueError, match="memory-labels"):
        FrozenMemory.from_config(PairedMemory(run=str(tmp_path), generation=0, mode="oracle"), 1)
    script = Script({"code": GOOD}, {"reference": GOOD, "inputs": [[1], [3]]})
    shared = FrozenMemory(
        [L(1, "Double the input value.", skill="arith")], mode="oracle", oracle={"p": {"L1"}}
    )
    row = Pair(
        CFG, script, sandbox, Tracer(tmp_path / "t.jsonl", "r"), PROBLEM, memory=shared
    ).run()
    assert row["memory_ids"] == ["L1"] and "Double the input value." in script.seen[0]
