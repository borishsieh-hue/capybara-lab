import json

from capylab.eval.frozen_memory import FrozenMemory, load_snapshot
from capylab.memory.store import RunStore
from capylab.memory.translate import translate_memory
from tests.test_condition_c import Script

GOOD = {
    "lessons": [
        {
            "text": "When nodes have an outgoing-edge limit, enforce the limit per node while "
            "building the graph, because otherwise extra edges create false paths.",
            "skill": "edge_limit",
        }
    ]
}


def _memory(tmp_path):
    run = tmp_path / "mem"
    run.mkdir()
    store = RunStore(run / "run.db")
    for author, text in (
        ("tester", "When nodes have an edge limit, test a node with many edges, because ..."),
        ("tester", "When strings may be empty, test the empty string, because ..."),
        ("coder", "When sums repeat, use prefix sums, because each query is O(1)."),
    ):
        lesson = store.add_lesson(
            author=author, generation=1, text=text, skill="s", source_task="t", evidence="{}"
        )
        store.approve(lesson.id, by="stream", generation=1)
    store.record_generation(
        dict(generation=1, status="complete", valid_tasks=1, invalid_tasks=0, end_reason="x")
    )
    store.close()
    return run


def test_translation_adds_coder_lessons_to_a_copy(tmp_path):
    src = _memory(tmp_path)
    script = Script(GOOD, {"lessons": []})  # the second tester lesson has nothing to act on
    out = tmp_path / "translated"
    summary = translate_memory(src, 1, out, script)
    assert summary == dict(source=str(src), generation=1, tester_lessons=2, added=1, skipped=1)
    assert len(load_snapshot(src, 1)) == 3  # the original is unchanged
    lessons = load_snapshot(out, 1)
    added = [x for x in lessons if "translated_from" in x.evidence]
    assert len(lessons) == 4 and len(added) == 1 and added[0].author == "coder"
    assert json.loads(added[0].evidence)["translated_from"].startswith("L")
    assert all("PROGRAMMER" in m for m in script.seen)  # lesson order follows the ids
    assert any("edge limit" in m for m in script.seen)
    coder_pool = FrozenMemory(lessons, k=4, pools="by_role").for_roles("p", "edge limit")["coder"]
    assert added[0] in coder_pool
