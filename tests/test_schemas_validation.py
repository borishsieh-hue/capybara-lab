import pytest
from pydantic import ValidationError

from capylab.schemas import AttackTests, CoderSolution, TaskSpec
from capylab.validation import jaccard, validate_attack, validate_solution, validate_task


def test_skills_are_normalised(task):
    assert task.target_skills == ["empty_input", "parsing"]


def test_unknown_param_type_rejected(task):
    data = task.model_dump()
    data["params"] = [{"name": "text", "type": "tuple"}]
    with pytest.raises(ValidationError):
        TaskSpec.model_validate(data)


def test_keyword_param_name_rejected(task):
    data = task.model_dump()
    data["params"] = [{"name": "class", "type": "str"}]
    with pytest.raises(ValidationError):
        TaskSpec.model_validate(data)


def test_extra_fields_forbidden(task):
    data = task.model_dump()
    data["expected_outputs"] = [1]
    with pytest.raises(ValidationError):
        TaskSpec.model_validate(data)


def test_valid_task_passes(task):
    assert (
        validate_task(task, difficulty_range=(1, 3), known_lesson_ids=set(), past_descriptions=[])
        == []
    )


def test_difficulty_out_of_range(task):
    errs = validate_task(
        task, difficulty_range=(4, 6), known_lesson_ids=set(), past_descriptions=[]
    )
    assert any("difficulty" in e for e in errs)


def test_unknown_memory_citation(task):
    task = task.model_copy(update={"builds_on_memory": ["Lnope"]})
    errs = validate_task(
        task, difficulty_range=(1, 3), known_lesson_ids={"Lyes"}, past_descriptions=[]
    )
    assert any("Lnope" in e for e in errs)


def test_example_type_mismatch(task):
    data = task.model_dump()
    data["examples"][0]["args"] = [12]
    t = TaskSpec.model_validate(data)
    errs = validate_task(t, difficulty_range=(1, 3), known_lesson_ids=set(), past_descriptions=[])
    assert any("should be str" in e for e in errs)


def test_reference_must_define_function(task):
    t = task.model_copy(update={"reference_solution": "def other(text):\n    return 0.0\n"})
    errs = validate_task(t, difficulty_range=(1, 3), known_lesson_ids=set(), past_descriptions=[])
    assert any("parse_money" in e for e in errs)


def test_duplicate_task_rejected(task):
    past = [f"{task.title} {task.description}"]
    errs = validate_task(
        task, difficulty_range=(1, 3), known_lesson_ids=set(), past_descriptions=past
    )
    assert any("duplicate" in e for e in errs)


def test_jaccard_bounds():
    assert jaccard("a b c", "a b c") == 1.0
    assert jaccard("a b", "c d") == 0.0
    assert jaccard("", "x") == 0.0


def test_solution_citations_checked(task):
    sol = CoderSolution(code="def parse_money(text):\n    return 0.0\n", cited_lessons=["Lghost"])
    assert any("Lghost" in e for e in validate_solution(sol, task, {"Lreal"}))


def test_solution_syntax_error_reported(task):
    sol = CoderSolution(code="def parse_money(text)\n    return 0.0\n")
    assert any("does not parse" in e for e in validate_solution(sol, task, set()))


def test_attack_arity_and_targets(task):
    errs = validate_attack(AttackTests(inputs=[["$1"], ["a", "b"]], targets=["x"]), task)
    assert any("expected 1 arguments" in e for e in errs)
    assert any("targets" in e for e in errs)
