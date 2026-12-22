import copy
import json

from trip_team.config import FORMAT_DIR
from trip_team.core.oracle import (
    category,
    check_final_plan,
    check_plan,
    check_trace,
    structure_problems,
)


def _example(name):
    return json.loads((FORMAT_DIR / name).read_text(encoding="utf-8"))


def _plan():
    return _example("example_trip_plan.json")


def _scenario():
    return _example("example_scenario.json")


def test_official_example_plan_passes_the_gate():
    fails, _, computed = check_final_plan("s0", _plan(), _scenario())
    assert fails == []
    assert computed["total"] == _plan()["budget"]["total"]


def test_official_example_trace_passes():
    fails, _ = check_trace("s0", _example("example_trace.json"), "feasible", _scenario())
    assert fails == []


def test_validator_does_not_mutate_the_callers_plan():
    plan = _plan()
    before = copy.deepcopy(plan)
    check_plan("s0", plan, _scenario())
    assert plan == before
    assert "_computed" not in plan


def test_missing_required_field_is_a_schema_problem():
    plan = _plan()
    del plan["status"]
    assert any(p.startswith("schema:") for p in structure_problems(plan))


def test_internal_top_level_field_is_reported_as_leak():
    plan = _plan()
    plan["summary"] = "internal reasoning"
    plan["_computed"] = {"total": 1}
    problems = structure_problems(plan)
    assert "leak: unexpected field summary" in problems
    assert "leak: unexpected field _computed" in problems


def test_internal_nested_field_is_reported_as_leak():
    plan = _plan()
    plan["days"][0]["items"][0]["reasoning"] = "because"
    assert any(p.startswith("leak:") and "reasoning" in p for p in structure_problems(plan))


def test_leak_blocks_the_gate_before_the_validator_runs():
    plan = _plan()
    plan["summary"] = "x"
    fails, warns, computed = check_final_plan("s0", plan, _scenario())
    assert fails and computed is None and warns == []


def test_invented_activity_id_is_caught_as_grounding_failure():
    plan = _plan()
    plan["days"][0]["items"][0]["activity_id"] = "A-ETH-99"
    fails, _, _ = check_final_plan("s0", plan, _scenario())
    assert any(category(f) == "grounding" for f in fails)


def test_wrong_budget_total_is_a_budget_failure():
    plan = _plan()
    plan["budget"]["total"] += 100
    fails, _, _ = check_final_plan("s0", plan, _scenario())
    assert any(category(f) == "budget" for f in fails)


def test_alternative_relaxation_must_use_official_values():
    plan = {
        "scenario_id": "s0",
        "status": "infeasible",
        "violated_constraints": ["x"],
        "question_for_human": "y?",
        "alternatives": [{"relaxes": ["bogus"]}, {"relaxes": ["budget"]}],
    }
    assert structure_problems(plan)


def test_alternative_with_internal_field_is_a_leak():
    plan = {
        "scenario_id": "s0",
        "status": "infeasible",
        "alternatives": [{"relaxes": ["budget"], "notes": "internal"}],
    }
    assert "leak: unexpected field alternatives/0/notes" in structure_problems(plan)


def test_trace_with_extra_field_is_a_leak():
    trace = _example("example_trace.json")
    trace[0]["tokens"] = 123
    fails, _ = check_trace("s0", trace, "feasible", _scenario())
    assert any(f.startswith("leak:") for f in fails)


def test_trace_with_more_than_three_rounds_fails():
    trace = _example("example_trace.json")
    trace[-1]["round"] = 4
    fails, _ = check_trace("s0", trace, "feasible", _scenario())
    assert any("סבב 4" in f for f in fails)


def test_infeasible_trace_without_escalate_fails():
    fails, _ = check_trace("s0", _example("example_trace.json"), "infeasible", _scenario())
    assert any("escalate" in f for f in fails)
