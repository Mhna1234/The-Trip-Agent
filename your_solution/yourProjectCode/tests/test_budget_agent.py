import json

import pytest

from trip_team.agents import budget
from trip_team.config import SOLUTION_DIR
from trip_team.core.feasibility import analyze
from trip_team.core.protocol import BudgetAssessment
from trip_team.core.review import assemble_plan
from trip_team.core.world import load_scenario_model

STAGE3_BUDGET = SOLUTION_DIR / "stage3-agents" / "budget"


def assessment(**overrides):
    base = {
        "lodging_ils": 5100,
        "transport_ils": 1300,
        "activities_ils": 9000,
        "other_ils": 100,
        "preferred_destinations": ["ETH"],
        "rationale": "x",
    }
    return BudgetAssessment(**(base | overrides))


def s2_floors():
    return budget.destination_floors(load_scenario_model("s2"))


def test_floors_are_computed_by_code_for_every_allowed_destination():
    scenario = load_scenario_model("s2")
    floors = budget.destination_floors(scenario)
    assert set(floors) == set(scenario.destinations_allowed)
    cheapest = analyze(scenario)
    eilat = floors[cheapest.plan["destination"]]
    assert eilat["feasible"] and eilat["floor_total"] == cheapest.cost.total
    assert eilat["slack_ils"] == scenario.group_budget_ils - cheapest.cost.total
    assert set(eilat["personal_headroom_ils"]) == {"ran"}
    blocked = [f for f in floors.values() if not f["feasible"]]
    assert all(f["blocked_by"] for f in blocked)


def test_a_sound_allocation_has_no_problems():
    scenario = load_scenario_model("s2")
    floors = s2_floors()
    floor = floors["ETH"]["floor_by_category"]
    sound = assessment(
        lodging_ils=floor["lodging"],
        transport_ils=floor["transport"],
        activities_ils=1000,
        other_ils=floor["documents"] + floor["local_transport"],
    )
    assert budget.check_assessment(scenario, sound, floors) == []


@pytest.mark.parametrize(
    "overrides,expected_text",
    [
        ({"activities_ils": -1}, "negative"),
        ({"activities_ils": 99999}, "exceeds the group budget"),
        ({"preferred_destinations": []}, "must not be empty"),
        ({"preferred_destinations": ["ETH", "LON"]}, "not feasible"),
        ({"lodging_ils": 1}, "lodging is below"),
        ({"transport_ils": 1}, "transport is below"),
    ],
)
def test_unrealistic_allocations_are_caught(overrides, expected_text):
    scenario = load_scenario_model("s2")
    floors = s2_floors()
    problems = budget.check_assessment(scenario, assessment(**overrides), floors)
    assert any(expected_text in p.explanation for p in problems), overrides
    assert all(p.constraint_id == "allocation" and p.repair_owner == "budget" for p in problems)


def test_assessment_prompt_carries_only_scenario_and_floors(scripted_llm):
    scenario = load_scenario_model("s2")
    llm = scripted_llm(assessment())
    result = budget.assess_budget(scenario, llm, s2_floors())
    assert result == assessment() and len(llm.calls) == 1
    sent = llm.calls[0]
    assert sent["model"] is BudgetAssessment
    data = json.loads(sent["user"])
    assert data["scenario"]["group_budget_ils"] == 17500
    assert "destination_floors" in data
    assert "אתה סוכן התקציב" in sent["system"]


def test_a_veto_sends_the_problems_and_the_previous_answer_back(scripted_llm):
    scenario = load_scenario_model("s2")
    floors = s2_floors()
    bad = assessment(activities_ils=99999)
    problems = budget.check_assessment(scenario, bad, floors)
    llm = scripted_llm(assessment())
    budget.assess_budget(scenario, llm, floors, previous=bad, violations=problems)
    second = llm.calls[0]["user"]
    assert "תיקון נדרש" in second and "exceeds the group budget" in second
    assert '"activities_ils": 99999' in second


def test_floors_show_that_s4_has_no_feasible_destination():
    floors = budget.destination_floors(load_scenario_model("s4"))
    assert not any(info["feasible"] for info in floors.values())
    assert any(r["code"] == "budget_group" for f in floors.values() for r in f["blocked_by"])


def test_review_approves_an_affordable_plan_and_vetoes_an_unaffordable_one():
    s2 = load_scenario_model("s2")
    assert budget.review(s2, analyze(s2).plan).status == "approved"

    s4 = load_scenario_model("s4")
    expensive = analyze(s4, {"budget"}).plan
    verdict = budget.review(s4, expensive, "p7")
    assert verdict.status == "rejected" and verdict.proposal_id == "p7"
    assert verdict.violations[0].constraint_id == "group_budget"
    assert verdict.violations[0].expected_value == 17000


def test_review_ignores_problems_outside_the_budget_domain():
    s2 = load_scenario_model("s2")
    plan = analyze(s2).plan
    plan["transport"] = plan["transport"][:1]  # a logistics problem, not a money problem
    assert budget.review(s2, plan).status == "approved"


def test_assembled_plan_is_reviewed_like_any_other():
    s2 = load_scenario_model("s2")
    assert budget.review(s2, assemble_plan(s2, analyze(s2).plan)).status == "approved"


def test_agent_md_contains_the_prompt_that_is_actually_used():
    agent_md = (STAGE3_BUDGET / "agent.md").read_text(encoding="utf-8")
    assert budget.PROMPT_PATH.read_text(encoding="utf-8").strip() in agent_md


def test_saved_stage3_files_are_the_real_standalone_test():
    test_input = json.loads((STAGE3_BUDGET / "test_input.json").read_text(encoding="utf-8"))
    test_output = json.loads((STAGE3_BUDGET / "test_output.json").read_text(encoding="utf-8"))
    scenario = load_scenario_model(test_input["scenario"]["id"])
    saved = BudgetAssessment.model_validate(test_output["assessment"])
    assert test_input["destination_floors"] == budget.destination_floors(scenario)
    assert budget.check_assessment(scenario, saved, test_input["destination_floors"]) == []
    assert test_output["open_violations"] == []
