from trip_team.core.oracle import check_final_plan, check_trace
from trip_team.core.protocol import (
    BudgetAssessment,
    HumanQuestion,
    ItineraryProposal,
    LogisticsProposal,
)
from trip_team.graph import run_scenario

EVERYONE = ["noa", "dana", "itai", "ran", "yael"]


def budget_answer(**overrides):
    base = {
        "lodging_ils": 5040,
        "transport_ils": 1200,
        "activities_ils": 1000,
        "other_ils": 0,
        "preferred_destinations": ["ETH"],
        "rationale": "אילת זולה",
    }
    return BudgetAssessment(**(base | overrides))


def logistics_answer():
    return LogisticsProposal(destination="ETH", tradeoffs=[], rationale="אילת")


def itinerary_answer(date="2027-03-12", activity="A-ETH-01", start="09:00", end="12:00"):
    item = {"activity_id": activity, "start": start, "end": end, "traveler_ids": EVERYONE}
    return ItineraryProposal(days=[{"date": date, "items": [item]}], tradeoffs=[], rationale="יום")


def closed_on_saturday():
    return itinerary_answer(date="2027-03-13", activity="A-ETH-08", start="10:00", end="12:00")


def check_outputs(state):
    plan, trace = state["result"]["plan"], state["trace"]
    failures, _, _ = check_final_plan("s2" if "alternatives" not in plan else "s4", plan)
    status = state["result"]["status"]
    trace_failures, _ = check_trace(plan["scenario_id"], trace, status)
    assert failures == [] and trace_failures == []
    assert [e["step"] for e in trace] == list(range(1, len(trace) + 1))


def test_clean_run_needs_one_call_per_specialist(scripted_llm):
    llm = scripted_llm(budget_answer(), logistics_answer(), itinerary_answer())
    state = run_scenario("s2", llm)
    assert state["result"]["status"] == "feasible" and len(llm.calls) == 3
    check_outputs(state)
    trace = state["trace"]
    assert {e["agent"] for e in trace} == {"travel_agent", "budget", "logistics", "itinerary"}
    assert trace[-1]["agent"] == "travel_agent" and trace[-1]["action"] == "approve"
    assert {e["round"] for e in trace} == {1}


def test_a_veto_is_routed_back_to_its_owner_and_fixed_in_round_two(scripted_llm):
    answers = (budget_answer(), logistics_answer(), closed_on_saturday(), itinerary_answer())
    llm = scripted_llm(*answers)
    state = run_scenario("s2", llm)
    check_outputs(state)
    actions = [(e["agent"], e["action"], e["round"]) for e in state["trace"]]
    assert ("travel_agent", "veto", 1) in actions
    assert ("travel_agent", "revise", 2) in actions
    assert ("itinerary", "revise", 2) in actions
    assert "תיקון נדרש" in llm.calls[3]["user"] and "A-ETH-08" in llm.calls[3]["user"]
    assert len(llm.calls) == 4  # budget and logistics were not asked again


def test_a_bad_budget_answer_is_vetoed_before_logistics_runs(scripted_llm):
    llm = scripted_llm(
        budget_answer(activities_ils=99999),
        budget_answer(),
        logistics_answer(),
        itinerary_answer(),
    )
    state = run_scenario("s2", llm)
    check_outputs(state)
    first_five = [(e["agent"], e["action"]) for e in state["trace"][:5]]
    assert ("budget", "veto") in first_five and ("logistics", "propose") not in first_five


def test_after_three_rounds_the_team_escalates_with_the_legal_skeleton(scripted_llm):
    bad = closed_on_saturday
    llm = scripted_llm(budget_answer(), logistics_answer(), bad(), bad(), bad())
    state = run_scenario("s2", llm)
    check_outputs(state)
    plan, trace = state["result"]["plan"], state["trace"]
    assert max(e["round"] for e in trace) == 3 and len(llm.calls) == 5
    assert trace[-1]["action"] == "escalate"
    assert "days" not in plan and plan["tradeoffs"][-1]["reason"].startswith("אחרי 3 סבבים")


def test_infeasible_scenario_escalates_with_validated_alternatives(scripted_llm):
    llm = scripted_llm(HumanQuestion(question_for_human="איזה אילוץ משחררים?"))
    state = run_scenario("s4", llm)
    check_outputs(state)
    plan = state["result"]["plan"]
    assert state["result"]["status"] == "infeasible" and len(llm.calls) == 1
    assert len(plan["alternatives"]) >= 2 and plan["violated_constraints"]
    assert plan["question_for_human"] == "איזה אילוץ משחררים?"
    actions = [e["action"] for e in state["trace"]]
    assert "veto" in actions and actions[-1] == "escalate"
    assert {e["agent"] for e in state["trace"]} >= {"travel_agent", "budget", "logistics"}
