import datetime as dt

from trip_team.core.feasibility import alternatives, analyze
from trip_team.core.oracle import check_final_plan, check_trace
from trip_team.core.protocol import (
    BudgetAssessment,
    HumanQuestion,
    ItineraryProposal,
    LogisticsProposal,
)
from trip_team.core.tools import runnable_activities, trip_window
from trip_team.core.world import catalog, load_scenario_model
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


def one_activity(date, activity, start, end, ids=EVERYONE):
    item = {"activity_id": activity, "start": start, "end": end, "traveler_ids": ids}
    return ItineraryProposal(days=[{"date": date, "items": [item]}], tradeoffs=[], rationale="יום")


def full_itinerary(scenario_id="s2", relaxed=()):
    """A valid schedule: the cheapest easy activity that fits, on every day that has one."""
    scenario = load_scenario_model(scenario_id)
    skeleton = analyze(scenario, relaxed).plan
    start, _, nights = trip_window(scenario)
    days = []
    for n in range(nights + 1):
        date = start + dt.timedelta(days=n)
        windows = runnable_activities(skeleton, scenario, date)
        activities = catalog().activities
        easy = [
            activities[i]
            for i in windows
            if activities[i]["steps"] <= 10 and activities[i]["category"] != "food"
        ]
        if easy:
            pick = min(easy, key=lambda a: (a["price_pp"], a["id"]))
            begin = windows[pick["id"]][0]
            minutes = int(begin[:2]) * 60 + int(begin[3:]) + pick["duration_min"]
            item = {
                "activity_id": pick["id"],
                "start": begin,
                "end": f"{minutes // 60:02d}:{minutes % 60:02d}",
                "traveler_ids": skeleton["traveler_ids"],
            }
            days.append({"date": str(date), "items": [item]})
    return ItineraryProposal(days=days, tradeoffs=[], rationale="יום")


def itinerary_answer():
    return full_itinerary()


def closed_on_saturday():
    return one_activity("2027-03-13", "A-ETH-08", "10:00", "12:00")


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


def test_after_three_rounds_the_team_escalates_and_writes_no_plan(scripted_llm):
    bad = closed_on_saturday
    llm = scripted_llm(budget_answer(), logistics_answer(), bad(), bad(), bad())
    state = run_scenario("s2", llm)
    trace = state["trace"]
    assert state["result"] == {"status": "escalated", "plan": None}
    assert max(e["round"] for e in trace) == 3 and len(llm.calls) == 5
    assert trace[-1]["agent"] == "travel_agent" and trace[-1]["action"] == "escalate"
    assert [e["action"] for e in trace].count("approve") == 0


def test_an_empty_itinerary_is_not_a_finished_trip(scripted_llm):
    empty = ItineraryProposal(days=[], tradeoffs=[], rationale="x")
    llm = scripted_llm(budget_answer(), logistics_answer(), empty, itinerary_answer())
    state = run_scenario("s2", llm)
    check_outputs(state)
    vetoes = [e for e in state["trace"] if e["action"] == "veto"]
    assert vetoes and vetoes[0]["agent"] == "travel_agent" and vetoes[0]["round"] == 1
    assert len(state["result"]["plan"]["days"]) == 5  # every trip date is listed


def s4_alternative_answers():
    """One itinerary per alternative, in the order the planner returns them."""
    scenario = load_scenario_model("s4")
    return [full_itinerary("s4", found.relaxed) for found in alternatives(scenario)]


def too_early_eth_alternative():
    return one_activity("2027-03-08", "A-ETH-01", "07:00", "10:00")


def test_infeasible_scenario_escalates_with_complete_validated_alternatives(scripted_llm):
    question = HumanQuestion(question_for_human="איזה אילוץ משחררים?")
    llm = scripted_llm(*s4_alternative_answers(), question)
    state = run_scenario("s4", llm)
    check_outputs(state)
    plan, trace = state["result"]["plan"], state["trace"]
    assert state["result"]["status"] == "infeasible" and len(llm.calls) == 5
    assert plan["violated_constraints"]
    assert plan["question_for_human"] == question.question_for_human
    assert len(plan["alternatives"]) == 4
    for alternative in plan["alternatives"]:
        assert alternative["transport"] and alternative["lodging"] and alternative["relaxes"]
        assert len(alternative["days"]) == 5 and alternative["budget"]["total"] > 0
        assert any(day["items"] for day in alternative["days"])
        assert alternative["tradeoffs"][0]["issue"]  # what the relaxation means, from the plan
    by_relax = {tuple(a["relaxes"]): a for a in plan["alternatives"]}
    over = by_relax[("budget",)]["budget"]["total"] - 17000
    assert over > 0 and f"{over:,.0f}" in by_relax[("budget",)]["tradeoffs"][0]["reason"]
    assert trace[-1]["action"] == "escalate" and "approve" not in {e["action"] for e in trace}
    assert {e["agent"] for e in trace} >= {"travel_agent", "budget", "logistics", "itinerary"}


def test_a_bad_alternative_itinerary_is_vetoed_and_revised_within_three_rounds(scripted_llm):
    too_early = too_early_eth_alternative()
    answers = s4_alternative_answers()
    llm = scripted_llm(too_early, *answers, HumanQuestion(question_for_human="?"))
    state = run_scenario("s4", llm)
    check_outputs(state)
    trace = state["trace"]
    actions = [(e["agent"], e["action"], e["round"]) for e in trace]
    assert ("travel_agent", "veto", 1) in actions and ("itinerary", "revise", 2) in actions
    assert max(e["round"] for e in trace) <= 3 and len(state["result"]["plan"]["alternatives"]) == 4


def test_an_alternative_that_never_passes_is_not_offered(scripted_llm):
    too_early = too_early_eth_alternative()
    good = s4_alternative_answers()
    question = HumanQuestion(question_for_human="?")
    llm = scripted_llm(too_early, too_early, too_early, *good[1:], question)
    state = run_scenario("s4", llm)
    check_outputs(state)
    assert len(state["result"]["plan"]["alternatives"]) == 3
    assert any("לא הושלמה" in e["summary"] and e["round"] == 3 for e in state["trace"])
