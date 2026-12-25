import json

from trip_team.agents import itinerary
from trip_team.config import SOLUTION_DIR
from trip_team.core.feasibility import analyze
from trip_team.core.models import Scenario
from trip_team.core.protocol import ItineraryProposal
from trip_team.core.review import assemble_plan, check_plan_violations
from trip_team.core.tools import ticket_limits
from trip_team.core.world import load_scenario_model

STAGE3 = SOLUTION_DIR / "stage3-agents" / "itinerary"
EVERYONE = ["noa", "dana", "itai", "ran", "yael"]


def s2():
    scenario = load_scenario_model("s2")
    return scenario, analyze(scenario).plan


def one_item(date, start, end, activity="A-ETH-01"):
    item = {"activity_id": activity, "start": start, "end": end, "traveler_ids": EVERYONE}
    return ItineraryProposal(days=[{"date": date, "items": [item]}], tradeoffs=[], rationale="x")


def violations(scenario: Scenario, skeleton: dict, proposal: ItineraryProposal):
    plan = assemble_plan(scenario, skeleton, proposal)
    return {v.constraint_id for v in check_plan_violations(scenario, plan, budget_is_derived=True)}


def test_context_has_only_the_chosen_destinations_activities_with_real_hours():
    scenario, skeleton = s2()
    data = json.loads(itinerary._context(scenario, skeleton))
    assert data["activities"] and all(a["id"].startswith("A-ETH") for a in data["activities"])
    assert [d["date"] for d in data["trip_days"]][0] == "2027-03-11"
    assert data["left_for_activities_ils"] == 17500 - 6240
    assert {t["id"] for t in data["travelers"]} == set(EVERYONE)
    friday_only = next(a for a in data["activities"] if a["hours_override"])
    assert "fri" in friday_only["hours_override"]


def test_context_lists_only_the_travelers_of_the_plan():
    scenario = load_scenario_model("s4")
    skeleton = analyze(scenario, ["everyone_travels"]).plan
    data = json.loads(itinerary._context(scenario, skeleton))
    assert {t["id"] for t in data["travelers"]} == set(skeleton["traveler_ids"]) != set(EVERYONE)


def test_the_models_own_tradeoffs_are_replaced_by_computed_ones(scripted_llm):
    scenario, skeleton = s2()
    invented = [{"issue": "x", "decision": "y", "reason": "no Saturday activity is open"}]
    answer = one_item("2027-03-12", "09:00", "12:00")
    llm = scripted_llm(answer.model_copy(update={"tradeoffs": invented}))
    result = itinerary.propose(scenario, llm, skeleton)
    assert [t.traveler_id for t in result.tradeoffs] == ["itai"]  # only Itai's nightlife is unmet


def test_runnable_activities_follow_days_hours_overrides_and_trip_windows():
    scenario, skeleton = s2()
    data = json.loads(itinerary._context(scenario, skeleton))
    days = {d["date"]: d["runnable_activities"] for d in data["trip_days"]}
    assert "A-ETH-01 13:30-17:00" in days["2027-03-11"]  # bus arrives 13:00, 30 min to the hotel
    assert "A-ETH-02 08:00-14:00" in days["2027-03-12"]  # Friday hours override
    saturday = " ".join(days["2027-03-13"])
    assert "A-ETH-07" in saturday and "A-ETH-08" not in saturday  # the spa is closed on Saturday
    assert days["2027-03-15"] == []  # the bus home leaves too early for any activity
    jeep = next(a for a in data["activities"] if a["id"] == "A-ETH-03")
    assert jeep["steps_blocked_for"] == ["dana"]  # 40 steps against her limit of 10


def test_arrival_and_departure_limits_match_the_official_validator():
    scenario, skeleton = s2()
    earliest, latest = ticket_limits(skeleton)
    assert violations(scenario, skeleton, one_item("2027-03-11", earliest, "17:00")) == set()
    too_early = violations(scenario, skeleton, one_item("2027-03-11", "13:29", "17:00"))
    assert too_early == {"arrival_departure_window"}
    too_late = violations(scenario, skeleton, one_item("2027-03-15", "09:00", "12:00"))
    assert (too_late == set()) == (latest >= "12:00")


def test_prompt_carries_the_veto_and_previous_answer_on_a_revision(scripted_llm):
    scenario, skeleton = s2()
    previous = one_item("2027-03-13", "10:00", "12:00", "A-ETH-08")
    problems = check_plan_violations(
        scenario, assemble_plan(scenario, skeleton, previous), budget_is_derived=True
    )
    llm = scripted_llm(one_item("2027-03-12", "09:00", "12:00"))
    itinerary.propose(scenario, llm, skeleton, previous, problems)
    user = llm.calls[0]["user"]
    assert "תיקון נדרש" in user and "A-ETH-08" in user
    assert "אתה סוכן המסלול" in llm.calls[0]["system"]


def test_itinerary_vetoes_an_inaccessible_hotel_but_not_other_problems():
    scenario, skeleton = s2()
    assert itinerary.review(scenario, skeleton).status == "approved"
    stairs = json.loads(json.dumps(skeleton))
    stairs["lodging"] = [
        {
            "hotel_id": "H-ETH-3", "check_in": "2027-03-11", "check_out": "2027-03-15",
            "rooms": [
                {"room_type": "single", "traveler_ids": ["dana"]},
                {"room_type": "double", "traveler_ids": ["noa", "itai"]},
                {"room_type": "double", "traveler_ids": ["ran", "yael"]},
            ],
        }
    ]  # fmt: skip
    verdict = itinerary.review(scenario, stairs)
    assert verdict.status == "rejected"
    assert {v.constraint_id for v in verdict.violations} == {"hotel_steps"}


def test_saved_stage3_files_are_the_real_standalone_test():
    scenario, skeleton = s2()
    test_input = json.loads((STAGE3 / "test_input.json").read_text(encoding="utf-8"))
    test_output = json.loads((STAGE3 / "test_output.json").read_text(encoding="utf-8"))
    assert test_input == json.loads(itinerary._context(scenario, skeleton))
    saved = ItineraryProposal.model_validate(test_output["proposal"])
    found = violations(scenario, skeleton, saved)
    assert found == {v["constraint_id"] for v in test_output["open_violations"]}
    agent_md = (STAGE3 / "agent.md").read_text(encoding="utf-8")
    assert itinerary.PROMPT_PATH.read_text(encoding="utf-8").strip() in agent_md
