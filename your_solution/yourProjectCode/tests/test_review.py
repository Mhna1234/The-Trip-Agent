import copy
import json

import pytest

from trip_team.config import SOLUTION_DIR
from trip_team.core import review
from trip_team.core.feasibility import analyze
from trip_team.core.models import Scenario
from trip_team.core.oracle import check_final_plan
from trip_team.core.protocol import ItineraryProposal
from trip_team.core.world import load_scenario, load_scenario_model

RUNS = SOLUTION_DIR / "stage1-single-agent" / "runs"


def ids(violations):
    return [v.constraint_id for v in violations]


def one(violations, constraint_id):
    return next(v for v in violations if v.constraint_id == constraint_id)


def stage1_report(sid):
    return json.loads((RUNS / f"single_agent_{sid}_validation.json").read_text(encoding="utf-8"))


def test_real_stage1_failures_are_classified_with_owners():
    scenario = load_scenario_model("s2")
    failures = stage1_report("s2")["validator_failures"]
    violations = review.violations_from_failures(scenario, failures)
    assert len(violations) == len(failures) == 8
    assert sorted(ids(violations)) == sorted(
        ["opening_hours", "opening_hours", "activity_duration", "activity_duration"]
        + ["closed_activity"] * 3
        + ["total_mismatch"]
    )
    closed = [v for v in violations if v.constraint_id == "closed_activity"]
    assert {i for v in closed for i in v.affected_item_ids} == {"A-ETH-02", "A-ETH-08", "A-ETH-04"}
    assert all(v.repair_owner == "itinerary" and v.detected_by == "oracle" for v in closed)
    mismatch = one(violations, "total_mismatch")
    assert (mismatch.expected_value, mismatch.actual_value) == (16080, 15300)
    assert (mismatch.detected_by, mismatch.repair_owner) == ("budget", "budget")


def test_stage1_s3_budget_error_is_a_total_mismatch():
    scenario = load_scenario_model("s3")
    violations = review.violations_from_failures(
        scenario, stage1_report("s3")["validator_failures"]
    )
    assert ids(violations) == ["total_mismatch"]
    assert (violations[0].expected_value, violations[0].actual_value) == (16885, 18100)


def skeleton(sid="s2", relaxed=()):
    return copy.deepcopy(analyze(load_scenario_model(sid), relaxed).plan)


def add_item(plan, date, activity_id, start, end, travelers):
    day = next((d for d in plan.setdefault("days", []) if d["date"] == date), None)
    if day is None:
        day = {"date": date, "items": []}
        plan["days"].append(day)
    day["items"].append(
        {"activity_id": activity_id, "start": start, "end": end, "traveler_ids": travelers}
    )
    return plan


def check(plan, sid="s2", scenario=None):
    return review.check_plan_violations(scenario or load_scenario_model(sid), plan)


def test_a_clean_skeleton_has_no_violations():
    assert check(skeleton()) == []


ACTIVITY_CASES = [
    ("closed_activity", "2027-03-13", "A-ETH-02", "08:00", "13:00", ["noa"]),
    ("opening_hours", "2027-03-12", "A-ETH-08", "13:00", "15:00", ["noa"]),
    ("activity_duration", "2027-03-12", "A-ETH-07", "21:00", "23:00", ["noa"]),
    ("activity_steps", "2027-03-12", "A-ETH-03", "09:00", "11:00", ["dana"]),
    ("diet", "2027-03-12", "A-ETH-05", "12:00", "13:30", ["itai"]),
    ("arrival_departure_window", "2027-03-11", "A-ETH-01", "09:00", "12:00", ["noa"]),
    ("arrival_departure_window", "2027-03-15", "A-ETH-06", "12:00", "13:30", ["noa"]),
    ("unknown_activity_id", "2027-03-12", "A-ETH-99", "09:00", "10:00", ["noa"]),
]


@pytest.mark.parametrize("constraint_id,date,activity,start,end,who", ACTIVITY_CASES)
def test_activity_problems_are_found_and_owned(constraint_id, date, activity, start, end, who):
    violations = check(add_item(skeleton(), date, activity, start, end, who))
    found = one(violations, constraint_id)
    assert found.repair_owner == "itinerary"
    assert activity in found.affected_item_ids or constraint_id == "unknown_activity_id"
    expected_detector = "logistics" if constraint_id == "arrival_departure_window" else "oracle"
    assert found.detected_by == expected_detector


def test_overlap_names_the_traveler():
    plan = add_item(skeleton(), "2027-03-12", "A-ETH-01", "09:00", "12:00", ["noa"])
    add_item(plan, "2027-03-12", "A-ETH-08", "10:00", "12:00", ["noa"])
    found = one(check(plan), "overlap")
    assert found.affected_traveler_ids == ["noa"]
    assert found.repair_owner == "itinerary"


def test_step_violation_carries_expected_and_actual():
    plan = add_item(skeleton(), "2027-03-12", "A-ETH-03", "09:00", "11:00", ["dana"])
    found = one(check(plan), "activity_steps")
    assert (found.expected_value, found.actual_value) == (10, 40)
    assert found.affected_traveler_ids == ["dana"]


def test_logistics_problems_are_owned_by_logistics():
    s4 = load_scenario_model("s4")
    passport = check(skeleton("s4", {"passport"}), scenario=s4)
    assert one(passport, "passport").affected_traveler_ids == ["yael"]
    assert one(passport, "passport").repair_owner == "logistics"

    abroad = check(skeleton("s4", {"abroad_only"}), scenario=s4)
    assert one(abroad, "abroad_only").repair_owner == "logistics"

    fewer = check(skeleton("s4", {"everyone_travels"}), scenario=s4)
    assert one(fewer, "everyone_travels").repair_owner == "logistics"

    no_eta = skeleton("s4", {"budget"})
    no_eta["documents"] = []
    assert one(check(no_eta, scenario=s4), "entry_document").affected_traveler_ids == [
        "noa", "dana", "itai", "ran", "yael",
    ]


def test_ticket_bed_and_room_problems():
    no_return = skeleton()
    no_return["transport"] = no_return["transport"][:1]
    assert "transport" in ids(check(no_return))

    no_bed = skeleton()
    no_bed["lodging"][0]["rooms"].pop()
    assert "bed_coverage" in ids(check(no_bed))

    crowded = skeleton()
    crowded["lodging"][0]["rooms"][0] = {
        "room_type": "double",
        "traveler_ids": ["noa", "dana", "itai"],
    }
    assert "room_capacity" in ids(check(crowded))

    invented = skeleton()
    invented["lodging"][0]["hotel_id"] = "H-ETH-99"
    assert "unknown_logistics_id" in ids(check(invented))


def test_inaccessible_hotel_is_a_hotel_steps_violation_detected_by_itinerary():
    plan = skeleton("s4", {"passport"})
    for lodging in plan["lodging"]:
        lodging["hotel_id"] = "H-ATH-1"
    found = one(check(plan, scenario=load_scenario_model("s4")), "hotel_steps")
    assert found.affected_traveler_ids == ["dana"]
    assert (found.expected_value, found.actual_value) == (10, 28)
    assert (found.detected_by, found.repair_owner) == ("itinerary", "logistics")


def test_budget_overrun_goes_to_logistics_until_there_are_activities():
    s4 = load_scenario_model("s4")
    plan = skeleton("s4", {"budget"})
    found = one(check(plan, scenario=s4), "group_budget")
    assert (found.expected_value, found.actual_value) == (17000, 21305)
    assert (found.detected_by, found.repair_owner) == ("budget", "logistics")

    add_item(plan, "2027-03-08", "A-LON-01", "10:00", "13:00", ["noa"])
    assert one(check(plan, scenario=s4), "group_budget").repair_owner == "itinerary"


def test_personal_cap_violation_names_the_traveler_and_numbers():
    raw = load_scenario("s2")
    raw["travelers"] = [
        t | ({"personal_budget_ils": 1} if t["id"] == "ran" else {}) for t in raw["travelers"]
    ]
    scenario = Scenario.model_validate(raw)
    found = one(check(skeleton(), scenario=scenario), "personal_budget")
    assert found.affected_traveler_ids == ["ran"]
    assert found.expected_value == 1 and found.actual_value > 1
    assert found.detected_by == "budget"


def test_a_declared_wrong_total_is_a_budget_veto_but_a_derived_one_is_not():
    plan = skeleton()
    plan["budget"]["total"] += 100
    declared = check(plan)
    assert ids(declared) == ["total_mismatch"]
    assert (declared[0].detected_by, declared[0].repair_owner) == ("budget", "budget")
    scenario = load_scenario_model("s2")
    assert review.check_plan_violations(scenario, plan, budget_is_derived=True) == []


def test_malformed_plan_becomes_a_format_violation_instead_of_crashing():
    violations = check({"destination": "ETH", "transport": "not a list"})
    assert ids(violations) == ["format"]
    assert violations[0].repair_owner == "travel_agent"


def test_reviewers_can_only_veto_inside_their_domain():
    plan = add_item(skeleton(), "2027-03-13", "A-ETH-02", "08:00", "13:00", ["noa"])
    add_item(plan, "2027-03-11", "A-ETH-01", "09:00", "12:00", ["noa"])
    plan.pop("budget")  # recomputed, as the real flow does, since activities were added
    violations = check(plan)
    assert review.review_as("budget", "p1", violations).status == "approved"
    window = review.review_as("logistics", "p1", violations)
    assert window.status == "rejected"
    assert ids(window.violations) == ["arrival_departure_window"]
    gate = review.review_as("travel_agent", "p1", violations)
    assert sorted(ids(gate.violations)) == sorted(ids(violations))


def test_own_violations_filters_by_repair_owner():
    plan = add_item(skeleton(), "2027-03-13", "A-ETH-02", "08:00", "13:00", ["noa"])
    plan["transport"] = plan["transport"][:1]
    violations = check(plan)
    assert set(ids(review.own_violations(violations, "itinerary"))) == {"closed_activity"}
    assert set(ids(review.own_violations(violations, "logistics"))) == {"transport"}


def test_assembled_plan_from_proposals_passes_the_final_gate():
    scenario = load_scenario_model("s2")
    base = analyze(scenario).plan
    itinerary = ItineraryProposal(
        days=[
            {
                "date": "2027-03-14",
                "items": [
                    {
                        "activity_id": "A-ETH-01",
                        "start": "09:00",
                        "end": "12:00",
                        "traveler_ids": ["noa", "dana", "itai", "ran", "yael"],
                    }
                ],
            }
        ],
        tradeoffs=[
            {"issue": "wish", "decision": "nature", "reason": "fits", "traveler_id": "noa"}
        ],
        rationale="x",
    )
    plan = review.assemble_plan(scenario, base, itinerary)
    assert "days" in plan and plan["tradeoffs"][0]["traveler_id"] == "noa"
    failures, _, computed = check_final_plan("s2", plan)
    assert failures == []
    assert plan["budget"]["total"] == computed["total"] == base["budget"]["total"] + 5 * 45
    assert "days" not in review.assemble_plan(scenario, base)


def test_assembled_plan_has_no_null_fields():
    scenario = load_scenario_model("s2")
    itinerary = ItineraryProposal(
        days=[], tradeoffs=[{"issue": "a", "decision": "b", "reason": "c"}], rationale="x"
    )
    plan = review.assemble_plan(scenario, analyze(scenario).plan, itinerary)
    assert plan["tradeoffs"] == [{"issue": "a", "decision": "b", "reason": "c"}]


def test_wish_tradeoffs_are_computed_from_the_dataset_not_written_by_the_model():
    scenario = load_scenario_model("s2")
    skeleton = analyze(scenario).plan
    (quiet,) = review.hotel_wish_tradeoffs(scenario, skeleton)
    assert quiet.traveler_id == "noa" and "H-ETH-3" in quiet.decision
    assert "H-ETH-1" in quiet.reason  # a quiet hotel exists but was not the cheapest legal plan
    item = {"activity_id": "A-ETH-01", "start": "14:00", "end": "17:00", "traveler_ids": ["noa"]}
    itinerary = ItineraryProposal(
        days=[{"date": "2027-03-11", "items": [item]}], tradeoffs=[], rationale="x"
    )
    (night,) = review.activity_wish_tradeoffs(scenario, skeleton, itinerary)
    assert night.traveler_id == "itai" and night.issue == "חיי לילה"  # Noa's nature wish is met


def test_every_trip_date_is_listed_and_duplicate_dates_are_merged():
    scenario = load_scenario_model("s2")
    item = {"start": "09:00", "end": "12:00", "traveler_ids": ["noa"]}
    itinerary = ItineraryProposal(
        days=[
            {"date": "2027-03-12", "items": [{"activity_id": "A-ETH-01", **item}]},
            {"date": "2027-03-12", "items": [{"activity_id": "A-ETH-04", **item}]},
            {"date": "2027-04-01", "items": []},
        ],
        tradeoffs=[],
        rationale="x",
    )
    days = review.assemble_plan(scenario, analyze(scenario).plan, itinerary)["days"]
    assert [d["date"] for d in days] == [
        "2027-03-11", "2027-03-12", "2027-03-13", "2027-03-14", "2027-03-15", "2027-04-01",
    ]  # fmt: skip
    assert [len(d["items"]) for d in days] == [0, 2, 0, 0, 0, 0]


def test_an_empty_schedule_is_a_gap():
    scenario = load_scenario_model("s2")
    plain = ItineraryProposal(days=[], tradeoffs=[], rationale="x")
    empty = review.assemble_plan(scenario, analyze(scenario).plan, plain)
    (gap,) = review.itinerary_gaps(scenario, empty)
    assert gap.constraint_id == "schedule_format" and gap.repair_owner == "itinerary"


def test_a_day_without_activities_is_a_gap_only_when_one_could_be_scheduled():
    scenario = load_scenario_model("s2")
    skeleton = analyze(scenario).plan
    item = {"activity_id": "A-ETH-01", "start": "09:00", "end": "12:00", "traveler_ids": ["noa"]}
    itinerary = ItineraryProposal(
        days=[{"date": "2027-03-12", "items": [item]}], tradeoffs=[], rationale="x"
    )
    plan = review.assemble_plan(scenario, skeleton, itinerary)
    gaps = review.itinerary_gaps(scenario, plan)
    # Thursday (arrival), Saturday and Sunday could hold an activity. Monday's bus leaves too early.
    assert [g.explanation.split()[2] for g in gaps] == ["2027-03-11", "2027-03-13", "2027-03-14"]
    assert all("A-ETH-" in g.explanation and g.repair_owner == "itinerary" for g in gaps)
    # With the budget relaxed only free activities count, and Eilat has none.
    assert review.itinerary_gaps(scenario, plan, ["budget"]) == []


def test_relaxed_constraints_are_not_vetoed_but_everything_else_still_is():
    scenario = load_scenario_model("s4")
    plan = {**analyze(scenario, ["abroad_only"]).plan}
    assert ids(review.check_plan_violations(scenario, plan)) == ["abroad_only"]
    assert review.check_plan_violations(scenario, plan, relaxed=["abroad_only"]) == []
