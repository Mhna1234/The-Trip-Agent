import json

import pytest
from openai.lib._pydantic import to_strict_json_schema
from pydantic import ValidationError

from trip_team.config import FORMAT_DIR
from trip_team.core import protocol as p
from trip_team.core.feasibility import analyze
from trip_team.core.world import load_scenario_model


def _violation(**overrides):
    base = {
        "constraint_id": "personal_budget",
        "detected_by": "budget",
        "repair_owner": "itinerary",
        "affected_traveler_ids": ["ran"],
        "expected_value": 4500,
        "actual_value": 4800,
        "explanation": "over the personal cap by 300",
    }
    return p.ConstraintViolation(**(base | overrides))


def test_detector_and_repair_owner_are_separate_fields():
    violation = _violation()
    assert violation.detected_by == "budget"
    assert violation.repair_owner == "itinerary"


def test_repair_order_follows_roles_md():
    assert p.repair_owners("group_budget") == ("itinerary", "logistics")
    assert p.repair_owners("personal_budget") == ("itinerary", "logistics")
    assert p.repair_owners("total_mismatch") == ("budget",)
    assert p.repair_owners("passport") == ("logistics",)
    assert p.repair_owners("closed_activity") == ("itinerary",)


def test_every_constraint_has_a_valid_owner_list():
    constraint_ids = set(p.ConstraintId.__args__)
    agents = set(p.AgentName.__args__)
    assert set(p.REPAIR_OWNERS) == constraint_ids
    for owners in p.REPAIR_OWNERS.values():
        assert owners and set(owners) <= agents


def test_wrong_repair_owner_is_rejected():
    with pytest.raises(ValidationError):
        _violation(constraint_id="passport", repair_owner="itinerary")


def test_fallback_owner_is_allowed_for_budget_violations():
    assert _violation(repair_owner="logistics").repair_owner == "logistics"


def test_oracle_can_detect_but_cannot_own_a_repair():
    assert _violation(detected_by="oracle").detected_by == "oracle"
    with pytest.raises(ValidationError):
        _violation(repair_owner="oracle")


def test_new_violation_defaults_to_the_preferred_owner():
    violation = p.new_violation(
        "group_budget", "budget", "too expensive", expected=17000, actual=21305
    )
    assert violation.repair_owner == "itinerary"
    assert (violation.expected_value, violation.actual_value) == (17000, 21305)


def test_unknown_fields_and_ids_are_rejected():
    with pytest.raises(ValidationError):
        _violation(surprise="x")
    with pytest.raises(ValidationError):
        _violation(constraint_id="made_up")


def _review(status, violations=()):
    return p.AgentReview(
        proposal_id="p1", reviewer="budget", status=status, violations=list(violations)
    )


def _revision(target, round_number, violations=None):
    violations = [_violation()] if violations is None else violations
    return p.RevisionRequest(
        proposal_id="p1", target_agent=target, violations=violations, round=round_number
    )


def test_review_status_must_match_violations():
    assert _review("approved")
    with pytest.raises(ValidationError):
        _review("approved", [_violation()])
    with pytest.raises(ValidationError):
        _review("rejected")


def test_revision_request_round_limit_and_target():
    assert _revision("itinerary", 3).round == 3
    for bad_round in (0, 4):
        with pytest.raises(ValidationError):
            _revision("itinerary", bad_round)
    with pytest.raises(ValidationError):
        _revision("logistics", 1)
    with pytest.raises(ValidationError):
        _revision("itinerary", 1, violations=[])


def _example_plan():
    return json.loads((FORMAT_DIR / "example_trip_plan.json").read_text(encoding="utf-8"))


def test_itinerary_payload_accepts_the_official_example_days_and_tradeoffs():
    plan = _example_plan()
    payload = p.ItineraryProposal(days=plan["days"], tradeoffs=plan["tradeoffs"], rationale="x")
    assert len(payload.days) == 5


def test_logistics_payload_accepts_a_plan_built_by_the_feasibility_search():
    plan = analyze(load_scenario_model("s1")).plan
    payload = p.LogisticsProposal(
        destination=plan["destination"],
        traveler_ids=plan["traveler_ids"],
        transport=plan["transport"],
        lodging=plan["lodging"],
        documents=plan["documents"],
        tradeoffs=[],
        rationale="cheapest legal option",
    )
    assert payload.destination in ("ETH", "ATH", "LON")


def test_proposal_envelope_checks_that_payload_matches_the_agent():
    budget = p.BudgetAssessment(
        lodging_ils=1, transport_ils=1, activities_ils=1, other_ils=1,
        preferred_destinations=["ETH"], rationale="x",
    )
    assert p.AgentProposal(proposal_id="p1", agent_id="budget", round=1, payload=budget)
    with pytest.raises(ValidationError):
        p.AgentProposal(proposal_id="p1", agent_id="logistics", round=1, payload=budget)


def _free_form_objects(node, path=""):
    if isinstance(node, dict):
        extra = node.get("additionalProperties")
        if extra not in (None, False):
            yield path or "(root)"
        if "patternProperties" in node:
            yield path or "(root)"
        for key, value in node.items():
            yield from _free_form_objects(value, f"{path}/{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _free_form_objects(value, f"{path}/{index}")


@pytest.mark.parametrize("model", [p.BudgetAssessment, p.LogisticsProposal, p.ItineraryProposal])
def test_llm_facing_models_fit_strict_structured_output(model):
    schema = to_strict_json_schema(model)
    assert list(_free_form_objects(schema)) == []
    assert schema["additionalProperties"] is False


def test_the_strict_schema_check_really_detects_free_form_dictionaries():
    class WithDict(p.BaseModel):
        free: dict[str, float]

    assert list(_free_form_objects(to_strict_json_schema(WithDict)))
