import itertools

import pytest

from trip_team.core import feasibility as fz
from trip_team.core.feasibility import Outcome, alternatives, analyze, as_alternative
from trip_team.core.models import Scenario
from trip_team.core.oracle import check_plan, structure_problems
from trip_team.core.world import load_scenario, load_scenario_model

SCENARIO_IDS = ("s1", "s2", "s3", "s4")
SUBSETS = [frozenset(c) for n in range(5) for c in itertools.combinations(fz.RELAXATIONS, n)]
TRAVELERS = ("noa", "dana", "itai", "ran", "yael")
FAR_PASSPORTS = {i: {"passport_expires": "2035-01-01"} for i in TRAVELERS}


def make(base="s1", traveler_patches=None, **overrides):
    raw = load_scenario(base) | overrides
    patches = traveler_patches or {}
    raw["travelers"] = [t | patches.get(t["id"], {}) for t in raw["travelers"]]
    return Scenario.model_validate(raw)


def codes(analysis, destination=None):
    return {r.code for r in analysis.reasons if destination in (None, r.destination)}


def test_matchings_count_is_the_telephone_numbers():
    counts = [len(list(fz._matchings(tuple("abcdef"[:n])))) for n in range(1, 6)]
    assert counts == [1, 2, 4, 10, 26]


@pytest.mark.parametrize("sid", SCENARIO_IDS)
def test_every_plan_found_passes_the_official_validator(sid):
    scenario = load_scenario_model(sid)
    for relaxed in SUBSETS:
        result = analyze(scenario, relaxed)
        if result.outcome is not Outcome.FEASIBLE:
            continue
        plan = result.plan
        assert structure_problems(plan) == []
        failures, _, computed = check_plan(sid, {**plan, "_relax": sorted(relaxed)})
        assert failures == [], (sorted(relaxed), failures)
        assert abs(computed["total"] - plan["budget"]["total"]) <= 1


@pytest.mark.parametrize("sid", SCENARIO_IDS)
def test_relaxing_more_never_loses_a_plan_or_shrinks_the_group(sid):
    scenario = load_scenario_model(sid)
    results = {r: analyze(scenario, r) for r in SUBSETS}
    for small, big in itertools.product(SUBSETS, SUBSETS):
        if small < big and results[small].outcome is Outcome.FEASIBLE:
            before, after = results[small], results[big]
            assert after.outcome is Outcome.FEASIBLE
            assert len(after.plan["traveler_ids"]) >= len(before.plan["traveler_ids"])
            if after.plan["traveler_ids"] == before.plan["traveler_ids"]:
                assert after.cost.total <= before.cost.total


def test_analysis_is_deterministic():
    scenario = load_scenario_model("s2")
    assert analyze(scenario) == analyze(scenario)


def test_budget_floor_is_exact():
    open_scenario = make(
        destinations_allowed=["ETH"], traveler_patches={"ran": {"personal_budget_ils": None}}
    )
    cheapest = analyze(open_scenario, {"budget"}).cost.total
    exact = make(
        destinations_allowed=["ETH"],
        group_budget_ils=cheapest,
        traveler_patches={"ran": {"personal_budget_ils": None}},
    )
    too_small = make(
        destinations_allowed=["ETH"],
        group_budget_ils=cheapest - 1,
        traveler_patches={"ran": {"personal_budget_ils": None}},
    )
    assert analyze(exact).outcome is Outcome.FEASIBLE
    assert analyze(exact).cost.total == cheapest
    result = analyze(too_small)
    assert result.outcome is Outcome.INFEASIBLE
    reason = next(r for r in result.reasons if r.code == "budget_group")
    assert (reason.limit, reason.minimum) == (cheapest - 1, cheapest)


def test_expired_passport_blocks_athens_unless_relaxed():
    scenario = make(
        destinations_allowed=["ATH"],
        traveler_patches={"yael": {"passport_expires": "2027-04-01"}},
    )
    result = analyze(scenario)
    assert result.outcome is Outcome.INFEASIBLE
    assert next(r for r in result.reasons if r.code == "passport").traveler_ids == ("yael",)
    assert analyze(scenario, {"passport"}).outcome is Outcome.FEASIBLE


def test_london_needs_the_eta_for_every_traveler():
    scenario = make(
        destinations_allowed=["LON"], group_budget_ils=1_000_000, traveler_patches=FAR_PASSPORTS
    )
    result = analyze(scenario)
    assert result.outcome is Outcome.FEASIBLE
    assert result.plan["documents"] == [
        {"doc_id": "DOC-UK-ETA", "traveler_ids": ["noa", "dana", "itai", "ran", "yael"]}
    ]
    assert result.cost.by_category["documents"] == 75 * 5


def test_abroad_only_rules_out_eilat_unless_relaxed():
    scenario = make(destinations_allowed=["ETH"], abroad_only=True)
    assert analyze(scenario).outcome is Outcome.INFEASIBLE
    assert codes(analyze(scenario)) == {"abroad_only"}
    assert analyze(scenario, {"abroad_only"}).outcome is Outcome.FEASIBLE


def test_no_service_on_saturday_blocks_the_outbound_ticket():
    scenario = make(
        destinations_allowed=["ETH"],
        trip={"start_date": "2027-03-13", "end_date": "2027-03-17", "origin": "TLV"},
    )
    result = analyze(scenario)
    assert result.outcome is Outcome.INFEASIBLE
    assert codes(result) == {"transport"}


def test_traveler_with_no_reachable_hotel_blocks_the_destination():
    scenario = make(
        destinations_allowed=["ATH"],
        traveler_patches={**FAR_PASSPORTS, "dana": FAR_PASSPORTS["dana"] | {"max_steps": 0}},
    )
    result = analyze(scenario)
    assert result.outcome is Outcome.INFEASIBLE
    assert next(r for r in result.reasons if r.code == "accessibility").traveler_ids == ("dana",)


def test_step_limits_decide_the_hotel_of_the_affected_traveler():
    scenario = make(
        destinations_allowed=["ATH"],
        group_budget_ils=1_000_000,
        traveler_patches={**FAR_PASSPORTS, "dana": FAR_PASSPORTS["dana"] | {"max_steps": 10}},
    )
    result = analyze(scenario)
    assert result.outcome is Outcome.FEASIBLE
    hotels = {h["id"]: h for h in fz.hotels_in("ATH")}
    for lodging in result.plan["lodging"]:
        for room in lodging["rooms"]:
            if "dana" in room["traveler_ids"]:
                assert hotels[lodging["hotel_id"]]["steps"] <= 10


def test_personal_cap_infeasible_with_two_minimal_alternatives():
    scenario = make(
        destinations_allowed=["ETH"],
        group_budget_ils=1_000_000,
        traveler_patches={"ran": {"personal_budget_ils": 1}},
    )
    result = analyze(scenario)
    assert result.outcome is Outcome.INFEASIBLE
    assert next(r for r in result.reasons if r.code == "budget_personal").traveler_ids == ("ran",)

    found = {frozenset(a.relaxed): a for a in alternatives(scenario)}
    assert set(found) == {frozenset({"budget"}), frozenset({"everyone_travels"})}
    assert "ran" not in found[frozenset({"everyone_travels"})].plan["traveler_ids"]
    for alt in found.values():
        failures, _, _ = check_plan(
            "s1", {**alt.plan, "_relax": sorted(alt.relaxed)}, scenario.model_dump()
        )
        assert failures == []
        official = as_alternative(alt)
        assert official["relaxes"] == [r for r in fz.RELAXATIONS if r in alt.relaxed]
        assert "scenario_id" not in official


def test_alternatives_are_minimal_and_never_supersets():
    scenario = make(
        destinations_allowed=["ETH"],
        abroad_only=True,
        group_budget_ils=1,
        traveler_patches={"ran": {"personal_budget_ils": None}},
    )
    found = alternatives(scenario)
    assert found
    relaxed_sets = [a.relaxed for a in found]
    for a, b in itertools.permutations(relaxed_sets, 2):
        assert not a < b
    assert all(a.outcome is Outcome.FEASIBLE for a in found)


def test_feasible_scenario_has_no_alternatives():
    scenario = make(destinations_allowed=["ETH"], group_budget_ils=1_000_000)
    assert analyze(scenario).outcome is Outcome.FEASIBLE
    assert alternatives(scenario) == []


def test_unprovable_cap_is_inconclusive_never_infeasible():
    # Dana can only use the two pricier Eilat hotels, Ran's cap fits a shared double in the
    # cheapest hotel but not what the layouts allow. Only a night-by-night rotation could
    # change that, so no proof of infeasibility exists.
    scenario = make(
        destinations_allowed=["ETH"],
        group_budget_ils=1_000_000,
        traveler_patches={"dana": {"max_steps": 10}, "ran": {"personal_budget_ils": 1100}},
    )
    scenario = Scenario.model_validate(
        scenario.model_dump() | {"travelers": [
            t for t in scenario.model_dump()["travelers"] if t["id"] in ("dana", "ran")
        ]}
    )
    result = analyze(scenario)
    assert result.outcome is Outcome.INCONCLUSIVE
    assert codes(result) == {"search_exhausted"}
    assert alternatives(scenario) == []


def test_unknown_relaxation_is_rejected():
    with pytest.raises(ValueError):
        analyze(load_scenario_model("s1"), {"nonsense"})
