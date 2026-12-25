import json

from trip_team.agents import logistics
from trip_team.agents.budget import destination_floors
from trip_team.config import SOLUTION_DIR
from trip_team.core.feasibility import by_destination
from trip_team.core.protocol import BudgetAssessment, LogisticsProposal
from trip_team.core.world import load_scenario_model

STAGE3 = SOLUTION_DIR / "stage3-agents" / "logistics"
BUDGET = BudgetAssessment(
    lodging_ils=5040, transport_ils=1200, activities_ils=1000, other_ils=0,
    preferred_destinations=["ETH"], rationale="x",
)  # fmt: skip


def proposal(destination="ETH"):
    return LogisticsProposal(destination=destination, tradeoffs=[], rationale="x")


def test_menu_has_only_destinations_that_are_legal_for_everyone():
    scenario = load_scenario_model("s2")
    rows = logistics.menu(scenario, by_destination(scenario))
    assert [r["destination"] for r in rows] == ["ETH"]  # Yael's passport blocks ATH, budget LON
    assert rows[0]["floor_total_ils"] == 6240 and rows[0]["left_for_activities_ils"] == 11260
    s4 = load_scenario_model("s4")
    assert logistics.menu(s4, by_destination(s4)) == []


def test_menu_lists_every_hotel_with_its_facts_and_who_sleeps_where():
    scenario = load_scenario_model("s2")
    (row,) = logistics.menu(scenario, by_destination(scenario))
    hotels = {h["id"]: h for h in row["all_hotels_in_destination"]}
    assert set(hotels) == {"H-ETH-1", "H-ETH-2", "H-ETH-3"} and hotels["H-ETH-1"]["quiet"]
    assert hotels["H-ETH-3"]["unreachable_for"] == ["dana"]  # 24 steps against her limit of 10
    assert {r["hotel_id"] for r in row["rooms"]} == {x["id"] for x in row["hotels"]}
    assert sorted(i for r in row["rooms"] for i in r["traveler_ids"]) == sorted(
        t.id for t in scenario.travelers
    )


def test_prompt_contains_the_menu_the_wishes_and_the_budget_ranking(scripted_llm):
    scenario = load_scenario_model("s2")
    options = by_destination(scenario)
    llm = scripted_llm(proposal())
    result = logistics.propose(scenario, llm, options, BUDGET)
    assert result.destination == "ETH" and len(llm.calls) == 1
    data = json.loads(llm.calls[0]["user"])
    assert data["menu"][0]["destination"] == "ETH"
    assert data["budget_agent"]["preferred_destinations"] == ["ETH"]
    assert any(t["wishes"] for t in data["travelers"])
    assert "אתה סוכן הלוגיסטיקה" in llm.calls[0]["system"]


def test_the_models_own_tradeoffs_are_replaced_by_computed_ones(scripted_llm):
    scenario = load_scenario_model("s2")
    invented = [{"issue": "x", "decision": "y", "reason": "both Eilat hotels are not quiet"}]
    llm = scripted_llm(LogisticsProposal(destination="ETH", tradeoffs=invented, rationale="x"))
    result = logistics.propose(scenario, llm, by_destination(scenario), BUDGET)
    assert [t.traveler_id for t in result.tradeoffs] == ["noa"]
    assert "H-ETH-1" in result.tradeoffs[0].reason


def test_a_destination_outside_the_menu_is_vetoed():
    scenario = load_scenario_model("s2")
    options = by_destination(scenario)
    assert logistics.check(proposal("ETH"), options) == []
    (veto,) = logistics.check(proposal("ATH"), options)
    assert veto.constraint_id == "unknown_logistics_id" and veto.repair_owner == "logistics"


def test_logistics_reviews_its_own_domain_only():
    scenario = load_scenario_model("s2")
    plan = by_destination(scenario)["ETH"].plan
    assert logistics.review(scenario, plan).status == "approved"


def test_saved_stage3_files_are_the_real_standalone_test():
    scenario = load_scenario_model("s2")
    test_input = json.loads((STAGE3 / "test_input.json").read_text(encoding="utf-8"))
    test_output = json.loads((STAGE3 / "test_output.json").read_text(encoding="utf-8"))
    options = by_destination(scenario)
    assert test_input["menu"] == logistics.menu(scenario, options)
    chosen = test_output["proposal"]["destination"]
    assert test_output["chosen_plan"] == options[chosen].plan and not test_output["open_violations"]
    assert destination_floors(scenario, options)[chosen]["feasible"]
    agent_md = (STAGE3 / "agent.md").read_text(encoding="utf-8")
    assert logistics.PROMPT_PATH.read_text(encoding="utf-8").strip() in agent_md
