"""The logistics agent: destination, transport, hotel and entry documents.

Code builds a menu with the cheapest legal logistics plan per feasible destination
(feasibility.py). The LLM only chooses a destination and explains the tradeoffs; the chosen
plan is copied from the menu, so it can never contain an invented id.
"""
import argparse
import json
from pathlib import Path

from trip_team.config import MODEL
from trip_team.core.feasibility import Analysis, Outcome, by_destination
from trip_team.core.models import Scenario
from trip_team.core.protocol import (
    AgentReview,
    BudgetAssessment,
    ConstraintViolation,
    LogisticsProposal,
    new_violation,
)
from trip_team.core.review import check_plan_violations, hotel_wish_tradeoffs, review_as
from trip_team.core.tools import hotel_fits, hotels_in
from trip_team.core.world import catalog, load_scenario_model
from trip_team.llm import ask, get_llm

from .budget import assess_budget, destination_floors
from .common import feedback_text, save_stage3

PROMPT_PATH = Path(__file__).parent / "prompts" / "logistics.md"


def menu(scenario: Scenario, options: dict[str, Analysis]) -> list[dict]:
    """One entry per feasible destination: what the group would travel with and sleep in."""
    cat = catalog()
    rows = []
    for destination, result in options.items():
        if result.outcome is not Outcome.FEASIBLE:
            continue
        plan = result.plan
        tickets = {t["transport_id"]: cat.transport[t["transport_id"]] for t in plan["transport"]}
        hotels = {x["hotel_id"]: cat.hotels[x["hotel_id"]] for x in plan["lodging"]}
        rows.append(
            {
                "destination": destination,
                "name": cat.rules["destinations"][destination]["name"],
                "floor_total_ils": result.cost.total,
                "left_for_activities_ils": scenario.group_budget_ils - result.cost.total,
                "transport": [
                    {k: t[k] for k in ("id", "mode", "direction", "depart", "arrive", "price_pp")}
                    for t in tickets.values()
                ],
                "hotels": [
                    {k: h[k] for k in ("id", "name", "stars", "quiet", "steps")}
                    for h in hotels.values()
                ],
                "rooms": [
                    {"hotel_id": x["hotel_id"], **r}
                    for x in plan["lodging"]
                    for r in x["rooms"]
                ],
                "all_hotels_in_destination": [
                    {
                        **{k: h[k] for k in ("id", "stars", "quiet", "steps")},
                        "room_price_per_night": dict(h["room_price_per_night"]),
                        "unreachable_for": [
                            t.id for t in scenario.travelers if not hotel_fits(h, t)
                        ],
                    }
                    for h in hotels_in(destination)
                ],
            }
        )
    return rows


def _context(scenario: Scenario, options: dict, budget: BudgetAssessment) -> str:
    data = {
        "travelers": [
            {"id": t.id, "name": t.name, "wishes": t.wishes, "max_steps": t.max_steps}
            for t in scenario.travelers
        ],
        "budget_agent": {
            "preferred_destinations": budget.preferred_destinations,
            "rationale": budget.rationale,
        },
        "menu": menu(scenario, options),
    }
    return json.dumps(data, ensure_ascii=False, indent=1)


def propose(
    scenario: Scenario,
    llm,
    options: dict,
    budget: BudgetAssessment,
    previous=None,
    violations=(),
) -> LogisticsProposal:
    user = _context(scenario, options, budget) + feedback_text(previous, violations)
    proposal = ask(llm, LogisticsProposal, PROMPT_PATH.read_text(encoding="utf-8"), user)
    # Hotel wishes are facts about the code-chosen plan, so code states them instead of the model.
    chosen = options.get(proposal.destination)
    feasible = chosen is not None and chosen.outcome is Outcome.FEASIBLE
    notes = hotel_wish_tradeoffs(scenario, chosen.plan) if feasible else []
    return proposal.model_copy(update={"tradeoffs": notes})


def check(proposal: LogisticsProposal, options: dict[str, Analysis]) -> list[ConstraintViolation]:
    """The chosen destination must be one of the menu entries."""
    chosen = options.get(proposal.destination)
    if chosen is not None and chosen.outcome is Outcome.FEASIBLE:
        return []
    return [
        new_violation(
            "unknown_logistics_id",
            "logistics",
            f"{proposal.destination} is not a feasible destination in the menu",
        )
    ]


def review(scenario: Scenario, plan: dict, proposal_id: str = "proposal") -> AgentReview:
    """The logistics agent's veto: activities that do not fit the arrival or departure times."""
    violations = check_plan_violations(scenario, plan, budget_is_derived=True)
    return review_as("logistics", proposal_id, violations)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: run the logistics agent standalone.")
    parser.add_argument("scenario", help="e.g. s2")
    scenario = load_scenario_model(parser.parse_args().scenario)

    options = by_destination(scenario)
    floors = destination_floors(scenario, options)
    llm = get_llm()
    # The budget agent's recommendation is part of the input; this runs it for real.
    budget = assess_budget(scenario, llm, floors)
    proposal = propose(scenario, llm, options, budget)
    output = {
        "proposal": proposal.model_dump(),
        "chosen_plan": options[proposal.destination].plan,
        "open_violations": [v.model_dump() for v in check(proposal, options)],
        "model": MODEL,
    }
    test_input = json.loads(_context(scenario, options, budget))
    save_stage3("logistics", test_input, output)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
