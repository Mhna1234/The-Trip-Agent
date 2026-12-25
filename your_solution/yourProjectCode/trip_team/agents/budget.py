"""The budget agent: owns the money.

The LLM only recommends an allocation of the budget (flexible). Every number it relies on is
computed by code: the cheapest legal plan per destination (feasibility.py) and all cost checks
(tools.py / the official validator). Its vetoes on other agents' proposals are deterministic.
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
    new_violation,
)
from trip_team.core.review import check_plan_violations, review_as
from trip_team.core.world import load_scenario_model
from trip_team.llm import ask, get_llm

from .common import feedback_text, save_stage3

PROMPT_PATH = Path(__file__).parent / "prompts" / "budget.md"


def destination_floors(scenario: Scenario, options: dict[str, Analysis] | None = None) -> dict:
    """Cheapest legal plan per allowed destination, computed by code, or why it is blocked."""
    options = options or by_destination(scenario)
    caps = {
        t.id: t.personal_budget_ils for t in scenario.travelers if t.personal_budget_ils is not None
    }
    floors = {}
    for destination, result in options.items():
        if result.outcome is Outcome.FEASIBLE:
            cost = result.cost
            floors[destination] = {
                "feasible": True,
                "floor_total": cost.total,
                "floor_by_category": dict(cost.by_category),
                "slack_ils": scenario.group_budget_ils - cost.total,
                "personal_headroom_ils": {i: caps[i] - cost.per_traveler[i] for i in caps},
            }
        else:
            floors[destination] = {
                "feasible": False,
                "outcome": result.outcome.value,
                "blocked_by": [
                    {
                        "code": r.code,
                        "traveler_ids": list(r.traveler_ids),
                        "limit": r.limit,
                        "minimum": r.minimum,
                    }
                    for r in result.reasons
                ],
            }
    return floors


def check_assessment(
    scenario: Scenario, assessment: BudgetAssessment, floors: dict
) -> list[ConstraintViolation]:
    """Deterministic review of the LLM's recommended allocation."""
    found: list[ConstraintViolation] = []

    def problem(text: str, expected=None, actual=None) -> None:
        found.append(new_violation("allocation", "budget", text, expected=expected, actual=actual))

    amounts = {
        "lodging": assessment.lodging_ils,
        "transport": assessment.transport_ils,
        "activities": assessment.activities_ils,
        "other": assessment.other_ils,
    }
    if any(v < 0 for v in amounts.values()):
        problem("allocation amounts must not be negative")
    total = sum(amounts.values())
    if total > scenario.group_budget_ils + 0.5:
        problem(
            "the allocation exceeds the group budget",
            expected=scenario.group_budget_ils,
            actual=total,
        )

    feasible = [d for d, info in floors.items() if info["feasible"]]
    preferred = list(dict.fromkeys(assessment.preferred_destinations))
    unknown = [d for d in preferred if d not in feasible]
    if not preferred:
        problem("preferred_destinations must not be empty")
    if unknown:
        problem(f"destinations that are not feasible were ranked: {unknown}")
    if preferred and not unknown:
        floor = floors[preferred[0]]["floor_by_category"]
        needed = {
            "lodging": floor["lodging"],
            "transport": floor["transport"],
            "other": floor["documents"] + floor["local_transport"],
        }
        for name, minimum in needed.items():
            if amounts[name] < minimum:
                problem(
                    f"{name} is below the cheapest legal cost of {preferred[0]}",
                    expected=minimum,
                    actual=amounts[name],
                )
    return found


def _context(scenario: Scenario, floors: dict) -> str:
    people = [
        {
            "id": t.id,
            "name": t.name,
            "max_steps": t.max_steps,
            "dietary": t.dietary,
            "personal_budget_ils": t.personal_budget_ils,
            "wishes": t.wishes,
        }
        for t in scenario.travelers
    ]
    data = {
        "scenario": {
            "id": scenario.scenario_id,
            "trip": {"start": scenario.trip.start_date, "end": scenario.trip.end_date},
            "group_budget_ils": scenario.group_budget_ils,
            "abroad_only": scenario.abroad_only,
            "travelers": people,
        },
        "destination_floors": floors,
    }
    return json.dumps(data, ensure_ascii=False, indent=1)


def assess_budget(
    scenario: Scenario, llm, floors: dict, previous=None, violations=()
) -> BudgetAssessment:
    """One LLM call. `previous` and `violations` are set when the Travel Agent asks for a fix."""
    user = _context(scenario, floors) + feedback_text(previous, violations)
    return ask(llm, BudgetAssessment, PROMPT_PATH.read_text(encoding="utf-8"), user)


def review(scenario: Scenario, plan: dict, proposal_id: str = "proposal") -> AgentReview:
    """The budget agent's veto: group and personal limits and cost accuracy, by code."""
    violations = check_plan_violations(scenario, plan, budget_is_derived=True)
    return review_as("budget", proposal_id, violations)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: run the budget agent on one scenario.")
    parser.add_argument("scenario", help="e.g. s2")
    scenario = load_scenario_model(parser.parse_args().scenario)

    floors = destination_floors(scenario)
    assessment = assess_budget(scenario, get_llm(), floors)
    problems = check_assessment(scenario, assessment, floors)
    output = {
        "assessment": assessment.model_dump(),
        "open_violations": [v.model_dump() for v in problems],
        "model": MODEL,
    }
    save_stage3("budget", json.loads(_context(scenario, floors)), output)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
