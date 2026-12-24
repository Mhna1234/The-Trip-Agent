"""The budget agent: owns the money.

The LLM only recommends an allocation of the budget (flexible). Every number it relies on is
computed by code: the cheapest legal plan per destination (feasibility.py) and all cost checks
(tools.py / the official validator). Its vetoes on other agents' proposals are deterministic.
"""
import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

from trip_team.config import MODEL, SOLUTION_DIR
from trip_team.core.feasibility import Outcome, analyze
from trip_team.core.models import Scenario
from trip_team.core.protocol import (
    AgentReview,
    BudgetAssessment,
    ConstraintViolation,
    new_violation,
)
from trip_team.core.review import check_plan_violations, review_as
from trip_team.core.world import load_scenario_model
from trip_team.infrastructure.llm import LLM, LLMError, OpenAILLM, Telemetry

PROMPT_PATH = Path(__file__).parent / "prompts" / "budget.md"
STAGE3_DIR = SOLUTION_DIR / "stage3-agents" / "budget"


@dataclass
class BudgetResult:
    assessment: BudgetAssessment | None
    floors: dict
    violations: list[ConstraintViolation] = field(default_factory=list)
    attempts: int = 0

    @property
    def ok(self) -> bool:
        return self.assessment is not None and not self.violations


def destination_floors(scenario: Scenario) -> dict:
    """Cheapest legal plan per allowed destination, computed by code, or why it is blocked."""
    caps = {
        t.id: t.personal_budget_ils for t in scenario.travelers if t.personal_budget_ils is not None
    }
    floors = {}
    for destination in scenario.destinations_allowed:
        alone = scenario.model_copy(update={"destinations_allowed": [destination]})
        result = analyze(alone)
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


def floor_violations(scenario: Scenario, floors: dict) -> list[ConstraintViolation]:
    """Budget vetoes when even the cheapest legal plan of a destination is too expensive."""
    found = []
    for destination, info in floors.items():
        for reason in info.get("blocked_by", []):
            if reason["code"] not in ("budget_group", "budget_personal"):
                continue
            group = reason["code"] == "budget_group"
            found.append(
                new_violation(
                    "group_budget" if group else "personal_budget",
                    "budget",
                    f"{destination}: the cheapest legal plan costs {reason['minimum']:g}, "
                    f"above the limit {reason['limit']:g}",
                    repair_owner="logistics",
                    traveler_ids=tuple(reason["traveler_ids"]),
                    expected=reason["limit"],
                    actual=reason["minimum"],
                )
            )
    return found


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


def assess_budget(scenario: Scenario, llm: LLM, max_corrections: int = 2) -> BudgetResult:
    """Recommends an allocation. Up to `max_corrections` self-corrections after the first try."""
    floors = destination_floors(scenario)
    if not any(info["feasible"] for info in floors.values()):
        return BudgetResult(None, floors, floor_violations(scenario, floors))

    system = PROMPT_PATH.read_text(encoding="utf-8")
    context = _context(scenario, floors)
    user = context
    assessment, problems = None, []
    for attempt in range(1, max_corrections + 2):
        assessment = llm.ask(
            agent="budget", system=system, user=user, response_model=BudgetAssessment
        )
        problems = check_assessment(scenario, assessment, floors)
        if not problems:
            return BudgetResult(assessment, floors, [], attempt)
        listed = "\n".join(
            f"- {v.explanation} (expected {v.expected_value}, actual {v.actual_value})"
            for v in problems
        )
        previous = assessment.model_dump_json(indent=1)
        user = (
            f"{context}\n\n## תיקון נדרש\nהתשובה הקודמת שלך:\n{previous}\n"
            f"הבעיות שנמצאו:\n{listed}\nתקן את התשובה."
        )
    return BudgetResult(assessment, floors, problems, max_corrections + 1)


def review(scenario: Scenario, plan: dict, proposal_id: str = "proposal") -> AgentReview:
    """The budget agent's veto: group and personal limits and cost accuracy, by code."""
    violations = check_plan_violations(scenario, plan, budget_is_derived=True)
    return review_as("budget", proposal_id, violations)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: run the budget agent on one scenario.")
    parser.add_argument("scenario", help="e.g. s2")
    args = parser.parse_args()

    scenario = load_scenario_model(args.scenario)
    telemetry = Telemetry()
    llm = OpenAILLM(telemetry=telemetry)
    floors = destination_floors(scenario)
    try:
        result = assess_budget(scenario, llm)
    except LLMError as exc:
        print(f"execution failure: {exc}")
        raise SystemExit(1) from exc

    STAGE3_DIR.mkdir(parents=True, exist_ok=True)
    test_input = json.loads(_context(scenario, floors))
    (STAGE3_DIR / "test_input.json").write_text(
        json.dumps(test_input, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    output = {
        "assessment": result.assessment.model_dump() if result.assessment else None,
        "open_violations": [v.model_dump() for v in result.violations],
        "attempts": result.attempts,
        "model": MODEL,
        "telemetry": telemetry.totals(),
    }
    (STAGE3_DIR / "test_output.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
