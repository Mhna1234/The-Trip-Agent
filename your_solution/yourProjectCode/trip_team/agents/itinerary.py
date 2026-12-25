"""The itinerary agent: which activities, on which days and at what times.

Code gives the LLM the activities of the chosen destination (with their real hours, steps and
prices) and the travelers' limits. The LLM proposes the days; the plan is then checked by the
official validator through review.py, and any mistake comes back as a veto.
"""
import argparse
import datetime as dt
import json
from pathlib import Path

from trip_team.config import MODEL
from trip_team.core.feasibility import analyze
from trip_team.core.models import Scenario
from trip_team.core.protocol import AgentReview, ItineraryProposal
from trip_team.core.review import (
    activity_wish_tradeoffs,
    assemble_plan,
    check_plan_violations,
    review_as,
)
from trip_team.core.tools import (
    cost_breakdown,
    runnable_activities,
    ticket_limits,
    trip_window,
    weekday,
)
from trip_team.core.world import catalog, load_scenario_model
from trip_team.llm import ask, get_llm

from .common import feedback_text, save_stage3

PROMPT_PATH = Path(__file__).parent / "prompts" / "itinerary.md"
ACTIVITY_FIELDS = (
    "id", "name", "category", "price_pp", "duration_min", "days", "open", "close",
    "hours_override", "steps", "quiet", "vegetarian_ok",
)  # fmt: skip


def _context(scenario: Scenario, skeleton: dict) -> str:
    start, _, nights = trip_window(scenario)
    cost = cost_breakdown(scenario, skeleton)
    travelers = [t for t in scenario.travelers if t.id in cost.per_traveler]
    caps = {t.id: t.personal_budget_ils for t in travelers}
    earliest, latest = ticket_limits(skeleton)
    activities = [a for a in catalog().activities.values() if a["city"] == skeleton["destination"]]
    dates = [start + dt.timedelta(days=n) for n in range(nights + 1)]
    data = {
        "trip_days": [
            {
                "date": str(d),
                "weekday": weekday(d),
                "runnable_activities": [
                    f"{i} {w[0]}-{w[1]}"
                    for i, w in runnable_activities(skeleton, scenario, d).items()
                ],
            }
            for d in dates
        ],
        "first_day_earliest_start": earliest,
        "last_day_latest_end": latest,
        "left_for_activities_ils": scenario.group_budget_ils - cost.total,
        "travelers": [
            {
                "id": t.id,
                "name": t.name,
                "max_steps": t.max_steps,
                "dietary": t.dietary,
                "wishes": t.wishes,
                "left_before_personal_cap_ils": (
                    None if caps[t.id] is None else caps[t.id] - cost.per_traveler[t.id]
                ),
            }
            for t in travelers
        ],
        "activities": [
            {
                **{k: a[k] for k in ACTIVITY_FIELDS},
                "steps_blocked_for": [
                    t.id for t in travelers if t.max_steps is not None and a["steps"] > t.max_steps
                ],
            }
            for a in activities
        ],
    }
    return json.dumps(data, ensure_ascii=False, indent=1, default=dict)


def propose(
    scenario: Scenario, llm, skeleton: dict, previous=None, violations=()
) -> ItineraryProposal:
    user = _context(scenario, skeleton) + feedback_text(previous, violations)
    proposal = ask(llm, ItineraryProposal, PROMPT_PATH.read_text(encoding="utf-8"), user)
    # Wish tradeoffs are facts about the schedule, so code states them instead of the model.
    notes = activity_wish_tradeoffs(scenario, skeleton, proposal)
    return proposal.model_copy(update={"tradeoffs": notes})


def review(scenario: Scenario, plan: dict, proposal_id: str = "proposal") -> AgentReview:
    """The itinerary agent's veto: a hotel that a traveler cannot reach (steps)."""
    violations = check_plan_violations(scenario, plan, budget_is_derived=True)
    return review_as("itinerary", proposal_id, violations)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: run the itinerary agent standalone.")
    parser.add_argument("scenario", help="e.g. s2")
    scenario = load_scenario_model(parser.parse_args().scenario)

    skeleton = analyze(scenario).plan  # the logistics plan this agent is given
    proposal = propose(scenario, get_llm(), skeleton)
    plan = assemble_plan(scenario, skeleton, proposal)
    violations = check_plan_violations(scenario, plan, budget_is_derived=True)
    output = {
        "proposal": proposal.model_dump(),
        "open_violations": [v.model_dump() for v in violations],
        "model": MODEL,
    }
    save_stage3("itinerary", json.loads(_context(scenario, skeleton)), output)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
