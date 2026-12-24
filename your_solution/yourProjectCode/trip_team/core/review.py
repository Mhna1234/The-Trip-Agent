"""The veto engine: turns the official validator's findings into structured vetoes.

The validator (oracle.py) is the single source of truth about what is wrong. This module
only classifies each finding into a typed `ConstraintViolation`, names who detected it and
who must repair it (the veto matrix in stage2-team-design/roles.md), and assembles the
partial plans that the specialists propose into a `trip_plan`.
"""
import copy
import re
from collections.abc import Iterable

from .models import Scenario
from .oracle import category, check_plan
from .protocol import (
    AgentName,
    AgentReview,
    ConstraintViolation,
    Detector,
    ItineraryProposal,
    LogisticsProposal,
    new_violation,
)
from .tools import cost_breakdown

# Who is entitled to detect (veto) each kind of violation, per roles.md. Everything else is
# caught by the Travel Agent's final deterministic gate ("oracle").
DETECTOR: dict[str, Detector] = {
    "group_budget": "budget",
    "personal_budget": "budget",
    "total_mismatch": "budget",
    "arrival_departure_window": "logistics",
    "hotel_steps": "itinerary",
}

_ITEM_ID = re.compile(r"\b(?:[THA]-[A-Z]{3}-[A-Z0-9]+|DOC-[A-Z]+-[A-Z]+)\b")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_STEPS = re.compile(r"לעלות (\d+) מדרגות.*?מקסימום (\d+)")


def _classify(cat: str, text: str) -> str:
    if cat in ("abroad_only", "everyone_travels", "passport"):
        return cat
    if cat == "documents":
        return "unknown_logistics_id" if "לא קיים" in text else "entry_document"
    if cat == "transport":
        return "unknown_logistics_id" if "לא קיים" in text else "transport"
    if cat == "lodging":
        if "סוג חדר" in text:
            return "room_capacity"
        if "לא קיים" in text:
            return "unknown_logistics_id"
        return "room_capacity" if "אנשים" in text else "bed_coverage"
    if cat == "destination":
        return "unknown_logistics_id"
    if cat == "steps":
        return "hotel_steps" if "ב-H-" in text else "activity_steps"
    if cat == "dietary":
        return "diet"
    if cat == "timing":
        return "arrival_departure_window"
    if cat == "overlap":
        return "overlap"
    if cat == "grounding":
        return "unknown_activity_id"
    if cat == "activity":
        for hint, constraint in (
            ("סגורה ביום", "closed_activity"),
            ("פתוחה", "opening_hours"),
            ("דורשת לפחות", "activity_duration"),
            ("ביעד אחר", "unknown_activity_id"),
        ):
            if hint in text:
                return constraint
        return "schedule_format"
    if cat == "days":
        return "schedule_format"
    if cat == "budget":
        if "שונה מהחישוב" in text:
            return "total_mismatch"
        return "personal_budget" if "חורגת מהתקרה" in text else "group_budget"
    return "format"


def _values(constraint_id: str, text: str) -> tuple[float | None, float | None]:
    """(expected, actual) when the message carries them."""
    numbers = [float(n) for n in _NUMBER.findall(text)]
    if constraint_id == "total_mismatch" and len(numbers) >= 2:
        return numbers[1], numbers[0]  # computed total is what was expected
    if constraint_id in ("group_budget", "personal_budget") and len(numbers) >= 2:
        return numbers[1], numbers[0]  # (limit, cost)
    if constraint_id in ("hotel_steps", "activity_steps"):
        match = _STEPS.search(text)
        if match:
            return float(match[2]), float(match[1])
    return None, None


def _travelers(scenario: Scenario, text: str) -> tuple[str, ...]:
    found = []
    for traveler in scenario.travelers:
        # Names can carry a one-letter Hebrew prefix, e.g. "לדנה".
        if re.search(rf"(?<!\w)[לבוהש]?{re.escape(traveler.name)}(?!\w)", text):
            found.append(traveler.id)
    return tuple(found)


def violations_from_failures(
    scenario: Scenario, failures: Iterable[str], *, scheduled: bool = True
) -> list[ConstraintViolation]:
    """Classifies validator messages. `scheduled` says whether the plan already has activities.

    An over-budget plan is repaired by dropping activities first, but only if there are any.
    """
    violations = []
    for message in failures:
        text = message.split(":", 1)[1].strip() if ":" in message else message
        constraint_id = _classify(category(message), text)
        expected, actual = _values(constraint_id, text)
        owner = None
        if constraint_id in ("group_budget", "personal_budget") and not scheduled:
            owner = "logistics"
        violations.append(
            new_violation(
                constraint_id,
                DETECTOR.get(constraint_id, "oracle"),
                message,
                repair_owner=owner,
                traveler_ids=_travelers(scenario, text),
                item_ids=tuple(dict.fromkeys(_ITEM_ID.findall(text))),
                expected=expected,
                actual=actual,
            )
        )
    return violations


def _has_activities(plan: dict) -> bool:
    return any(day.get("items") for day in plan.get("days") or [])


def check_plan_violations(
    scenario: Scenario, plan: dict, *, budget_is_derived: bool = False
) -> list[ConstraintViolation]:
    """Runs the official validator on a (possibly partial) plan and returns structured vetoes.

    Missing envelope fields are filled in, and the budget defaults to our own computed cost, so
    a partial plan is not rejected for what it simply has not decided yet.

    A budget total is only a veto when someone declared it. When it was derived by us (absent, or
    `budget_is_derived`), a mismatch is just the validator skipping items it already reports.
    """
    work = copy.deepcopy(plan)
    work.setdefault("scenario_id", scenario.scenario_id)
    work.setdefault("status", "feasible")
    derived = budget_is_derived or "budget" not in work
    try:
        if "budget" not in work:
            work["budget"] = cost_breakdown(scenario, work).as_budget()
        failures, _, _ = check_plan(scenario.scenario_id, work, scenario.model_dump())
    except Exception as exc:  # the official validator can crash on malformed plans
        detail = f"format: the plan could not be checked ({type(exc).__name__}: {exc})"
        return violations_from_failures(scenario, [detail])
    violations = violations_from_failures(scenario, failures, scheduled=_has_activities(work))
    if derived:
        violations = [v for v in violations if v.constraint_id != "total_mismatch"]
    return violations


def own_violations(violations: Iterable[ConstraintViolation], agent: AgentName):
    """What an agent must fix itself before handing its proposal over."""
    return [v for v in violations if v.repair_owner == agent]


def review_as(
    reviewer: Detector, proposal_id: str, violations: Iterable[ConstraintViolation]
) -> AgentReview:
    """A reviewer may only veto inside its own domain. The Travel Agent's gate sees everything."""
    mine = [
        v for v in violations if reviewer == "travel_agent" or v.detected_by == reviewer
    ]
    return AgentReview(
        proposal_id=proposal_id,
        reviewer=reviewer,
        status="rejected" if mine else "approved",
        violations=mine,
    )


def assemble_plan(
    scenario: Scenario,
    logistics: LogisticsProposal | None = None,
    itinerary: ItineraryProposal | None = None,
) -> dict:
    """Combines the specialists' proposals into a trip_plan with our own computed budget."""
    plan: dict = {"scenario_id": scenario.scenario_id, "status": "feasible"}
    tradeoffs = []
    if logistics:
        plan |= {
            "destination": logistics.destination,
            "traveler_ids": list(logistics.traveler_ids),
            "transport": [t.model_dump(exclude_none=True) for t in logistics.transport],
            "lodging": [x.model_dump(exclude_none=True) for x in logistics.lodging],
            "documents": [d.model_dump(exclude_none=True) for d in logistics.documents],
        }
        tradeoffs += logistics.tradeoffs
    if itinerary:
        plan["days"] = [d.model_dump(exclude_none=True) for d in itinerary.days]
        tradeoffs += itinerary.tradeoffs
    if tradeoffs:
        plan["tradeoffs"] = [t.model_dump(exclude_none=True) for t in tradeoffs]
    plan["budget"] = cost_breakdown(scenario, plan).as_budget()
    return plan
