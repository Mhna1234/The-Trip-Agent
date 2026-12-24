"""Typed messages exchanged between the specialists and the Travel Agent.

Agents never talk to each other: every message below travels through `travel_agent`.
The payload models are also what the LLM fills in, so they avoid free-form dictionaries
(OpenAI strict structured output requires every object to be closed).
"""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..config import MAX_ROUNDS
from .models import Day, Destination, Document, Lodging, Tradeoff, TransportItem

AgentName = Literal["travel_agent", "budget", "logistics", "itinerary"]
Detector = Literal["travel_agent", "budget", "logistics", "itinerary", "oracle"]
ReviewStatus = Literal["approved", "rejected"]
ConstraintId = Literal[
    "group_budget",
    "personal_budget",
    "total_mismatch",
    "allocation",
    "passport",
    "entry_document",
    "transport",
    "bed_coverage",
    "room_capacity",
    "hotel_steps",
    "abroad_only",
    "everyone_travels",
    "closed_activity",
    "opening_hours",
    "overlap",
    "activity_duration",
    "activity_steps",
    "diet",
    "arrival_departure_window",
    "schedule_format",
    "unknown_logistics_id",
    "unknown_activity_id",
    "format",
]

# Who may repair a violation, in order of preference (see stage2-team-design/roles.md).
# Over budget is repaired by dropping activities first, then by cheaper logistics.
REPAIR_OWNERS: dict[str, tuple[AgentName, ...]] = {
    "group_budget": ("itinerary", "logistics"),
    "personal_budget": ("itinerary", "logistics"),
    "total_mismatch": ("budget",),
    "allocation": ("budget",),
    "passport": ("logistics",),
    "entry_document": ("logistics",),
    "transport": ("logistics",),
    "bed_coverage": ("logistics",),
    "room_capacity": ("logistics",),
    "hotel_steps": ("logistics",),
    "abroad_only": ("logistics",),
    "everyone_travels": ("logistics",),
    "closed_activity": ("itinerary",),
    "opening_hours": ("itinerary",),
    "overlap": ("itinerary",),
    "activity_duration": ("itinerary",),
    "activity_steps": ("itinerary",),
    "diet": ("itinerary",),
    "arrival_departure_window": ("itinerary",),
    "schedule_format": ("itinerary",),
    "unknown_logistics_id": ("logistics",),
    "unknown_activity_id": ("itinerary",),
    "format": ("travel_agent",),
}


def repair_owners(constraint_id: str) -> tuple[AgentName, ...]:
    return REPAIR_OWNERS[constraint_id]


class _Message(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ConstraintViolation(_Message):
    """A precise veto: what broke, for whom, expected versus actual, and who must repair it.

    `detected_by` (who found the problem) is deliberately separate from `repair_owner`
    (who must fix it): the budget agent finds an overrun that only itinerary or logistics
    can repair.
    """

    constraint_id: ConstraintId
    detected_by: Detector
    repair_owner: AgentName
    affected_traveler_ids: list[str] = []
    affected_item_ids: list[str] = []
    expected_value: float | None = None
    actual_value: float | None = None
    explanation: str

    @model_validator(mode="after")
    def _owner_can_repair(self):
        if self.repair_owner not in REPAIR_OWNERS[self.constraint_id]:
            raise ValueError(
                f"{self.repair_owner} cannot repair {self.constraint_id}; "
                f"allowed: {REPAIR_OWNERS[self.constraint_id]}"
            )
        return self


def new_violation(
    constraint_id: ConstraintId,
    detected_by: Detector,
    explanation: str,
    *,
    repair_owner: AgentName | None = None,
    traveler_ids: tuple[str, ...] = (),
    item_ids: tuple[str, ...] = (),
    expected: float | None = None,
    actual: float | None = None,
) -> ConstraintViolation:
    """Builds a violation; the repair owner defaults to the preferred one for the constraint."""
    return ConstraintViolation(
        constraint_id=constraint_id,
        detected_by=detected_by,
        repair_owner=repair_owner or REPAIR_OWNERS[constraint_id][0],
        affected_traveler_ids=list(traveler_ids),
        affected_item_ids=list(item_ids),
        expected_value=expected,
        actual_value=actual,
        explanation=explanation,
    )


class AgentReview(_Message):
    proposal_id: str
    reviewer: Detector
    status: ReviewStatus
    violations: list[ConstraintViolation] = []

    @model_validator(mode="after")
    def _status_matches_violations(self):
        if self.status == "approved" and self.violations:
            raise ValueError("an approved review cannot carry violations")
        if self.status == "rejected" and not self.violations:
            raise ValueError("a rejected review needs at least one violation")
        return self


class RevisionRequest(_Message):
    proposal_id: str
    target_agent: AgentName
    violations: list[ConstraintViolation] = Field(min_length=1)
    round: int = Field(ge=1, le=MAX_ROUNDS)

    @model_validator(mode="after")
    def _violations_belong_to_target(self):
        wrong = [v.constraint_id for v in self.violations if v.repair_owner != self.target_agent]
        if wrong:
            raise ValueError(f"violations {wrong} are not owned by {self.target_agent}")
        return self


class BudgetAssessment(_Message):
    """Recommended split of the budget. Flexible: the scenario's limits stay mandatory."""

    lodging_ils: float
    transport_ils: float
    activities_ils: float
    other_ils: float
    preferred_destinations: list[Destination]
    rationale: str


class LogisticsProposal(_Message):
    destination: Destination
    traveler_ids: list[str]
    transport: list[TransportItem]
    lodging: list[Lodging]
    documents: list[Document]
    tradeoffs: list[Tradeoff]
    rationale: str


class ItineraryProposal(_Message):
    days: list[Day]
    tradeoffs: list[Tradeoff]
    rationale: str


Payload = BudgetAssessment | LogisticsProposal | ItineraryProposal
PAYLOAD_OF_AGENT: dict[str, type[BaseModel]] = {
    "budget": BudgetAssessment,
    "logistics": LogisticsProposal,
    "itinerary": ItineraryProposal,
}


class AgentProposal(_Message):
    """Envelope added by code around what the LLM returned."""

    proposal_id: str
    agent_id: Literal["budget", "logistics", "itinerary"]
    round: int = Field(ge=1, le=MAX_ROUNDS)
    payload: Payload

    @model_validator(mode="after")
    def _payload_matches_agent(self):
        expected = PAYLOAD_OF_AGENT[self.agent_id]
        if not isinstance(self.payload, expected):
            raise ValueError(f"{self.agent_id} proposals must carry a {expected.__name__}")
        return self
