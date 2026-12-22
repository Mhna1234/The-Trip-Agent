"""Typed models for scenarios (input) and trip plans (official output format).

The trip-plan models forbid unknown fields. That is how internal data
(reasoning, telemetry, validator scratch fields) is kept out of the outputs.
"""
from typing import Literal

from pydantic import BaseModel, ConfigDict

Destination = Literal["ETH", "ATH", "LON"]
Relaxation = Literal["budget", "passport", "abroad_only", "everyone_travels"]


class _Input(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Traveler(_Input):
    id: str
    name: str
    passport_expires: str
    max_steps: int | None = None
    dietary: str | None = None
    personal_budget_ils: int | None = None
    wishes: list[str] = []
    notes: str = ""


class Trip(_Input):
    start_date: str
    end_date: str
    origin: str


class Scenario(_Input):
    scenario_id: str
    title: str
    story: str = ""
    trip: Trip
    group_budget_ils: int
    abroad_only: bool
    destinations_allowed: list[Destination]
    travelers: list[Traveler]


class TransportItem(_Strict):
    transport_id: str
    date: str
    traveler_ids: list[str]


class Room(_Strict):
    room_type: Literal["single", "double"]
    traveler_ids: list[str]


class Lodging(_Strict):
    hotel_id: str
    check_in: str
    check_out: str
    rooms: list[Room]


class ActivityItem(_Strict):
    activity_id: str
    start: str
    end: str
    traveler_ids: list[str]


class Day(_Strict):
    date: str
    items: list[ActivityItem]


class Document(_Strict):
    doc_id: str
    traveler_ids: list[str]


class Budget(_Strict):
    total: float
    by_category: dict[str, float] | None = None


class Tradeoff(_Strict):
    issue: str
    decision: str
    reason: str
    traveler_id: str | None = None


class _PlanBody(_Strict):
    scenario_id: str | None = None
    status: Literal["feasible", "infeasible"] | None = None
    destination: Destination | None = None
    traveler_ids: list[str] | None = None
    transport: list[TransportItem] | None = None
    lodging: list[Lodging] | None = None
    days: list[Day] | None = None
    documents: list[Document] | None = None
    budget: Budget | None = None
    tradeoffs: list[Tradeoff] | None = None


class Alternative(_PlanBody):
    """A full conditional plan that relaxes one or more constraints."""

    relaxes: list[Relaxation]


class TripPlan(_PlanBody):
    scenario_id: str
    status: Literal["feasible", "infeasible"]
    violated_constraints: list[str] | None = None
    question_for_human: str | None = None
    alternatives: list[Alternative] | None = None
