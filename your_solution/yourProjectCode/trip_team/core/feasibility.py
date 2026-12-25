"""Deterministic feasibility analysis.

Activities are optional in the official validator, so the cheapest legal plan is a
skeleton: transport, lodging and entry documents. If that skeleton breaks a hard
constraint, every richer plan does too. The search is exhaustive over destinations,
room layouts and hotels, and it distinguishes three outcomes:

- FEASIBLE: a legal plan exists (the cheapest one is returned).
- INFEASIBLE: no legal plan exists, proven by a structural rule or a lower bound
  that holds for any arrangement.
- INCONCLUSIVE: the search found nothing but no proof applies (for example a tight
  personal cap that only a night-by-night room rotation could satisfy). This is never
  reported as infeasible.
"""
import itertools
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum

from .models import Scenario, Traveler
from .tools import (
    CostBreakdown,
    cost_breakdown,
    document_fee,
    hotel_fits,
    hotels_in,
    local_transport_per_day,
    passport_ok,
    required_documents,
    ticket_options,
    trip_window,
)
from .world import catalog

RELAXATIONS = ("budget", "passport", "abroad_only", "everyone_travels")


class Outcome(StrEnum):
    FEASIBLE = "feasible"
    INFEASIBLE = "infeasible"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class Reason:
    """Why a destination cannot work. `limit` is the allowed value, `minimum` the best possible."""

    code: str
    destination: str | None = None
    traveler_ids: tuple[str, ...] = ()
    limit: float | None = None
    minimum: float | None = None


@dataclass(frozen=True)
class Analysis:
    outcome: Outcome
    relaxed: frozenset[str]
    plan: dict | None = None
    cost: CostBreakdown | None = None
    reasons: tuple[Reason, ...] = ()


@dataclass(frozen=True)
class _Found:
    plan: dict
    cost: CostBreakdown


def _matchings(ids: Sequence[str]) -> Iterator[tuple[tuple[str, ...], ...]]:
    """Every way to seat travelers in rooms of one or two."""
    if not ids:
        yield ()
        return
    first, rest = ids[0], ids[1:]
    for rooms in _matchings(rest):
        yield ((first,), *rooms)
    for k, partner in enumerate(rest):
        for rooms in _matchings(rest[:k] + rest[k + 1 :]):
            yield ((first, partner), *rooms)


def _room_options(hotels: Iterable, occupants: Sequence[Traveler]) -> list[tuple]:
    """(price per night, hotel id, room type) for hotels all occupants can reach, cheapest first."""
    capacities = catalog().rules["room_types"]
    options = []
    for hotel in hotels:
        if not all(hotel_fits(hotel, t) for t in occupants):
            continue
        for room_type, capacity in capacities.items():
            price = hotel["room_price_per_night"].get(room_type)
            if price is not None and len(occupants) <= capacity:
                options.append((price, hotel["id"], room_type))
    return sorted(options)


def _build_plan(scenario, destination, ids, outbound, returning, rooms, picks) -> _Found:
    start, end = scenario.trip.start_date, scenario.trip.end_date
    by_hotel: dict[str, list] = {}
    for room, (_, hotel_id, room_type) in zip(rooms, picks, strict=True):
        by_hotel.setdefault(hotel_id, []).append(
            {"room_type": room_type, "traveler_ids": list(room)}
        )
    plan = {
        "scenario_id": scenario.scenario_id,
        "status": "feasible",
        "destination": destination,
        "traveler_ids": list(ids),
        "transport": [
            {"transport_id": outbound["id"], "date": start, "traveler_ids": list(ids)},
            {"transport_id": returning["id"], "date": end, "traveler_ids": list(ids)},
        ],
        "lodging": [
            {"hotel_id": hotel_id, "check_in": start, "check_out": end, "rooms": hotel_rooms}
            for hotel_id, hotel_rooms in sorted(by_hotel.items())
        ],
        "documents": [
            {"doc_id": doc, "traveler_ids": list(ids)} for doc in required_documents(destination)
        ],
    }
    cost = cost_breakdown(scenario, plan)
    plan["budget"] = cost.as_budget()
    return _Found(plan, cost)


def _analyze_destination(scenario, destination, ids, relaxed):
    """Returns (found | None, reasons, conclusive)."""
    info = catalog().rules["destinations"][destination]
    start, end, nights = trip_window(scenario)
    travelers = [t for t in scenario.travelers if t.id in ids]

    if scenario.abroad_only and not info["abroad"] and "abroad_only" not in relaxed:
        return None, (Reason("abroad_only", destination),), True
    if "passport" not in relaxed:
        expired = tuple(t.id for t in travelers if not passport_ok(t, destination, end))
        if expired:
            return None, (Reason("passport", destination, expired),), True
    outbound = ticket_options(destination, "outbound", start)
    returning = ticket_options(destination, "return", end)
    if not outbound or not returning:
        return None, (Reason("transport", destination),), True
    hotels = hotels_in(destination)
    stranded = tuple(t.id for t in travelers if not any(hotel_fits(h, t) for h in hotels))
    if stranded:
        return None, (Reason("accessibility", destination, stranded),), True

    base = (
        outbound[0]["price_pp"]
        + returning[0]["price_pp"]
        + sum(document_fee(d) for d in required_documents(destination))
        + local_transport_per_day(destination) * (nights + 1)
    )
    by_id = {t.id: t for t in travelers}
    group_cap = None if "budget" in relaxed else scenario.group_budget_ils
    caps = {} if "budget" in relaxed else {
        t.id: t.personal_budget_ils for t in travelers if t.personal_budget_ils is not None
    }

    best = None
    floor = None  # cheapest total ignoring personal caps, valid for any night-by-night arrangement
    for rooms in _matchings(tuple(ids)):
        picks, uncapped = [], 0.0
        for room in rooms:
            occupants = [by_id[i] for i in room]
            options = _room_options(hotels, occupants)
            if not options:
                uncapped = None
                break
            uncapped += options[0][0] * nights
            picks.append(
                next(
                    (
                        o
                        for o in options
                        if all(
                            caps.get(i) is None or base + o[0] * nights / len(room) <= caps[i]
                            for i in room
                        )
                    ),
                    None,
                )
            )
        if uncapped is None:
            continue
        candidate = base * len(ids) + uncapped
        floor = candidate if floor is None else min(floor, candidate)
        if any(p is None for p in picks):
            continue
        total = base * len(ids) + sum(p[0] * nights for p in picks)
        if group_cap is not None and total > group_cap:
            continue
        if best is None or total < best[0]:
            best = (total, rooms, picks)

    if best:
        _, rooms, picks = best
        found = _build_plan(scenario, destination, ids, outbound[0], returning[0], rooms, picks)
        return found, (), True

    reasons = []
    if group_cap is not None and floor is not None and floor > group_cap:
        reasons.append(Reason("budget_group", destination, (), group_cap, floor))
    for traveler in travelers:
        cap = caps.get(traveler.id)
        if cap is None:
            continue
        # Lowest possible share of a room, whatever the roommate: valid for any rotation.
        per_night = min(
            min(h["room_price_per_night"]["single"], h["room_price_per_night"]["double"] / 2)
            for h in hotels
            if hotel_fits(h, traveler)
        )
        lowest = base + per_night * nights
        if lowest > cap:
            reasons.append(Reason("budget_personal", destination, (traveler.id,), cap, lowest))
    if reasons:
        return None, tuple(reasons), True
    return None, (Reason("search_exhausted", destination),), False


def _analyze_ids(scenario: Scenario, ids: tuple[str, ...], relaxed: frozenset[str]) -> Analysis:
    found, reasons, conclusive = [], [], True
    for destination in scenario.destinations_allowed:
        result, why, sure = _analyze_destination(scenario, destination, ids, relaxed)
        if result:
            found.append(result)
        reasons.extend(why)
        conclusive = conclusive and sure
    if found:
        best = min(found, key=lambda f: (f.cost.total, f.plan["destination"]))
        return Analysis(Outcome.FEASIBLE, relaxed, best.plan, best.cost)
    outcome = Outcome.INFEASIBLE if conclusive else Outcome.INCONCLUSIVE
    return Analysis(outcome, relaxed, reasons=tuple(reasons))


def analyze(scenario: Scenario, relaxed: Iterable[str] = ()) -> Analysis:
    """Cheapest legal skeleton plan under the given relaxed constraints, or why none exists."""
    relaxed = frozenset(relaxed)
    unknown = relaxed - set(RELAXATIONS)
    if unknown:
        raise ValueError(f"unknown relaxations: {sorted(unknown)}")
    everyone = tuple(t.id for t in scenario.travelers)
    full = _analyze_ids(scenario, everyone, relaxed)
    if "everyone_travels" not in relaxed or full.outcome is Outcome.FEASIBLE:
        return full
    conclusive = full.outcome is Outcome.INFEASIBLE
    for size in range(len(everyone) - 1, 0, -1):
        results = [
            _analyze_ids(scenario, combo, relaxed)
            for combo in itertools.combinations(everyone, size)
        ]
        feasible = [r for r in results if r.outcome is Outcome.FEASIBLE]
        if feasible:
            return min(feasible, key=lambda r: (r.cost.total, r.plan["traveler_ids"]))
        conclusive = conclusive and all(r.outcome is Outcome.INFEASIBLE for r in results)
    outcome = Outcome.INFEASIBLE if conclusive else Outcome.INCONCLUSIVE
    return Analysis(outcome, relaxed, reasons=full.reasons)


def by_destination(scenario: Scenario) -> dict[str, Analysis]:
    """The cheapest legal plan (or the reasons it is blocked) for each allowed destination."""
    return {
        d: analyze(scenario.model_copy(update={"destinations_allowed": [d]}))
        for d in scenario.destinations_allowed
    }


def alternatives(scenario: Scenario, minimum: int = 2) -> list[Analysis]:
    """Feasible plans under minimal relaxations, smallest relaxation sets first.

    Only used when the scenario is proven infeasible. Combined relaxations appear only
    when no single relaxation (or smaller combination) already gives a plan.
    """
    if analyze(scenario).outcome is not Outcome.INFEASIBLE:
        return []
    found: list[Analysis] = []
    for size in range(1, len(RELAXATIONS) + 1):
        for combo in itertools.combinations(RELAXATIONS, size):
            if any(f.relaxed <= set(combo) for f in found):
                continue
            result = analyze(scenario, combo)
            if result.outcome is Outcome.FEASIBLE:
                found.append(result)
        if len(found) >= minimum:
            break
    return sorted(found, key=lambda a: (len(a.relaxed), a.cost.total, sorted(a.relaxed)))


def as_alternative(analysis: Analysis, plan: dict | None = None) -> dict:
    """A relaxed plan in the official `alternatives` format (plan fields plus `relaxes`).

    `plan` is the same plan after an itinerary was added; by default the code-built skeleton.
    """
    body = {k: v for k, v in (plan or analysis.plan).items() if k != "scenario_id"}
    body["relaxes"] = [r for r in RELAXATIONS if r in analysis.relaxed]
    return body
