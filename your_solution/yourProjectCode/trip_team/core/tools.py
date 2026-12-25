"""Deterministic domain helpers: dates, entry rules, accessibility and costs.

Pure functions over the read-only catalog: no LLM, no randomness. Costs follow
rules.json and are checked against the official validator in the tests.
"""
import calendar
import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass

from .models import Scenario, Traveler
from .world import catalog

DOW = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
COST_CATEGORIES = ("transport", "lodging", "activities", "documents", "local_transport")


def parse_date(value: str) -> dt.date:
    return dt.date.fromisoformat(value)


def weekday(date: dt.date) -> str:
    return DOW[date.weekday()]


def trip_window(scenario: Scenario) -> tuple[dt.date, dt.date, int]:
    """Start date, end date and number of nights."""
    start = parse_date(scenario.trip.start_date)
    end = parse_date(scenario.trip.end_date)
    return start, end, (end - start).days


def add_months(date: dt.date, months: int) -> dt.date:
    year, month = divmod(date.month - 1 + months, 12)
    year += date.year
    month += 1
    return dt.date(year, month, min(date.day, calendar.monthrange(year, month)[1]))


def passport_ok(traveler: Traveler, destination: str, trip_end: dt.date) -> bool:
    rule = catalog().rules["destinations"][destination].get("passport")
    if rule is None:
        return True
    expires = parse_date(traveler.passport_expires)
    if rule["type"] == "schengen":
        return expires >= add_months(trip_end, rule["min_validity_months_after_departure"])
    if rule["type"] == "valid_through_stay":
        return expires >= trip_end
    raise ValueError(f"unknown passport rule type: {rule['type']}")


def required_documents(destination: str) -> tuple[str, ...]:
    return tuple(catalog().rules["destinations"][destination]["documents"])


def document_fee(doc_id: str) -> float:
    return catalog().documents[doc_id]["fee_pp_ils"]


def local_transport_per_day(destination: str) -> float:
    return catalog().rules["destinations"][destination]["local_transport_pp_per_day"]


def hotels_in(destination: str) -> list[Mapping]:
    return sorted(
        (h for h in catalog().hotels.values() if h["city"] == destination), key=lambda h: h["id"]
    )


def hotel_fits(hotel: Mapping, traveler: Traveler) -> bool:
    """A hotel is accessible when its steps do not exceed the traveler's limit."""
    return traveler.max_steps is None or hotel["steps"] <= traveler.max_steps


def ticket_options(destination: str, direction: str, date: dt.date) -> list[Mapping]:
    """Tickets running on that weekday, cheapest first (ties broken by id)."""
    day = weekday(date)
    options = [
        t
        for t in catalog().transport.values()
        if t["city"] == destination and t["direction"] == direction and day in t["days"]
    ]
    return sorted(options, key=lambda t: (t["price_pp"], t["id"]))


def ticket_limits(plan: Mapping) -> tuple[str, str]:
    """Earliest activity start on arrival day and latest end on departure day, as HH:MM.

    Same arithmetic as the official validator: arrival plus transfer to the hotel, and departure
    minus the check-in buffer and the transfer to the airport or station.
    """
    cat = catalog()
    info = cat.rules["destinations"][plan["destination"]]
    timing = cat.rules["timing"]
    earliest = latest = 0
    for entry in plan["transport"]:
        ticket = cat.transport[entry["transport_id"]]
        if ticket["direction"] == "outbound":
            earliest = _minutes(ticket["arrive"]) + info["transfer_min"]
        else:
            key = "flight_checkin_buffer_min" if ticket["mode"] == "flight" else "bus_buffer_min"
            latest = _minutes(ticket["depart"]) - timing[key] - info["transfer_min"]
    return _clock(earliest), _clock(latest)


def _minutes(hhmm: str) -> int:
    hours, minutes = hhmm.split(":")
    return int(hours) * 60 + int(minutes)


def _clock(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def activity_window(
    activity: Mapping, date: dt.date, earliest: str | None = None, latest: str | None = None
) -> tuple[str, str] | None:
    """When an activity can run in full on a date, as (from, to) HH:MM, or None.

    Combines the opening days and hours (with the weekday override), the earliest start on the
    arrival day and the latest end on the departure day, and the activity's minimum duration.
    """
    day = weekday(date)
    if day not in activity["days"]:
        return None
    opens, closes = activity.get("hours_override", {}).get(day) or (
        activity["open"],
        activity["close"],
    )
    low = max(_minutes(opens), _minutes(earliest) if earliest else 0)
    high = min(_minutes(closes), _minutes(latest) if latest else 24 * 60)
    return (_clock(low), _clock(high)) if high - low >= activity["duration_min"] else None


def runnable_activities(
    plan: Mapping, scenario: Scenario, date: dt.date
) -> dict[str, tuple[str, str]]:
    """Activity id -> (from, to) for the plan's destination activities that fit the date."""
    start, end, _ = trip_window(scenario)
    earliest, latest = ticket_limits(plan)
    windows = {
        a["id"]: activity_window(
            a, date, earliest if date == start else None, latest if date == end else None
        )
        for a in catalog().activities.values()
        if a["city"] == plan["destination"]
    }
    return {activity_id: window for activity_id, window in windows.items() if window}


@dataclass(frozen=True)
class CostBreakdown:
    total: float
    by_category: dict[str, float]
    per_traveler: dict[str, float]

    def as_budget(self) -> dict:
        return {"total": self.total, "by_category": dict(self.by_category)}


def _num(value: float) -> float:
    return int(value) if float(value).is_integer() else round(value, 2)


def cost_breakdown(scenario: Scenario, plan: Mapping) -> CostBreakdown:
    """Cost of a plan by category and by traveler, following rules.json.

    Transport and activities are charged per participant, a room is charged per
    night and split between its occupants, documents per traveler, and local
    transport per traveler for every trip day.
    """
    cat = catalog()
    start, end, nights = trip_window(scenario)
    all_ids = [t.id for t in scenario.travelers]
    ids = [i for i in (plan.get("traveler_ids") or all_ids) if i in all_ids]
    per_traveler = dict.fromkeys(ids, 0.0)
    by_category = dict.fromkeys(COST_CATEGORIES, 0.0)

    def charge(traveler_id: str, category: str, amount: float) -> None:
        per_traveler[traveler_id] += amount
        by_category[category] += amount

    for entry in plan.get("transport") or []:
        ticket = cat.transport.get(entry.get("transport_id"))
        for traveler_id in entry.get("traveler_ids", []) if ticket else []:
            if traveler_id in per_traveler:
                charge(traveler_id, "transport", ticket["price_pp"])

    for entry in plan.get("lodging") or []:
        hotel = cat.hotels.get(entry.get("hotel_id"))
        if not hotel:
            continue
        stay = (parse_date(entry["check_out"]) - parse_date(entry["check_in"])).days
        if stay <= 0:
            continue
        for room in entry.get("rooms", []):
            nightly = hotel["room_price_per_night"].get(room.get("room_type"))
            if nightly is None:
                continue
            occupants = room.get("traveler_ids", [])
            by_category["lodging"] += nightly * stay
            for traveler_id in occupants:
                if traveler_id in per_traveler:
                    per_traveler[traveler_id] += nightly * stay / max(len(occupants), 1)

    for entry in plan.get("documents") or []:
        document = cat.documents.get(entry.get("doc_id"))
        for traveler_id in set(entry.get("traveler_ids", [])) if document else ():
            if traveler_id in per_traveler:
                charge(traveler_id, "documents", document["fee_pp_ils"])

    for day in plan.get("days") or []:
        for item in day.get("items", []):
            activity = cat.activities.get(item.get("activity_id"))
            for traveler_id in item.get("traveler_ids", []) if activity else []:
                if traveler_id in per_traveler:
                    charge(traveler_id, "activities", activity["price_pp"])

    destination = plan.get("destination")
    if destination in cat.rules["destinations"]:
        daily = local_transport_per_day(destination) * (nights + 1)
        for traveler_id in ids:
            charge(traveler_id, "local_transport", daily)

    return CostBreakdown(
        total=_num(sum(by_category.values())),
        by_category={k: _num(v) for k, v in by_category.items()},
        per_traveler={k: _num(v) for k, v in per_traveler.items()},
    )
