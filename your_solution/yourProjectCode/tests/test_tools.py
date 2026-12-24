import datetime as dt
import json
import random

from trip_team.config import FORMAT_DIR
from trip_team.core import tools
from trip_team.core.models import Scenario
from trip_team.core.oracle import _validator, check_plan
from trip_team.core.world import catalog, load_scenario, load_scenario_model

ALL_IDS = ["noa", "dana", "itai", "ran", "yael"]


def _example():
    scenario = json.loads((FORMAT_DIR / "example_scenario.json").read_text(encoding="utf-8"))
    plan = json.loads((FORMAT_DIR / "example_trip_plan.json").read_text(encoding="utf-8"))
    return scenario, plan


def _traveler(**overrides):
    raw = load_scenario("s1")["travelers"][0] | overrides
    return Scenario.model_validate(
        {**load_scenario("s1"), "travelers": [raw]}
    ).travelers[0]


def test_add_months_matches_the_official_validator():
    official = _validator()[0].add_months
    for date in (dt.date(2027, 3, 11), dt.date(2027, 1, 31), dt.date(2028, 2, 29)):
        for months in (0, 1, 3, 12):
            assert tools.add_months(date, months) == official(date, months)


def test_schengen_passport_boundary():
    end = dt.date(2027, 3, 11)
    need = tools.add_months(end, 3)
    assert tools.passport_ok(_traveler(passport_expires=need.isoformat()), "ATH", end)
    day_before = (need - dt.timedelta(days=1)).isoformat()
    assert not tools.passport_ok(_traveler(passport_expires=day_before), "ATH", end)


def test_uk_passport_must_cover_the_stay_only():
    end = dt.date(2027, 3, 11)
    assert tools.passport_ok(_traveler(passport_expires="2027-03-11"), "LON", end)
    assert not tools.passport_ok(_traveler(passport_expires="2027-03-10"), "LON", end)


def test_domestic_destination_has_no_passport_rule():
    assert tools.passport_ok(_traveler(passport_expires="2000-01-01"), "ETH", dt.date(2027, 3, 11))


def test_required_documents_and_fee():
    assert tools.required_documents("LON") == ("DOC-UK-ETA",)
    assert tools.required_documents("ATH") == ()
    assert tools.document_fee("DOC-UK-ETA") == 75


def test_hotel_fits_uses_the_traveler_step_limit():
    hotel = catalog().hotels["H-ETH-2"]  # 4 steps
    assert tools.hotel_fits(hotel, _traveler(max_steps=4))
    assert not tools.hotel_fits(hotel, _traveler(max_steps=3))
    assert tools.hotel_fits(hotel, _traveler(max_steps=None))


def test_ticket_options_follow_weekdays_and_sort_by_price():
    sunday = dt.date(2027, 3, 7)
    saturday = dt.date(2027, 3, 13)
    options = tools.ticket_options("ETH", "outbound", sunday)
    assert options[0]["id"] == "T-ETH-B1"
    assert [t["price_pp"] for t in options] == sorted(t["price_pp"] for t in options)
    assert tools.ticket_options("ETH", "outbound", saturday) == []
    assert all(t["direction"] == "return" for t in tools.ticket_options("LON", "return", sunday))


def test_cost_arithmetic_checked_by_hand():
    scenario = load_scenario_model("s1")
    plan = {
        "destination": "ETH",
        "traveler_ids": ["noa", "dana"],
        "transport": [
            {"transport_id": "T-ETH-B1", "date": "2027-03-07", "traveler_ids": ["noa", "dana"]},
            {"transport_id": "T-ETH-B2", "date": "2027-03-11", "traveler_ids": ["noa", "dana"]},
        ],
        "lodging": [
            {
                "hotel_id": "H-ETH-1",
                "check_in": "2027-03-07",
                "check_out": "2027-03-11",
                "rooms": [{"room_type": "double", "traveler_ids": ["noa", "dana"]}],
            }
        ],
    }
    cost = tools.cost_breakdown(scenario, plan)
    # bus 120 each way per person, one double at 900 for 4 nights shared by two
    assert cost.by_category["transport"] == 480
    assert cost.by_category["lodging"] == 3600
    assert cost.total == 4080
    assert cost.per_traveler == {"noa": 2040, "dana": 2040}


def test_cost_of_london_includes_eta_and_local_transport():
    scenario = load_scenario_model("s1")
    plan = {
        "destination": "LON",
        "traveler_ids": ["noa"],
        "documents": [{"doc_id": "DOC-UK-ETA", "traveler_ids": ["noa"]}],
    }
    cost = tools.cost_breakdown(scenario, plan)
    assert cost.by_category["documents"] == 75
    assert cost.by_category["local_transport"] == 70 * 5  # 5 trip days


def test_official_example_cost_matches_its_declared_budget():
    scenario, plan = _example()
    cost = tools.cost_breakdown(Scenario.model_validate(scenario), plan)
    assert cost.total == plan["budget"]["total"]
    assert cost.by_category == plan["budget"]["by_category"]


def _random_plan(rng, scenario):
    start, end, _ = tools.trip_window(scenario)
    destination = rng.choice(["ETH", "ATH", "LON"])
    ids = rng.sample(ALL_IDS, rng.randint(1, 5))
    outbound = rng.choice(tools.ticket_options(destination, "outbound", start))
    returning = rng.choice(tools.ticket_options(destination, "return", end))
    hotels = tools.hotels_in(destination)
    rooms, pool = [], ids[:]
    rng.shuffle(pool)
    while pool:
        size = min(len(pool), rng.randint(1, 2))
        occupants, pool = pool[:size], pool[size:]
        room_type = "double" if size == 2 else rng.choice(["single", "double"])
        rooms.append((rng.choice(hotels)["id"], room_type, occupants))
    lodging = {}
    for hotel_id, room_type, occupants in rooms:
        lodging.setdefault(hotel_id, []).append({"room_type": room_type, "traveler_ids": occupants})
    days = []
    for offset in range((end - start).days + 1):
        date = start + dt.timedelta(days=offset)
        open_here = [
            a
            for a in catalog().activities.values()
            if a["city"] == destination and tools.weekday(date) in a["days"]
        ]
        items = [
            {
                "activity_id": a["id"],
                "start": "09:00",
                "end": "10:00",
                "traveler_ids": rng.sample(ids, rng.randint(1, len(ids))),
            }
            for a in rng.sample(open_here, rng.randint(0, min(3, len(open_here))))
        ]
        days.append({"date": date.isoformat(), "items": items})
    documents = [
        {"doc_id": doc, "traveler_ids": rng.sample(ids, rng.randint(0, len(ids)))}
        for doc in tools.required_documents(destination)
    ]
    return {
        "scenario_id": scenario.scenario_id,
        "status": "feasible",
        "destination": destination,
        "traveler_ids": ids,
        "transport": [
            {"transport_id": outbound["id"], "date": start.isoformat(), "traveler_ids": ids},
            {"transport_id": returning["id"], "date": end.isoformat(), "traveler_ids": ids},
        ],
        "lodging": [
            {
                "hotel_id": h,
                "check_in": start.isoformat(),
                "check_out": end.isoformat(),
                "rooms": r,
            }
            for h, r in lodging.items()
        ],
        "days": days,
        "documents": documents,
        "budget": {"total": 0},
    }


def test_cost_matches_the_official_validator_on_random_plans():
    rng = random.Random(20261224)
    for sid in ("s1", "s2"):
        scenario = load_scenario_model(sid)
        for _ in range(150):
            plan = _random_plan(rng, scenario)
            _, _, official = check_plan(sid, plan)
            mine = tools.cost_breakdown(scenario, plan)
            assert abs(mine.total - official["total"]) <= 1, plan
            for name, value in official["by_category"].items():
                assert abs(mine.by_category[name] - value) <= 1, (name, plan)
            for traveler_id, value in official["per_traveler"].items():
                assert abs(mine.per_traveler[traveler_id] - value) <= 1, (traveler_id, plan)
