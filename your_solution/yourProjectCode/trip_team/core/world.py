"""Read-only access to the supplied scenarios and travel data.

The dataset is the single source of truth. Nothing here changes it.
"""
import copy
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType

from ..config import DATA_DIR, SCENARIOS_DIR
from .models import Scenario


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@cache
def _raw_data():
    return {
        "rules": _load(DATA_DIR / "rules.json"),
        "transport": _load(DATA_DIR / "transport.json"),
        "hotels": _load(DATA_DIR / "hotels.json"),
        "activities": _load(DATA_DIR / "activities.json"),
    }


def load_data():
    """Fresh JSON-serializable copy of the data files (safe to put in prompts)."""
    return copy.deepcopy(_raw_data())


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    return value


@dataclass(frozen=True)
class Catalog:
    """Deeply read-only catalog, indexed by item id."""

    rules: Mapping
    transport: Mapping
    hotels: Mapping
    activities: Mapping
    documents: Mapping

    def unknown_ids(self, plan: dict) -> list[str]:
        """Ids in a plan (and its alternatives) that do not exist in the dataset."""
        bodies = [plan, *(plan.get("alternatives") or [])]
        unknown = set()
        for body in bodies:
            for kind, item_id in _references(body):
                if not isinstance(item_id, str) or item_id not in getattr(self, kind):
                    unknown.add(str(item_id))
        return sorted(unknown)


def _references(body: dict) -> Iterator[tuple[str, object]]:
    for t in body.get("transport") or []:
        yield "transport", t.get("transport_id")
    for lodging in body.get("lodging") or []:
        yield "hotels", lodging.get("hotel_id")
    for day in body.get("days") or []:
        for item in day.get("items") or []:
            yield "activities", item.get("activity_id")
    for doc in body.get("documents") or []:
        yield "documents", doc.get("doc_id")


@cache
def catalog() -> Catalog:
    raw = _raw_data()
    return Catalog(
        rules=_freeze(raw["rules"]),
        transport=_freeze({t["id"]: t for t in raw["transport"]}),
        hotels=_freeze({h["id"]: h for h in raw["hotels"]}),
        activities=_freeze({a["id"]: a for a in raw["activities"]}),
        documents=_freeze(raw["rules"]["documents"]),
    )


def load_scenario(scenario_id):
    return _load(SCENARIOS_DIR / f"{scenario_id}.json")


def load_scenario_model(scenario_id) -> Scenario:
    return Scenario.model_validate(load_scenario(scenario_id))
