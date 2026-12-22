import pytest

from trip_team.core.world import catalog, load_data, load_scenario, load_scenario_model


def test_catalog_resolves_known_ids():
    c = catalog()
    assert "T-ETH-B1" in c.transport
    assert "H-ETH-1" in c.hotels
    assert "A-ETH-06" in c.activities
    assert "DOC-UK-ETA" in c.documents
    assert c.rules["destinations"]["LON"]["documents"] == ("DOC-UK-ETA",)


def test_catalog_is_read_only():
    c = catalog()
    with pytest.raises(TypeError):
        c.hotels["H-ETH-1"]["steps"] = 99
    with pytest.raises(TypeError):
        c.transport["T-NEW"] = {}


def test_load_data_returns_independent_copies():
    first = load_data()
    first["hotels"].clear()
    assert len(load_data()["hotels"]) == 9
    assert catalog().hotels["H-ETH-1"]["id"] == "H-ETH-1"


def test_unknown_ids_empty_for_valid_references():
    plan = {
        "transport": [{"transport_id": "T-ETH-B1"}],
        "lodging": [{"hotel_id": "H-ETH-1"}],
        "days": [{"items": [{"activity_id": "A-ETH-06"}]}],
        "documents": [{"doc_id": "DOC-UK-ETA"}],
    }
    assert catalog().unknown_ids(plan) == []


def test_unknown_ids_finds_invented_items_including_alternatives():
    plan = {
        "days": [{"items": [{"activity_id": "A-ATH-77"}]}],
        "lodging": [{"hotel_id": "H-ETH-1"}],
        "alternatives": [{"transport": [{"transport_id": "T-XXX-1"}]}],
    }
    assert catalog().unknown_ids(plan) == ["A-ATH-77", "T-XXX-1"]


def test_unknown_ids_rejects_id_used_in_wrong_slot():
    plan = {"lodging": [{"hotel_id": "A-ETH-06"}]}
    assert catalog().unknown_ids(plan) == ["A-ETH-06"]


def test_scenario_model_loads_all_four_scenarios():
    for sid in ("s1", "s2", "s3", "s4"):
        scenario = load_scenario_model(sid)
        assert scenario.scenario_id == sid
        assert len(scenario.travelers) == 5
        assert scenario.trip.origin == "TLV"
    assert load_scenario_model("s4").abroad_only is True
    assert load_scenario("s1")["group_budget_ils"] == 38000
