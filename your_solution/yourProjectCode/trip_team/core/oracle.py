"""Deterministic plan checker.

Wraps the official validate.py (never modified) so the team and the final
grader agree on every rule, and adds the final-output gate: the official JSON
schema, no leaked internal fields, and no mutation of the caller's data.
Messages look like "<category>: <text>".
"""
import copy
import importlib.util
import json
from functools import lru_cache

from jsonschema import Draft202012Validator
from pydantic import ValidationError

from ..config import DATA_DIR, TRIP_PLAN_SCHEMA_PATH, VALIDATOR_PATH
from .models import TripPlan
from .world import load_scenario

TRACE_KEYS = frozenset({"step", "agent", "action", "summary", "round"})


@lru_cache(maxsize=1)
def _validator():
    spec = importlib.util.spec_from_file_location("trip_validate", VALIDATOR_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, module.World(str(DATA_DIR))


@lru_cache(maxsize=1)
def _schema_validator():
    schema = json.loads(TRIP_PLAN_SCHEMA_PATH.read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def _path(parts):
    return "/".join(str(p) for p in parts) or "(root)"


def check_plan(scenario_id, plan, scenario=None):
    """Runs the official validator. Returns (failures, warnings, computed).

    Works on deep copies: the validator writes scratch fields into the plan.
    """
    module, world = _validator()
    scn = copy.deepcopy(scenario) if scenario is not None else load_scenario(scenario_id)
    work = copy.deepcopy(plan)
    fails, warns = module.check_trip_plan(world, scn, work)
    return fails, warns, work.get("_computed")


def structure_problems(plan):
    """Official JSON schema errors plus leaked or unknown fields."""
    problems = [
        f"schema: {_path(e.absolute_path)}: {e.message}"
        for e in _schema_validator().iter_errors(plan)
    ]
    try:
        TripPlan.model_validate(plan)
    except ValidationError as exc:
        for err in exc.errors():
            where = _path(err["loc"])
            if err["type"] == "extra_forbidden":
                problems.append(f"leak: unexpected field {where}")
            else:
                problems.append(f"schema: {where}: {err['msg']}")
    return list(dict.fromkeys(problems))


def check_final_plan(scenario_id, plan, scenario=None):
    """Gate before writing trip_plan_<id>.json. Returns (failures, warnings, computed)."""
    problems = structure_problems(plan)
    if problems:
        return problems, [], None
    return check_plan(scenario_id, plan, scenario)


def check_trace(scenario_id, trace, status, scenario=None):
    """Gate before writing trace_<id>.json. Returns (failures, warnings)."""
    module, _ = _validator()
    scn = copy.deepcopy(scenario) if scenario is not None else load_scenario(scenario_id)
    fails = []
    if isinstance(trace, list):
        for n, event in enumerate(trace, 1):
            if not isinstance(event, dict):
                fails.append(f"trace: line {n} is not an object")
            elif set(event) - TRACE_KEYS:
                extra = ", ".join(sorted(set(event) - TRACE_KEYS))
                fails.append(f"leak: trace line {n} has unexpected fields: {extra}")
    if fails:
        return fails, []
    return module.check_trace(copy.deepcopy(trace), scn, status)


def category(message):
    return message.split(":", 1)[0].replace("alternative ", "").strip()
