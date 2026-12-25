"""Runs the team on the scenarios and writes the official output files.

    python -m trip_team.run_all            # s1..s4
    python -m trip_team.run_all s2 s4      # only these

A scenario's files are written only if the plan passes the official schema and validator and the
trace passes the trace check. Otherwise the run is reported as an execution failure and nothing
is written (an execution failure is never disguised as an infeasible plan). The same goes for an
exhausted revision limit: it is escalated to a human and no incomplete plan is written.
"""
import argparse
import json
import sys

from trip_team.config import OUTPUTS_DIR
from trip_team.core.oracle import check_final_plan, check_trace
from trip_team.graph import run_scenario
from trip_team.llm import get_llm

SCENARIOS = ("s1", "s2", "s3", "s4")


def run_and_export(scenario_id: str, llm) -> bool:
    state = run_scenario(scenario_id, llm)
    status = state["result"]["status"]
    if status == "escalated":
        print(f"{scenario_id}: revision limit reached, escalated to a human: nothing written")
        return False
    plan, trace = state["result"]["plan"], state["trace"]
    failures, warnings, _ = check_final_plan(scenario_id, plan)
    trace_failures, trace_warnings = check_trace(scenario_id, trace, status)
    for line in [*warnings, *trace_warnings]:
        print(f"  warning: {line}")
    if failures or trace_failures:
        print(f"{scenario_id}: execution failure, nothing written")
        for line in [*failures, *trace_failures]:
            print(f"  {line}")
        return False

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, data in ((f"trip_plan_{scenario_id}", plan), (f"trace_{scenario_id}", trace)):
        text = json.dumps(data, ensure_ascii=False, indent=2)
        (OUTPUTS_DIR / f"{name}.json").write_text(text, encoding="utf-8")
    rounds = max(event["round"] for event in trace)
    print(f"{scenario_id}: {status}, {len(trace)} trace events, {rounds} round(s)")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the trip team on the scenarios.")
    parser.add_argument("scenarios", nargs="*", default=SCENARIOS)
    llm = get_llm()
    ok = True
    for scenario_id in parser.parse_args().scenarios:
        try:
            ok = run_and_export(scenario_id, llm) and ok
        except Exception as exc:  # model, network or inconclusive search: report, keep going
            print(f"{scenario_id}: execution failure: {type(exc).__name__}: {exc}")
            ok = False
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
