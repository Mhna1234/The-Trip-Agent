"""Stage 1: one LLM agent, no tools, no checks, no repair.

Its failures drive the team design, so original model responses are preserved
exactly as returned and nothing here corrects the model's output.
"""
import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from trip_team.config import FORMAT_DIR, MODEL, SOLUTION_DIR, get_client
from trip_team.core.oracle import check_plan, structure_problems
from trip_team.core.world import load_data, load_scenario

PROMPT_PATH = Path(__file__).parent / "agents" / "prompts" / "single_agent.md"
RUNS_DIR = SOLUTION_DIR / "stage1-single-agent" / "runs"
TEMPERATURE = 0


def build_user_message(scenario):
    data = load_data()
    schema = (FORMAT_DIR / "trip_plan.schema.json").read_text(encoding="utf-8")
    return (
        f"## תרחיש\n{json.dumps(scenario, ensure_ascii=False, indent=1)}\n\n"
        f"## חבילת הנתונים\n"
        f"### rules.json\n{json.dumps(data['rules'], ensure_ascii=False)}\n"
        f"### transport.json\n{json.dumps(data['transport'], ensure_ascii=False)}\n"
        f"### hotels.json\n{json.dumps(data['hotels'], ensure_ascii=False)}\n"
        f"### activities.json\n{json.dumps(data['activities'], ensure_ascii=False)}\n\n"
        f"## סכמת הפלט (trip_plan)\n{schema}"
    )


def _save(path, text):
    path.write_text(text, encoding="utf-8")


def _validate(scenario_id, plan):
    """Official validator verdict on the parsed plan. The plan itself is never repaired."""
    if not isinstance(plan, dict):
        return {"error": "model output is valid JSON but not an object"}
    try:
        failures, warnings, computed = check_plan(scenario_id, plan)
        return {
            "plan_status": plan.get("status"),
            "validator_failures": failures,
            "validator_warnings": warnings,
            "computed": computed,
            "structure_problems": structure_problems(plan),
        }
    except Exception as exc:  # the official validator can crash on malformed plans
        return {
            "plan_status": plan.get("status"),
            "validator_crash": f"{type(exc).__name__}: {exc}",
        }


def run_scenario(scenario_id, client=None, runs_dir=RUNS_DIR):
    """Runs the baseline once and saves the evidence. Never raises: errors are recorded."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    system_prompt = PROMPT_PATH.read_text(encoding="utf-8")
    stem = f"single_agent_{scenario_id}"
    report = {
        "scenario_id": scenario_id,
        "model": MODEL,
        "temperature": TEMPERATURE,
        "system_prompt_sha256": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    try:
        scenario = load_scenario(scenario_id)
        response = (client or get_client()).chat.completions.create(
            model=MODEL,
            temperature=TEMPERATURE,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": build_user_message(scenario)},
            ],
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content or ""
        usage = response.usage
        report["usage"] = (
            {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens}
            if usage
            else None
        )
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        report_path = runs_dir / f"{stem}_validation.json"
        _save(report_path, json.dumps(report, ensure_ascii=False, indent=2))
        return report

    # The original response is written first, before any parsing.
    _save(runs_dir / f"{stem}_raw.txt", raw)
    try:
        plan = json.loads(raw)
    except json.JSONDecodeError as exc:
        report["error"] = f"model output is not valid JSON: {exc}"
    else:
        _save(runs_dir / f"{stem}.json", json.dumps(plan, ensure_ascii=False, indent=2))
        report.update(_validate(scenario_id, plan))
    _save(runs_dir / f"{stem}_validation.json", json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="Run the Stage 1 single-agent baseline.")
    parser.add_argument("scenarios", nargs="+", help="e.g. s2 s3")
    args = parser.parse_args()
    for sid in args.scenarios:
        report = run_scenario(sid)
        failures = report.get("validator_failures", [])
        print(f"{sid}: plan_status={report.get('plan_status')} validator_failures={len(failures)}")
        if report.get("error") or report.get("validator_crash"):
            print("  !", report.get("error") or report.get("validator_crash"))
        for line in failures:
            print("  x", line)


if __name__ == "__main__":
    main()
