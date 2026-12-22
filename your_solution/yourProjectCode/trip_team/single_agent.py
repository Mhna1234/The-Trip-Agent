"""Stage 1: one LLM agent, no tools, no checks. Its failures drive the team design."""
import argparse
import json

from trip_team.config import FORMAT_DIR, MODEL, OUTPUTS_DIR, SOLUTION_DIR, get_client
from trip_team.core.oracle import check_plan
from trip_team.core.world import load_data, load_scenario

SYSTEM_PROMPT = """אתה סוכן תכנון טיולים. תקבל תרחיש טיול (5 מטיילים, תקציב משותף ואילוצים) וחבילת נתונים של עולם הנסיעות.
החזר תוכנית טיול מלאה בפורמט trip_plan, כ-JSON בלבד.

כללים:
- השתמש רק בפריטים מחבילת הנתונים, ורק לפי ה-id שלהם. אל תמציא טיסות, מלונות, פעילויות או מחירים.
- הוסף לפלט שדה "summary": פסקה קצרה בעברית שמסבירה מה בחרת ולמה, ומצהירה אם התוכנית עומדת בתקציב ובאילוצים.
- אם לדעתך אי אפשר לעמוד בכל האילוצים, החזר status "infeasible" עם violated_constraints, question_for_human ו-alternatives.
- אם אפשר, החזר status "feasible".
"""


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


def run(scenario_id):
    scenario = load_scenario(scenario_id)
    response = get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_message(scenario)},
        ],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenarios", nargs="+", help="e.g. s2 s3")
    args = parser.parse_args()
    runs_dir = SOLUTION_DIR / "stage1-single-agent" / "runs"
    runs_dir.mkdir(exist_ok=True)
    for sid in args.scenarios:
        plan = run(sid)
        fails, warns, computed = check_plan(sid, plan)
        (runs_dir / f"single_agent_{sid}.json").write_text(
            json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        report = {"model": MODEL, "failures": fails, "warnings": warns, "computed": computed}
        (runs_dir / f"single_agent_{sid}_validation.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"{sid}: status={plan.get('status')} failures={len(fails)} warnings={len(warns)}")
        for line in fails:
            print("  x", line)


if __name__ == "__main__":
    main()
