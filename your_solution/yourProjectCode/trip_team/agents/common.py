"""Small helpers shared by the three specialists."""
import json

from trip_team.config import SOLUTION_DIR


def feedback_text(previous, violations) -> str:
    """The correction block appended to a prompt when the Travel Agent sends a veto back."""
    if not violations:
        return ""
    problems = "\n".join(f"- {v.explanation}" for v in violations)
    return (
        f"\n\n## תיקון נדרש\nההצעה הקודמת שלך:\n{previous.model_dump_json(indent=1)}\n"
        f"הבעיות שנמצאו:\n{problems}\nתקן את ההצעה."
    )


def save_stage3(agent: str, test_input: dict, test_output: dict) -> None:
    """Writes the Stage 3 evidence of a standalone run."""
    folder = SOLUTION_DIR / "stage3-agents" / agent
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in (("test_input.json", test_input), ("test_output.json", test_output)):
        (folder / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
