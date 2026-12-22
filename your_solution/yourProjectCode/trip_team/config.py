import os
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True))


def _env(name, default):
    """Environment value, treating an empty or blank value like a missing one."""
    value = os.getenv(name, "").strip()
    return value or default


PROJECT_DIR = Path(__file__).resolve().parents[1]
SOLUTION_DIR = PROJECT_DIR.parent
REPO_DIR = SOLUTION_DIR.parent

DATA_DIR = Path(_env("DATA_DIR", REPO_DIR / "instructions_and_data" / "data"))
SCENARIOS_DIR = Path(_env("SCENARIOS_DIR", REPO_DIR / "instructions_and_data" / "scenarios"))
FORMAT_DIR = REPO_DIR / "instructions_and_data" / "output-format"
TRIP_PLAN_SCHEMA_PATH = FORMAT_DIR / "trip_plan.schema.json"
VALIDATOR_PATH = REPO_DIR / "instructions_and_data" / "selfValidationTool" / "validate.py"
OUTPUTS_DIR = Path(_env("OUTPUTS_DIR", SOLUTION_DIR / "outputs"))

MODEL = _env("OPENAI_MODEL", "gpt-4.1")
LLM_TIMEOUT_S = float(_env("LLM_TIMEOUT_S", "60"))
LLM_MAX_RETRIES = int(_env("LLM_MAX_RETRIES", "2"))

# Challenge rule: at most 3 revision rounds, then escalate.
MAX_ROUNDS = 3


def get_client():
    from openai import OpenAI

    if not _env("OPENAI_API_KEY", ""):
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Copy .env.example to .env (next to requirements.txt) "
            "and fill it in."
        )
    return OpenAI(timeout=LLM_TIMEOUT_S, max_retries=LLM_MAX_RETRIES)
