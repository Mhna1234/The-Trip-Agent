import importlib

import pytest

from trip_team import config


@pytest.fixture
def reload_config(monkeypatch):
    def _reload(**env):
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        return importlib.reload(config)

    yield _reload
    monkeypatch.undo()
    importlib.reload(config)


def test_empty_values_fall_back_to_defaults(reload_config):
    cfg = reload_config(
        OPENAI_MODEL="",
        LLM_TIMEOUT_S="  ",
        LLM_MAX_RETRIES="",
        DATA_DIR="",
        SCENARIOS_DIR="",
        OUTPUTS_DIR="",
    )
    assert cfg.MODEL == "gpt-4.1"
    assert cfg.LLM_TIMEOUT_S == 60.0
    assert cfg.LLM_MAX_RETRIES == 2
    assert cfg.DATA_DIR == cfg.REPO_DIR / "instructions_and_data" / "data"
    assert cfg.OUTPUTS_DIR == cfg.SOLUTION_DIR / "outputs"


def test_explicit_values_override_defaults(reload_config):
    cfg = reload_config(OPENAI_MODEL="some-model", LLM_TIMEOUT_S="5", LLM_MAX_RETRIES="0")
    assert cfg.MODEL == "some-model"
    assert cfg.LLM_TIMEOUT_S == 5.0
    assert cfg.LLM_MAX_RETRIES == 0


def test_paths_point_to_existing_challenge_files():
    assert config.DATA_DIR.is_dir()
    assert config.SCENARIOS_DIR.is_dir()
    assert config.VALIDATOR_PATH.is_file()
    assert config.TRIP_PLAN_SCHEMA_PATH.is_file()


def test_round_limit_is_the_challenge_limit():
    assert config.MAX_ROUNDS == 3


def test_missing_api_key_raises_a_clear_error(reload_config):
    cfg = reload_config(OPENAI_API_KEY="")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY is missing"):
        cfg.get_client()
