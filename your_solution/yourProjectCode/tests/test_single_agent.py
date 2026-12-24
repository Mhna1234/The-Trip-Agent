import json
from types import SimpleNamespace

from trip_team import single_agent


class FakeClient:
    """Mimics client.chat.completions.create without any network call."""

    def __init__(self, content=None, error=None):
        self.content, self.error, self.calls = content, error, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        message = SimpleNamespace(content=self.content)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def test_prompt_file_is_the_prompt_sent_to_the_model(tmp_path):
    client = FakeClient(content='{"scenario_id": "s2", "status": "feasible"}')
    single_agent.run_scenario("s2", client=client, runs_dir=tmp_path)
    sent = client.calls[0]
    assert sent["messages"][0]["content"] == single_agent.PROMPT_PATH.read_text(encoding="utf-8")
    assert sent["temperature"] == 0


def test_raw_output_is_saved_exactly_even_when_it_is_not_json(tmp_path):
    raw = "this is not json {"
    report = single_agent.run_scenario("s2", client=FakeClient(content=raw), runs_dir=tmp_path)
    assert (tmp_path / "single_agent_s2_raw.txt").read_text(encoding="utf-8") == raw
    assert "not valid JSON" in report["error"]
    assert not (tmp_path / "single_agent_s2.json").exists()


def test_api_error_is_recorded_and_does_not_raise(tmp_path):
    report = single_agent.run_scenario(
        "s3", client=FakeClient(error=TimeoutError("slow")), runs_dir=tmp_path
    )
    assert report["error"] == "TimeoutError: slow"
    saved = json.loads((tmp_path / "single_agent_s3_validation.json").read_text(encoding="utf-8"))
    assert saved["error"] == "TimeoutError: slow"
    assert not (tmp_path / "single_agent_s3_raw.txt").exists()


def test_plan_is_validated_but_never_repaired(tmp_path):
    raw = '{"scenario_id": "s2", "status": "feasible", "summary": "ok"}'
    report = single_agent.run_scenario("s2", client=FakeClient(content=raw), runs_dir=tmp_path)
    assert report["plan_status"] == "feasible"
    assert report["validator_failures"]
    assert "leak: unexpected field summary" in report["structure_problems"]
    saved = json.loads((tmp_path / "single_agent_s2.json").read_text(encoding="utf-8"))
    assert saved == json.loads(raw)


def test_one_failing_scenario_does_not_stop_the_next(tmp_path):
    bad_client = FakeClient(error=RuntimeError("x"))
    bad = single_agent.run_scenario("s2", client=bad_client, runs_dir=tmp_path)
    good = single_agent.run_scenario("s3", client=FakeClient(content="{}"), runs_dir=tmp_path)
    assert bad["error"] and "plan_status" in good


def test_non_object_json_is_recorded(tmp_path):
    report = single_agent.run_scenario("s2", client=FakeClient(content="[1, 2]"), runs_dir=tmp_path)
    assert "not an object" in report["error"]
