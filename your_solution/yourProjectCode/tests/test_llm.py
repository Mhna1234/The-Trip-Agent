from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from trip_team.infrastructure.llm import LLMError, OpenAILLM, Telemetry


class Answer(BaseModel):
    value: int


class FakeClient:
    """Plays back scripted results (a model, an exception, or a ready completion)."""

    def __init__(self, *script):
        self.script, self.calls = list(script), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self._parse))

    def _parse(self, **kwargs):
        self.calls.append(kwargs)
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, SimpleNamespace):
            return step
        return completion(parsed=step)


def completion(parsed=None, refusal=None):
    message = SimpleNamespace(parsed=parsed, refusal=refusal)
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def invalid_output():
    try:
        Answer.model_validate({"value": "not a number"})
    except Exception as exc:
        return exc


def ask(llm):
    return llm.ask(agent="budget", system="sys", user="usr", response_model=Answer)


def test_success_returns_the_parsed_model_and_sends_the_right_request():
    client = FakeClient(Answer(value=7))
    llm = OpenAILLM(client=client, model="m", temperature=0)
    assert ask(llm) == Answer(value=7)
    sent = client.calls[0]
    assert sent["model"] == "m" and sent["temperature"] == 0
    assert sent["response_format"] is Answer
    assert [m["role"] for m in sent["messages"]] == ["system", "user"]


def test_temperature_can_be_omitted_for_models_that_reject_it():
    client = FakeClient(Answer(value=1))
    ask(OpenAILLM(client=client, temperature=None))
    assert "temperature" not in client.calls[0]


def test_telemetry_is_recorded_per_call():
    llm = OpenAILLM(client=FakeClient(Answer(value=1), Answer(value=2)))
    ask(llm)
    ask(llm)
    totals = llm.telemetry.totals()
    assert totals["calls"] == 2 and totals["errors"] == 0
    assert totals["prompt_tokens"] == 200 and totals["completion_tokens"] == 40
    assert llm.telemetry.calls[0].agent == "budget"


def test_refusal_fails_immediately_without_retry():
    client = FakeClient(completion(refusal="no"), Answer(value=1))
    llm = OpenAILLM(client=client)
    with pytest.raises(LLMError, match="refused"):
        ask(llm)
    assert len(client.calls) == 1
    assert llm.telemetry.totals()["errors"] == 1


def test_invalid_output_is_retried_then_succeeds():
    client = FakeClient(invalid_output(), Answer(value=3))
    llm = OpenAILLM(client=client, max_attempts=2)
    assert ask(llm) == Answer(value=3)
    assert len(client.calls) == 2
    assert [bool(c.error) for c in llm.telemetry.calls] == [True, False]


def test_empty_output_is_retried_and_attempts_are_bounded():
    client = FakeClient(completion(parsed=None), completion(parsed=None), Answer(value=9))
    llm = OpenAILLM(client=client, max_attempts=2)
    with pytest.raises(LLMError, match="unusable output after 2 attempts"):
        ask(llm)
    assert len(client.calls) == 2


def test_api_errors_become_llm_errors_without_extra_attempts():
    client = FakeClient(TimeoutError("slow"), Answer(value=1))
    llm = OpenAILLM(client=client)
    with pytest.raises(LLMError, match="TimeoutError"):
        ask(llm)
    assert len(client.calls) == 1
    assert "TimeoutError" in llm.telemetry.calls[0].error


def test_telemetry_object_can_be_shared_across_clients():
    shared = Telemetry()
    ask(OpenAILLM(client=FakeClient(Answer(value=1)), telemetry=shared))
    ask(OpenAILLM(client=FakeClient(Answer(value=2)), telemetry=shared))
    assert shared.totals()["calls"] == 2


def test_building_the_wrapper_needs_no_api_key():
    assert OpenAILLM().model
