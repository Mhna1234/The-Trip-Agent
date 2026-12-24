import pytest


class ScriptedLLM:
    """Plays back prepared answers and records what the agent sent."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    def ask(self, *, agent, system, user, response_model):
        self.calls.append({"agent": agent, "system": system, "user": user, "model": response_model})
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def scripted_llm():
    return ScriptedLLM
