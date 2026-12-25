import pytest


class ScriptedLLM:
    """A stand-in for the chat model: plays back prepared answers and records the prompts."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    def with_structured_output(self, model):
        outer = self

        class _Structured:
            def invoke(self, messages):
                call = {"model": model, "system": messages[0][1], "user": messages[1][1]}
                outer.calls.append(call)
                return outer.answers.pop(0)

        return _Structured()


@pytest.fixture
def scripted_llm():
    return ScriptedLLM
