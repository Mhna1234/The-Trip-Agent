"""The single place where the LLM is called: structured output, bounded attempts, telemetry.

A failure here is an execution failure (see roles.md), never proof that a trip is
infeasible. Telemetry stays in memory and is kept out of outputs/ and the official trace.
"""
import time
from dataclasses import dataclass, field
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from ..config import MODEL, get_client

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The model call failed or returned unusable output."""


class _EmptyOutput(Exception):
    """The API answered but returned nothing parsed (retried like invalid output)."""


@dataclass(frozen=True)
class CallRecord:
    agent: str
    model: str
    seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error: str | None = None


@dataclass
class Telemetry:
    calls: list[CallRecord] = field(default_factory=list)

    def totals(self) -> dict:
        return {
            "calls": len(self.calls),
            "errors": sum(1 for c in self.calls if c.error),
            "prompt_tokens": sum(c.prompt_tokens or 0 for c in self.calls),
            "completion_tokens": sum(c.completion_tokens or 0 for c in self.calls),
            "seconds": round(sum(c.seconds for c in self.calls), 2),
        }


class LLM(Protocol):
    def ask(self, *, agent: str, system: str, user: str, response_model: type[T]) -> T: ...


class OpenAILLM:
    """OpenAI structured output. Network errors are retried by the SDK (see config.py).

    Here only unusable output is retried (schema validation failure or empty result), at most
    `max_attempts` times in total. Refusals and any other error fail immediately.
    """

    def __init__(
        self,
        client=None,
        model: str = MODEL,
        max_attempts: int = 2,
        temperature: float | None = 0,
        telemetry: Telemetry | None = None,
    ):
        self._client = client
        self.model = model
        self.max_attempts = max_attempts
        self.temperature = temperature
        self.telemetry = telemetry or Telemetry()

    @property
    def client(self):
        if self._client is None:
            self._client = get_client()
        return self._client

    def ask(self, *, agent: str, system: str, user: str, response_model: type[T]) -> T:
        kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": response_model,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature

        last_error: Exception | None = None
        for _ in range(self.max_attempts):
            started = time.perf_counter()
            completion = None
            try:
                completion = self.client.chat.completions.parse(**kwargs)
                message = completion.choices[0].message
                if getattr(message, "refusal", None):
                    raise LLMError(f"{agent}: model refused: {message.refusal}")
                if message.parsed is None:
                    raise _EmptyOutput("the model returned no parsed output")
                self._record(agent, started, completion)
                return message.parsed
            except (ValidationError, _EmptyOutput) as exc:
                self._record(agent, started, completion, error=f"invalid output: {exc}")
                last_error = exc
            except LLMError as exc:
                self._record(agent, started, completion, error=str(exc))
                raise
            except Exception as exc:
                self._record(agent, started, completion, error=f"{type(exc).__name__}: {exc}")
                raise LLMError(f"{agent}: {type(exc).__name__}: {exc}") from exc
        attempts = self.max_attempts
        raise LLMError(f"{agent}: unusable output after {attempts} attempts") from last_error

    def _record(self, agent, started, completion, error=None):
        usage = getattr(completion, "usage", None)
        self.telemetry.calls.append(
            CallRecord(
                agent=agent,
                model=self.model,
                seconds=round(time.perf_counter() - started, 3),
                prompt_tokens=getattr(usage, "prompt_tokens", None),
                completion_tokens=getattr(usage, "completion_tokens", None),
                error=error,
            )
        )
