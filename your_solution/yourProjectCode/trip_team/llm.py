"""LLM access through LangChain: one chat model and one helper that returns a Pydantic object."""
from .config import LLM_MAX_RETRIES, LLM_TIMEOUT_S, MODEL


def get_llm():
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=MODEL, temperature=0, timeout=LLM_TIMEOUT_S, max_retries=LLM_MAX_RETRIES
    )


def ask(llm, response_model, system: str, user: str):
    """One structured call. A model or network failure raises: it is an execution failure."""
    return llm.with_structured_output(response_model).invoke([("system", system), ("user", user)])
