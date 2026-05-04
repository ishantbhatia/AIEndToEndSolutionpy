"""Ollama LLM wrapper — provides both chat and completion interfaces via LangChain."""

from __future__ import annotations

from functools import lru_cache

from langchain_ollama import ChatOllama, OllamaLLM

from app.config import settings


@lru_cache(maxsize=4)
def get_chat_llm(
    model: str | None = None,
    temperature: float = 0.1,
    num_ctx: int = 8192,
) -> ChatOllama:
    """Return a ChatOllama instance (supports tool calling, structured output)."""
    return ChatOllama(
        model=model or settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=temperature,
        num_ctx=num_ctx,
        # Keep-alive keeps the model loaded in memory for faster subsequent calls
        keep_alive="10m",
    )


@lru_cache(maxsize=4)
def get_completion_llm(
    model: str | None = None,
    temperature: float = 0.1,
    num_ctx: int = 8192,
) -> OllamaLLM:
    """Return a plain OllamaLLM instance (text-in → text-out)."""
    return OllamaLLM(
        model=model or settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=temperature,
        num_ctx=num_ctx,
    )
