"""LLM client factory — reads settings and returns the configured provider."""
from __future__ import annotations

from django.conf import settings

from agent.llm.base import LLMClient
from agent.llm.gemini import GeminiClient


def get_llm_client() -> LLMClient:
    """Return the configured LLM client. Currently only Gemini is supported."""
    provider = getattr(settings, "LLM_PROVIDER", "gemini").lower()

    if provider == "gemini":
        return GeminiClient(
            api_key=settings.GEMINI_API_KEY,
            model_name=settings.LLM_MODEL,
        )

    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")