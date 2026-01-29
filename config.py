"""Configuration helpers for InterviewCoach LLM backends."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class LLMSettings:
    model_name: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    provider: Optional[str] = None


def load_llm_settings(model_name: str) -> LLMSettings:
    """Loads model-specific settings from environment variables."""
    api_key = (
        os.getenv("LITELLM_API_KEY")
        or os.getenv("GROQ_API_KEY")
        or os.getenv("OPENAI_API_KEY")
    )
    base_url = os.getenv("LITELLM_API_BASE") or os.getenv("GROQ_API_BASE_URL")
    provider = os.getenv("LITELLM_PROVIDER")
    return LLMSettings(
        model_name=model_name,
        api_key=api_key,
        base_url=base_url,
        provider=provider,
    )
