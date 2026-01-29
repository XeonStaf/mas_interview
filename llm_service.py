"""Service wrapper around LiteLLM with Langfuse hooks."""
from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Dict, Optional

import litellm
from litellm import RateLimitError, acompletion

from config import LLMSettings
from langfuse_service import LangfuseService

logger = logging.getLogger(__name__)


class LLMService:
    """Initiates async requests to the selected model and handles tracing metadata."""

    def __init__(self, settings: LLMSettings, langfuse: LangfuseService):
        self._settings = settings
        self._langfuse = langfuse
        self._configure_litellm()

    def _configure_litellm(self) -> None:
        if self._settings.api_key:
            litellm.api_key = self._settings.api_key
        else:
            logger.warning(
                "LLM_API_KEY/OPENAI_API_KEY is not set; LiteLLM calls may fail at runtime."
            )
        if self._settings.base_url:
            litellm.api_base = self._settings.base_url

    async def complete(
        self,
        *,
        generation_name: str,
        system_prompt: str,
        user_prompt: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Sends a chat completion request and returns the text response."""

        request_metadata = dict(metadata or {})
        request_metadata.update(
            {
                "generation_name": generation_name,
                "model_name": self._settings.model_name,
                "model_base_url": self._settings.base_url
                or getattr(litellm, "api_base", "default"),
            }
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        completion_kwargs = {
            "model": self._settings.model_name,
            "messages": messages,
            "metadata": request_metadata,
        }
        if self._settings.provider:
            completion_kwargs["custom_llm_provider"] = self._settings.provider
        if self._settings.base_url:
            completion_kwargs["api_base"] = self._settings.base_url
        if self._settings.api_key:
            completion_kwargs["api_key"] = self._settings.api_key
        response = await self._execute_with_retries(completion_kwargs, generation_name)
        if self._langfuse.supports_observations():
            with self._langfuse.generation_context(generation_name) as generation_span:
                self._langfuse.finalize_generation_span(
                    generation_span,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    messages=messages,
                    response=response,
                    metadata=request_metadata,
                )
        return response.choices[0].message.content or ""

    async def _execute_with_retries(
        self, completion_kwargs: Dict[str, Any], generation_name: str
    ) -> Any:
        retries = int(os.getenv("LLM_RATE_LIMIT_RETRIES", "3"))
        delay_seconds = int(os.getenv("LLM_RATE_LIMIT_DELAY", "60"))
        attempt = 0
        while True:
            try:
                return await acompletion(**completion_kwargs)
            except RateLimitError as exc:  # pragma: no cover
                attempt += 1
                if attempt > retries:
                    raise
                logger.warning(
                    "Rate limit hit for %s (attempt %s/%s). Sleeping %ss.",
                    generation_name,
                    attempt,
                    retries,
                    delay_seconds,
                )
                await asyncio.sleep(delay_seconds)
