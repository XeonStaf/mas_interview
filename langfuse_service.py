"""Minimal Langfuse integration used by the local LLM service."""
from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterator, Optional


@dataclass
class _Span:
    name: str
    start: datetime
    metadata: Dict[str, Any]


class LangfuseService:
    """Stub implementation that provides optional tracing hooks."""

    def __init__(self) -> None:
        self._enabled = bool(os.getenv("LANGFUSE_API_KEY"))

    def supports_observations(self) -> bool:
        return self._enabled

    @contextlib.contextmanager
    def generation_context(self, generation_name: str) -> Iterator[_Span]:
        span = _Span(name=generation_name, start=datetime.utcnow(), metadata={})
        yield span

    def finalize_generation_span(
        self,
        span: _Span,
        *,
        system_prompt: str,
        user_prompt: str,
        messages: Any,
        response: Any,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        # In a real deployment this would forward data to Langfuse.
        span.metadata.update(metadata or {})

