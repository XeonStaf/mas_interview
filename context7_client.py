"""HTTP client for Context7 MCP API."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List
from urllib import error as urllib_error, request as urllib_request


class Context7Client:
    """Simple wrapper that queries Context7's HTTP MCP endpoint."""

    def __init__(self) -> None:
        self.api_key = os.getenv("CONTEXT7_API_KEY")
        self.api_base = os.getenv("CONTEXT7_API_BASE", "https://api.context7.com").rstrip("/")
        self.timeout = float(os.getenv("CONTEXT7_TIMEOUT", "10"))

    def search(self, query: str, limit: int = 3) -> List[Dict[str, Any]]:
        if not self.api_key:
            return []
        url = f"{self.api_base}/mcp/search"
        payload = json.dumps({"query": query, "limit": limit}).encode("utf-8")
        req = urllib_request.Request(
            url,
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib_request.urlopen(req, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib_error.HTTPError as exc:
            exc.read()
            return []
        except urllib_error.URLError:
            return []
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return []
        results = data.get("results")
        if not isinstance(results, list):
            return []
        return results[:limit]
