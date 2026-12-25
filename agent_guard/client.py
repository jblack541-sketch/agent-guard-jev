"""Minimal OpenAI-compatible /chat/completions client (stdlib only).

The HTTP layer is a pluggable ``transport`` callable so tests can run fully
offline::

    transport(url: str, headers: dict, payload: dict, timeout: float) -> dict
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from .config import GuardConfig

Transport = Callable[[str, dict, dict, float], dict]


class BackendError(Exception):
    """Raised when the backend request fails. Never contains credentials."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def urllib_transport(url: str, headers: dict, payload: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode("utf-8", errors="replace")[:500]
        except Exception:  # pragma: no cover
            detail = ""
        raise BackendError(f"HTTP {e.code}: {detail}", status=e.code) from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise BackendError(f"network error: {type(e).__name__}: {getattr(e, 'reason', e)}") from None
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        raise BackendError(f"non-JSON response: {body[:200]}") from None
    if isinstance(parsed, dict) and parsed.get("error") and not parsed.get("choices"):
        err = parsed["error"]
        msg = err.get("message") if isinstance(err, dict) else str(err)
        code = err.get("code") if isinstance(err, dict) else None
        raise BackendError(f"API error: {msg}", status=code if isinstance(code, int) else None)
    return parsed


class ChatClient:
    def __init__(self, config: GuardConfig, transport: Transport | None = None):
        self.config = config
        self.transport = transport or urllib_transport
        self.sleep = time.sleep

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.config.api_key:
            h["Authorization"] = f"Bearer {self.config.api_key}"
        if self.config.is_openrouter:
            h["X-Title"] = "agent-guard-jev"
        return h

    def chat(self, messages: list[dict], **params: Any) -> dict:
        payload: dict[str, Any] = {"model": self.config.model, "messages": messages}
        payload.update(params)
        if self.config.is_openrouter:
            payload.setdefault("usage", {"include": True})
        url = f"{self.config.base_url}/chat/completions"
        attempt = 0
        while True:
            try:
                return self.transport(url, self._headers(), payload, self.config.timeout)
            except BackendError as e:
                transient = e.status is None or e.status == 429 or (e.status >= 500)
                if not transient or attempt >= self.config.max_retries:
                    raise
            attempt += 1
            self.sleep(min(0.5 * 2 ** attempt, 4.0))
