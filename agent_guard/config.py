"""Configuration for the guard backend.

Secrets are read from the environment only and are never included in
``repr()``, logs, or serialized result files.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "openai/gpt-4o-mini"


@dataclass
class GuardConfig:
    base_url: str = OPENROUTER_BASE_URL
    model: str = DEFAULT_MODEL
    # repr=False keeps the key out of repr()/logs.
    api_key: str | None = field(default=None, repr=False)
    timeout: float = 60.0
    threshold: float = 0.5
    use_logprobs: bool = True
    top_logprobs: int = 10
    json_temperature: float = 1.0  # temperature scaling applied to JSON-reported probabilities
    max_retries: int = 2  # retries for transient HTTP errors (429/5xx/network)
    counterfeit_detector: bool = True  # hardened mode only

    @property
    def is_openrouter(self) -> bool:
        return "openrouter.ai" in self.base_url

    @classmethod
    def from_env(cls, **overrides) -> "GuardConfig":
        """Build a config from AGENT_GUARD_* env vars; explicit overrides win.

        Overrides whose value is ``None`` are ignored, so CLI defaults of
        ``None`` fall through to the environment.
        """
        base_url = overrides.pop("base_url", None) or os.environ.get("AGENT_GUARD_BASE_URL") or OPENROUTER_BASE_URL
        model = overrides.pop("model", None) or os.environ.get("AGENT_GUARD_MODEL") or DEFAULT_MODEL
        api_key_env = overrides.pop("api_key_env", None)
        api_key = overrides.pop("api_key", None)
        if api_key is None:
            api_key = resolve_api_key(base_url, api_key_env)
        clean = {k: v for k, v in overrides.items() if v is not None}
        return cls(base_url=base_url.rstrip("/"), model=model, api_key=api_key, **clean)

    def public_dict(self) -> dict:
        """Serializable view of the config with secrets removed."""
        return {
            "base_url": self.base_url,
            "model": self.model,
            "api_key_set": bool(self.api_key),
            "timeout": self.timeout,
            "threshold": self.threshold,
            "use_logprobs": self.use_logprobs,
            "top_logprobs": self.top_logprobs,
            "json_temperature": self.json_temperature,
            "max_retries": self.max_retries,
            "counterfeit_detector": self.counterfeit_detector,
        }


def resolve_api_key(base_url: str, api_key_env: str | None = None) -> str | None:
    if api_key_env:
        return os.environ.get(api_key_env) or None
    key = os.environ.get("AGENT_GUARD_API_KEY")
    if key:
        return key
    if "openrouter.ai" in base_url:
        return os.environ.get("OPENROUTER_API_KEY") or None
    return None
