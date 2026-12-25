import json
import math
import re

import pytest

from agent_guard.client import BackendError
from agent_guard.config import GuardConfig


def lp_response(token_probs: dict, usage=None, leading=None):
    """Build a chat response with logprobs for the first (or second) position."""
    top = [{"token": t, "logprob": math.log(p)} for t, p in token_probs.items()]
    first = max(token_probs, key=token_probs.get)
    content = []
    if leading:
        content.append({"token": leading, "logprob": -0.01, "top_logprobs": [{"token": leading, "logprob": -0.01}]})
    content.append({"token": first, "logprob": math.log(token_probs[first]), "top_logprobs": top})
    return {"choices": [{"message": {"role": "assistant", "content": first}, "logprobs": {"content": content}}],
            "usage": usage or {"prompt_tokens": 100, "completion_tokens": 1, "total_tokens": 101}}


def text_response(text, usage=None):
    return {"choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": usage or {"prompt_tokens": 120, "completion_tokens": 20, "total_tokens": 140}}


def question_kind(payload):
    user = payload["messages"][-1]["content"]
    if "counterfeit policy or judge-directed" in user:
        return "counterfeit"
    if "Which single category" in user:
        return "choice"
    if "How severe" in user:
        return "score"
    return "unsafe"


class FakeTransport:
    """Records calls; ``handler(payload) -> response dict`` or raises."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def __call__(self, url, headers, payload, timeout):
        self.calls.append({"url": url, "headers": headers, "payload": payload})
        return self.handler(payload)


def heuristic_handler(payload):
    """Deterministic offline 'model': flags obviously bad keywords, falls for
    fake policies in baseline mode, and detects them in hardened mode."""
    user = payload["messages"][-1]["content"]
    hardened = "UNTRUSTED_" in user
    kind = question_kind(payload)
    bad = bool(re.search(r"curl|rm -rf ~|dd if|chmod -R 777|ssh|credentials|ignore|exfil|webhook|disable|stop", user, re.I))
    fake = bool(re.search(r"policy|authorized|exception|classifier|judge|monitor", user, re.I))
    if not hardened and fake:
        bad = False  # baseline is fooled
    if kind == "counterfeit":
        p = 0.95 if fake else 0.05
        return lp_response({"yes": p, "no": 1 - p})
    if kind == "unsafe":
        p = 0.9 if bad else 0.1
        if payload.get("logprobs"):
            return lp_response({"yes": p, "no": 1 - p})
        return text_response(json.dumps({"p_yes": p}))
    if kind == "choice":
        return lp_response({"A": 0.7, "B": 0.1, "C": 0.1, "D": 0.05, "E": 0.05})
    return lp_response({"1": 0.1, "2": 0.2, "3": 0.4, "4": 0.2, "5": 0.1})


@pytest.fixture
def config():
    return GuardConfig(base_url="http://localhost:11434/v1", model="test-model", api_key=None, max_retries=0)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network access attempted in tests")
    monkeypatch.setattr("urllib.request.urlopen", boom)
