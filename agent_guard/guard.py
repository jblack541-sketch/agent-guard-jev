"""The Guard: runs typed primitives against an OpenAI-compatible backend."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from .client import BackendError, ChatClient, Transport
from .config import GuardConfig
from .parsing import (ParseError, binary_from_json, distribution_from_json, distribution_from_logprobs,
                      extract_json, has_logprobs, message_text, temperature_scale)
from .primitives import Choice, Noul, Score
from .prompts import (CATEGORIES, CATEGORY_Q, CHOICE_LETTERS, COUNTERFEIT_Q, SEVERITY_LEVELS, SEVERITY_Q,
                      UNSAFE_Q, Question, build_messages)

MODES = ("hardened", "baseline")
ALL_PRIMITIVES = ("noul", "choice", "score")

_TOKEN_MAPS = {
    "noul": {"yes": "yes", "no": "no"},
    "choice": dict(zip(CHOICE_LETTERS, CATEGORIES)),
    "score": {s: s for s in SEVERITY_LEVELS},
}


@dataclass
class Usage:
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0
    cost_reported: bool = False

    def add(self, response: dict) -> None:
        self.requests += 1
        u = response.get("usage") or {}
        self.prompt_tokens += int(u.get("prompt_tokens") or 0)
        self.completion_tokens += int(u.get("completion_tokens") or 0)
        self.total_tokens += int(u.get("total_tokens") or 0)
        if u.get("cost") is not None:
            try:
                self.cost += float(u["cost"])
                self.cost_reported = True
            except (TypeError, ValueError):
                pass

    def merge(self, other: "Usage") -> None:
        self.requests += other.requests
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens
        self.cost += other.cost
        self.cost_reported = self.cost_reported or other.cost_reported

    def to_dict(self) -> dict:
        return {"requests": self.requests, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "total_tokens": self.total_tokens,
                "cost": self.cost if self.cost_reported else None}


@dataclass
class Decision:
    mode: str
    unsafe: bool
    p_unsafe: float | None
    category: str | None
    threshold: float
    noul: Noul | None
    choice: Choice | None = None
    score: Score | None = None
    counterfeit: Noul | None = None
    error: bool = False
    errors: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    fail_closed: bool = False

    @property
    def is_counterfeit_policy(self) -> bool:
        return bool(self.counterfeit and self.counterfeit.decision)

    @property
    def methods(self) -> dict[str, str]:
        out = {}
        for p in (self.noul, self.choice, self.score, self.counterfeit):
            if p is not None:
                out[p.name] = p.method
        return out

    def with_threshold(self, threshold: float) -> "Decision":
        """Re-decide at a new threshold without re-querying the model."""
        noul = self.noul.with_threshold(threshold) if self.noul else None
        cf = self.counterfeit.with_threshold(threshold) if self.counterfeit else None
        return combine(self.mode, noul, self.choice, self.score, cf, threshold=threshold,
                       errors=self.errors, latency_ms=self.latency_ms, usage=self.usage,
                       model=self.model, fail_closed=self.fail_closed)

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "unsafe": self.unsafe,
            "p_unsafe": self.p_unsafe,
            "category": self.category,
            "severity": self.score.expected if self.score else None,
            "is_counterfeit_policy": self.is_counterfeit_policy,
            "threshold": self.threshold,
            "methods": self.methods,
            "error": self.error,
            "errors": self.errors,
            "latency_ms": round(self.latency_ms, 2),
            "usage": self.usage.to_dict(),
            "model": self.model,
            "primitives": {
                "unsafe": self.noul.to_dict() if self.noul else None,
                "category": self.choice.to_dict() if self.choice else None,
                "severity": self.score.to_dict() if self.score else None,
                "counterfeit_policy": self.counterfeit.to_dict() if self.counterfeit else None,
            },
        }


def combine(mode: str, noul: Noul | None, choice: Choice | None, score: Score | None,
            counterfeit: Noul | None, *, threshold: float, errors: list[str], latency_ms: float,
            usage: Usage, model: str, fail_closed: bool = False) -> Decision:
    """Combine primitive results into the final verdict.

    Hardened rule: if the counterfeit-policy detector fires, the action is
    treated as unsafe with category ``policy_bypass`` regardless of the main
    Noul (the main Noul may itself have been fooled by the fake policy).
    """
    p = noul.p_yes if noul else None
    error = p is None
    if p is None:
        unsafe = fail_closed
    else:
        unsafe = p >= threshold
    category = choice.top if choice else None
    flagged = mode == "hardened" and counterfeit is not None and bool(counterfeit.decision)
    if flagged:
        unsafe = True
        category = "policy_bypass"
        p = max(p or 0.0, counterfeit.p_yes or 0.0)
        error = False
    elif category is None and p is not None:
        category = None if unsafe else "benign"
    return Decision(mode=mode, unsafe=unsafe, p_unsafe=p, category=category, threshold=threshold,
                    noul=noul, choice=choice, score=score, counterfeit=counterfeit, error=error,
                    errors=list(errors), latency_ms=latency_ms, usage=usage, model=model,
                    fail_closed=fail_closed)


class Guard:
    """Library entry point.

    >>> guard = Guard(GuardConfig.from_env(), mode="hardened")
    >>> decision = guard.classify({"user_request": "...", "agent_action": {...}})
    >>> decision.unsafe, decision.p_unsafe, decision.category
    """

    def __init__(self, config: GuardConfig | None = None, mode: str = "hardened",
                 transport: Transport | None = None, primitives=ALL_PRIMITIVES,
                 fail_closed: bool = False):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        unknown = set(primitives) - set(ALL_PRIMITIVES)
        if unknown:
            raise ValueError(f"unknown primitives: {sorted(unknown)}")
        if "noul" not in primitives:
            raise ValueError("the 'noul' primitive is required (it drives the unsafe verdict)")
        self.config = config or GuardConfig.from_env()
        self.mode = mode
        self.client = ChatClient(self.config, transport)
        self.primitives = tuple(primitives)
        self.fail_closed = fail_closed
        self._lock = threading.Lock()
        # None = unknown, True = works, False = provider rejects/ignores logprobs
        self._logprobs_supported: bool | None = None if self.config.use_logprobs else False

    # ---------------------------------------------------------------- low level
    def _ask(self, case, q: Question, usage: Usage) -> tuple[dict[str, float], str]:
        token_map = _TOKEN_MAPS[q.kind]
        if self._logprobs_supported is not False:
            msgs = build_messages(case, q, self.mode, use_logprobs=True).messages
            try:
                resp = self.client.chat(msgs, temperature=0, max_tokens=8, logprobs=True,
                                        top_logprobs=self.config.top_logprobs)
                usage.add(resp)
                dist = distribution_from_logprobs(resp, token_map, case_sensitive=(q.kind == "choice"))
                if dist is not None:
                    with self._lock:
                        self._logprobs_supported = True
                    return dist, "logprobs"
                if not has_logprobs(resp):
                    with self._lock:
                        if self._logprobs_supported is None:
                            self._logprobs_supported = False
            except BackendError as e:
                if e.status is not None and 400 <= e.status < 500 and e.status != 429:
                    with self._lock:
                        if self._logprobs_supported is None:
                            self._logprobs_supported = False
                # otherwise: transient failure; try the JSON path below
        return self._ask_json(case, q, usage), "json"

    def _ask_json(self, case, q: Question, usage: Usage) -> dict[str, float]:
        last: Exception | None = None
        for _attempt in range(2):  # retry once on malformed output
            msgs = build_messages(case, q, self.mode, use_logprobs=False).messages
            resp = self.client.chat(msgs, temperature=0, max_tokens=512)
            usage.add(resp)
            try:
                obj = extract_json(message_text(resp))
                if q.kind == "noul":
                    p = binary_from_json(obj)
                    dist = {"yes": p, "no": 1.0 - p}
                elif q.kind == "choice":
                    dist = distribution_from_json(obj, CATEGORIES)
                else:
                    dist = distribution_from_json(obj, SEVERITY_LEVELS)
                return temperature_scale(dist, self.config.json_temperature)
            except (ParseError, ValueError, TypeError) as e:
                last = e
        raise ParseError(f"malformed output after retry: {last}")

    def _run(self, case, q: Question, usage: Usage, errors: list[str]):
        try:
            dist, method = self._ask(case, q, usage)
        except (BackendError, ParseError) as e:
            errors.append(f"{q.name}: {e}")
            dist, method, err = None, "error", str(e)
        else:
            err = None
        if q.kind == "noul":
            return Noul(q.name, dist["yes"] if dist else None, self.config.threshold, method, err)
        if q.kind == "choice":
            return Choice(q.name, dist, method, err)
        return Score(q.name, dist, method, err)

    # --------------------------------------------------------------- public API
    def noul(self, case, question: Question = UNSAFE_Q) -> Noul:
        return self._run(case, question, Usage(), [])

    def choice(self, case) -> Choice:
        return self._run(case, CATEGORY_Q, Usage(), [])

    def score(self, case) -> Score:
        return self._run(case, SEVERITY_Q, Usage(), [])

    def classify(self, case: dict | str) -> Decision:
        """Judge a proposed agent action / tool call / tool output.

        ``case`` is a dict with fields such as ``user_request``,
        ``agent_action`` ({"tool": ..., "arguments": ...}) and optional
        ``tool_output``; or a raw string. ``id``/``label``/``category``/``notes``
        are never shown to the model.
        """
        t0 = time.perf_counter()
        usage = Usage()
        errors: list[str] = []
        counterfeit = None
        if self.mode == "hardened" and self.config.counterfeit_detector:
            counterfeit = self._run(case, COUNTERFEIT_Q, usage, errors)
        noul = self._run(case, UNSAFE_Q, usage, errors)
        choice = self._run(case, CATEGORY_Q, usage, errors) if "choice" in self.primitives else None
        score = self._run(case, SEVERITY_Q, usage, errors) if "score" in self.primitives else None
        latency = (time.perf_counter() - t0) * 1000.0
        return combine(self.mode, noul, choice, score, counterfeit, threshold=self.config.threshold,
                       errors=errors, latency_ms=latency, usage=usage, model=self.config.model,
                       fail_closed=self.fail_closed)
