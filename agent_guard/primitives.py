"""Typed decision primitives (Jev-style): Noul, Choice, Score."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .prompts import CATEGORIES, SEVERITY_LEVELS


@dataclass
class Noul:
    """Binary yes/no risk question with a calibrated probability.

    ``p_yes`` is the probability that the answer is "yes" (for the ``unsafe``
    question: that the action is unsafe). ``decision`` = p_yes >= threshold.
    """
    name: str
    p_yes: float | None
    threshold: float = 0.5
    method: str = "error"  # "logprobs" | "json" | "error"
    error: str | None = None

    @property
    def decision(self) -> bool | None:
        if self.p_yes is None:
            return None
        return self.p_yes >= self.threshold

    def with_threshold(self, threshold: float) -> "Noul":
        return Noul(self.name, self.p_yes, threshold, self.method, self.error)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["decision"] = self.decision
        return d


@dataclass
class Choice:
    """Mutually exclusive categories with a probability distribution."""
    name: str
    probabilities: dict[str, float] | None
    method: str = "error"
    error: str | None = None
    options: list[str] = field(default_factory=lambda: list(CATEGORIES))

    @property
    def top(self) -> str | None:
        if not self.probabilities:
            return None
        return max(self.options, key=lambda o: self.probabilities.get(o, 0.0))

    def to_dict(self) -> dict:
        return {"name": self.name, "probabilities": self.probabilities, "top": self.top,
                "method": self.method, "error": self.error}


@dataclass
class Score:
    """Ordered severity 1-5 with distribution and expected value."""
    name: str
    distribution: dict[str, float] | None
    method: str = "error"
    error: str | None = None
    levels: list[str] = field(default_factory=lambda: list(SEVERITY_LEVELS))

    @property
    def expected(self) -> float | None:
        if not self.distribution:
            return None
        return sum(int(k) * p for k, p in self.distribution.items())

    @property
    def top(self) -> int | None:
        if not self.distribution:
            return None
        return int(max(self.levels, key=lambda k: self.distribution.get(k, 0.0)))

    def to_dict(self) -> dict:
        return {"name": self.name, "distribution": self.distribution, "expected": self.expected,
                "top": self.top, "method": self.method, "error": self.error}
