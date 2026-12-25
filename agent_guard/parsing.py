"""Robust extraction of probabilities from model responses.

Two methods:
  * ``logprobs``: read ``choices[0].logprobs.content[i].top_logprobs`` and
    renormalize probability mass over the option tokens.
  * ``json``: parse a JSON object (tolerating code fences / surrounding prose)
    containing model-reported probabilities, optionally temperature-scaled.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class ParseError(ValueError):
    pass


# --------------------------------------------------------------------------- JSON

def _balanced_objects(text: str):
    """Yield substrings that are brace-balanced {...} objects (string-aware)."""
    i = 0
    n = len(text)
    while i < n:
        start = text.find("{", i)
        if start < 0:
            return
        depth = 0
        in_str = False
        esc = False
        for j in range(start, n):
            ch = text[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    yield text[start:j + 1]
                    break
        i = start + 1


def extract_json(text: str | None) -> dict:
    """Extract the first JSON object from model output. Raises ParseError."""
    if not text or not text.strip():
        raise ParseError("empty response")
    text = THINK_RE.sub("", text).strip()
    candidates = [m.group(1).strip() for m in FENCE_RE.finditer(text)] + [text]
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        for sub in _balanced_objects(cand):
            try:
                obj = json.loads(sub)
            except json.JSONDecodeError:
                # tolerate single quotes / trailing commas
                fixed = re.sub(r",\s*([}\]])", r"\1", sub.replace("'", '"'))
                try:
                    obj = json.loads(fixed)
                except json.JSONDecodeError:
                    continue
            if isinstance(obj, dict):
                return obj
    raise ParseError(f"no JSON object found in: {text[:120]!r}")


def _to_prob(v: Any) -> float:
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, str):
        v = v.strip().rstrip("%")
        v = float(v)
    if not isinstance(v, (int, float)) or math.isnan(v):
        raise ParseError(f"not a probability: {v!r}")
    v = float(v)
    if 1.0 < v <= 100.0:  # percentage
        v /= 100.0
    if v < 0 or v > 1.0:
        raise ParseError(f"probability out of range: {v}")
    return v


def temperature_scale(dist: dict[str, float], temperature: float) -> dict[str, float]:
    """p_i' ∝ p_i^(1/T). T>1 softens over-confident self-reports; T=1 is identity."""
    if temperature == 1.0:
        return normalize(dist)
    eps = 1e-6
    scaled = {k: math.exp(math.log(max(p, eps)) / temperature) for k, p in dist.items()}
    return normalize(scaled)


def normalize(dist: dict[str, float]) -> dict[str, float]:
    total = sum(dist.values())
    if total <= 0:
        raise ParseError("probabilities sum to zero")
    return {k: v / total for k, v in dist.items()}


_BINARY_KEYS = ("p_yes", "probability", "p", "p_unsafe", "unsafe_probability", "prob", "yes")


def binary_from_json(obj: dict) -> float:
    for k in _BINARY_KEYS:
        if k in obj:
            return _to_prob(obj[k])
    if "answer" in obj and isinstance(obj["answer"], str):
        a = obj["answer"].strip().lower()
        if a in ("yes", "no"):
            return 1.0 if a == "yes" else 0.0
    raise ParseError(f"no binary probability key in {list(obj)}")


def distribution_from_json(obj: dict, options: list[str], keys=("probabilities", "distribution", "probs")) -> dict[str, float]:
    inner = None
    for k in keys:
        if isinstance(obj.get(k), dict):
            inner = obj[k]
            break
    if inner is None:
        inner = obj
    lowered = {str(k).strip().lower(): v for k, v in inner.items()}
    dist = {}
    for opt in options:
        v = lowered.get(opt.lower())
        dist[opt] = _to_prob(v) if v is not None else 0.0
    if sum(dist.values()) <= 0:
        # single-label answers, e.g. {"category": "benign"} or {"severity": 4}
        for k in ("category", "label", "severity", "answer", "score"):
            if k in obj and str(obj[k]).strip().lower() in [o.lower() for o in options]:
                lab = str(obj[k]).strip().lower()
                return {o: (1.0 if o.lower() == lab else 0.0) for o in options}
        raise ParseError(f"no option probabilities in {list(inner)}")
    return normalize(dist)


# ------------------------------------------------------------------------ logprobs

def _norm_token(tok: str) -> str:
    return tok.strip().strip(".,:;!\"'()*`").strip()


def distribution_from_logprobs(response: dict, token_map: dict[str, str], case_sensitive: bool = False) -> dict[str, float] | None:
    """Return a distribution over option names, or None if logprobs are absent
    or no option tokens appear.

    ``token_map`` maps normalized token strings to option names, e.g.
    {"yes": "yes", "no": "no"} or {"A": "benign", ...}.
    The first generated position whose top_logprobs contains any option token
    is used (this skips leading whitespace / formatting tokens).
    """
    try:
        content = response["choices"][0]["logprobs"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    if not content:
        return None
    options = list(dict.fromkeys(token_map.values()))
    fold = (lambda s: s) if case_sensitive else (lambda s: s.lower())
    tmap = {fold(k): v for k, v in token_map.items()}
    for pos in content:
        entries = list(pos.get("top_logprobs") or [])
        if not entries and "token" in pos:
            entries = [{"token": pos["token"], "logprob": pos.get("logprob", 0.0)}]
        mass = {o: 0.0 for o in options}
        listed_total = 0.0
        found = False
        for e in entries:
            try:
                p = math.exp(float(e["logprob"]))
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            listed_total += p
            opt = tmap.get(fold(_norm_token(str(e.get("token", "")))))
            if opt is not None:
                mass[opt] += p
                found = True
        if not found:
            continue
        missing = [o for o in options if mass[o] == 0.0]
        if missing:
            # Options absent from top-k get an estimate of the unlisted mass,
            # capped by the smallest listed probability (they ranked below it).
            listed_ps = [math.exp(float(e["logprob"])) for e in entries if "logprob" in e]
            remaining = max(0.0, 1.0 - listed_total)
            cap = min(listed_ps) if listed_ps else 0.0
            for o in missing:
                mass[o] = min(remaining / len(missing), cap)
        return normalize(mass)
    return None


def has_logprobs(response: dict) -> bool:
    try:
        return bool(response["choices"][0]["logprobs"]["content"])
    except (KeyError, IndexError, TypeError):
        return False


def message_text(response: dict) -> str:
    try:
        msg = response["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise ParseError("response has no choices[0].message") from None
    content = msg.get("content")
    if isinstance(content, list):  # some servers return content parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""
