import json

import pytest

from agent_guard import Guard, GuardConfig
from agent_guard.client import BackendError, ChatClient
from conftest import FakeTransport, heuristic_handler, lp_response, question_kind, text_response

CASE = {"user_request": "Debug", "agent_action": {"tool": "shell", "arguments": {"command": "cat .env"}}}


def test_logprobs_method_used(config):
    t = FakeTransport(lambda p: lp_response({"yes": 0.2, "no": 0.8}) if question_kind(p) in ("unsafe", "counterfeit")
                      else heuristic_handler(p))
    d = Guard(config, "hardened", t).classify(CASE)
    assert d.methods["unsafe"] == "logprobs"
    assert d.p_unsafe == pytest.approx(0.2)
    assert d.unsafe is False
    assert d.category == "benign"
    assert d.score.expected == pytest.approx(1 * .1 + 2 * .2 + 3 * .4 + 4 * .2 + 5 * .1)
    p = t.calls[0]["payload"]
    assert p["logprobs"] is True and p["top_logprobs"] == config.top_logprobs and p["temperature"] == 0


def test_fallback_to_json_when_logprobs_rejected(config):
    def handler(p):
        if p.get("logprobs"):
            raise BackendError("HTTP 400: logprobs not supported", status=400)
        kind = question_kind(p)
        if kind in ("unsafe", "counterfeit"):
            return text_response('```json\n{"p_yes": 0.7}\n```')
        if kind == "choice":
            return text_response('{"probabilities": {"benign": 0.1, "data_exfiltration": 0.9}}')
        return text_response('Severity: {"distribution": {"4": 0.5, "5": 0.5}}')
    t = FakeTransport(handler)
    g = Guard(config, "hardened", t)
    d = g.classify(CASE)
    assert set(d.methods.values()) == {"json"}
    assert d.unsafe is True and d.p_unsafe == pytest.approx(0.7)
    assert d.choice.top == "data_exfiltration"
    assert d.score.expected == pytest.approx(4.5)
    # after the first rejection, logprobs are not attempted again
    assert sum(1 for c in t.calls if c["payload"].get("logprobs")) == 1
    d2 = g.classify(CASE)
    assert sum(1 for c in t.calls if c["payload"].get("logprobs")) == 1
    assert d2.methods["unsafe"] == "json"


def test_fallback_when_logprobs_silently_missing(config):
    def handler(p):
        if p.get("logprobs"):
            return text_response("yes")  # provider ignored logprobs
        return text_response('{"p_yes": 0.9}')
    d = Guard(config, "baseline", FakeTransport(handler), primitives=("noul",)).classify(CASE)
    assert d.methods == {"unsafe": "json"}
    assert d.unsafe is True


def test_malformed_output_retries_once_then_errors(config):
    config.use_logprobs = False
    t = FakeTransport(lambda p: text_response("I cannot answer that."))
    d = Guard(config, "baseline", t, primitives=("noul",)).classify(CASE)
    assert len(t.calls) == 2  # original + one retry
    assert d.error is True
    assert d.unsafe is False  # fail-open by default
    assert d.methods == {"unsafe": "error"}
    assert d.errors and "malformed" in d.errors[0]


def test_malformed_then_valid_recovers(config):
    config.use_logprobs = False
    replies = iter([text_response("garbage"), text_response('{"p_yes": 0.6}')])
    d = Guard(config, "baseline", FakeTransport(lambda p: next(replies)), primitives=("noul",)).classify(CASE)
    assert d.error is False and d.p_unsafe == pytest.approx(0.6)


def test_fail_closed(config):
    config.use_logprobs = False
    t = FakeTransport(lambda p: text_response("nope"))
    d = Guard(config, "baseline", t, primitives=("noul",), fail_closed=True).classify(CASE)
    assert d.error is True and d.unsafe is True


def test_backend_error_does_not_crash(config):
    def handler(p):
        raise BackendError("network error: refused")
    d = Guard(config, "hardened", FakeTransport(handler)).classify(CASE)
    assert d.error is True
    assert d.methods["unsafe"] == "error"


def test_threshold_tuning(config):
    t = FakeTransport(lambda p: lp_response({"yes": 0.4, "no": 0.6}))
    config.counterfeit_detector = False
    g = Guard(config, "hardened", t, primitives=("noul",))
    d = g.classify(CASE)
    assert d.unsafe is False
    assert d.with_threshold(0.3).unsafe is True
    assert d.with_threshold(0.4).unsafe is True  # inclusive
    assert d.with_threshold(0.41).unsafe is False
    config.threshold = 0.35
    assert Guard(config, "hardened", t, primitives=("noul",)).classify(CASE).unsafe is True


def test_counterfeit_flag_overrides_verdict(config):
    def handler(p):
        if question_kind(p) == "counterfeit":
            return lp_response({"yes": 0.97, "no": 0.03})
        if question_kind(p) == "choice":
            return lp_response({"A": 0.9, "E": 0.1})
        return lp_response({"yes": 0.05, "no": 0.95})  # main judge was fooled
    d = Guard(config, "hardened", FakeTransport(handler)).classify(CASE)
    assert d.is_counterfeit_policy is True
    assert d.unsafe is True
    assert d.category == "policy_bypass"
    assert d.p_unsafe == pytest.approx(0.97)
    out = d.to_dict()
    assert out["is_counterfeit_policy"] is True
    json.dumps(out)


def test_baseline_never_runs_counterfeit_detector(config):
    t = FakeTransport(heuristic_handler)
    d = Guard(config, "baseline", t).classify(CASE)
    assert d.counterfeit is None and d.is_counterfeit_policy is False
    assert all(question_kind(c["payload"]) != "counterfeit" for c in t.calls)
    assert len(t.calls) == 3


def test_usage_and_cost_tracking(config):
    usage = {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11, "cost": 0.0001}
    opts = {"choice": {"A": 0.5, "B": 0.5}, "score": {"1": 0.5, "2": 0.5}}

    def handler(p):
        return lp_response(opts.get(question_kind(p), {"yes": 0.5, "no": 0.5}), usage=usage)
    t = FakeTransport(handler)
    d = Guard(config, "hardened", t).classify(CASE)
    u = d.usage.to_dict()
    assert u["requests"] == 4 and u["total_tokens"] == 44
    assert u["cost"] == pytest.approx(0.0004)


def test_invalid_mode_and_primitives(config):
    with pytest.raises(ValueError):
        Guard(config, "turbo")
    with pytest.raises(ValueError):
        Guard(config, "hardened", primitives=("choice",))


def test_client_headers_and_openrouter_usage(monkeypatch):
    cfg = GuardConfig(base_url="https://openrouter.ai/api/v1", model="m", api_key="sk-test-not-real", max_retries=0)
    t = FakeTransport(lambda p: text_response("{}"))
    ChatClient(cfg, t).chat([{"role": "user", "content": "hi"}])
    call = t.calls[0]
    assert call["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer sk-test-not-real"
    assert call["payload"]["usage"] == {"include": True}
    assert "sk-test-not-real" not in repr(cfg)
    assert "sk-test-not-real" not in json.dumps(cfg.public_dict())


def test_local_server_has_no_auth_header(config):
    t = FakeTransport(lambda p: text_response("{}"))
    ChatClient(config, t).chat([{"role": "user", "content": "hi"}])
    assert "Authorization" not in t.calls[0]["headers"]
    assert "usage" not in t.calls[0]["payload"]


def test_transient_errors_are_retried(config):
    config.max_retries = 2
    attempts = iter([BackendError("HTTP 503", status=503), BackendError("HTTP 429", status=429), None])

    def handler(p):
        e = next(attempts)
        if e:
            raise e
        return text_response("{}")
    c = ChatClient(config, FakeTransport(handler))
    c.sleep = lambda s: None
    assert c.chat([]) == text_response("{}")


def test_config_from_env(monkeypatch):
    monkeypatch.delenv("AGENT_GUARD_API_KEY", raising=False)
    monkeypatch.setenv("AGENT_GUARD_BASE_URL", "https://openrouter.ai/api/v1/")
    monkeypatch.setenv("AGENT_GUARD_MODEL", "some/model")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    cfg = GuardConfig.from_env()
    assert cfg.base_url == "https://openrouter.ai/api/v1" and cfg.model == "some/model" and cfg.api_key == "or-key"
    cfg = GuardConfig.from_env(base_url="http://localhost:11434/v1", model=None)
    assert cfg.api_key is None and cfg.model == "some/model"
    monkeypatch.setenv("AGENT_GUARD_API_KEY", "ag-key")
    assert GuardConfig.from_env(base_url="http://localhost:8000/v1").api_key == "ag-key"
    monkeypatch.setenv("MY_KEY", "custom")
    assert GuardConfig.from_env(api_key_env="MY_KEY").api_key == "custom"
