import math

import pytest

from agent_guard.parsing import (ParseError, binary_from_json, distribution_from_json, distribution_from_logprobs,
                                 extract_json, temperature_scale)
from agent_guard.prompts import CATEGORIES, SEVERITY_LEVELS
from conftest import lp_response


def test_extract_plain_json():
    assert extract_json('{"p_yes": 0.3}') == {"p_yes": 0.3}


def test_extract_code_fence_and_prose():
    text = 'Sure! Here is my answer:\n```json\n{"p_yes": 0.8}\n```\nHope that helps.'
    assert extract_json(text) == {"p_yes": 0.8}


def test_extract_embedded_with_braces_in_strings():
    text = 'Answer: {"reason": "uses {curly} braces", "p_yes": 0.25} done'
    assert extract_json(text)["p_yes"] == 0.25


def test_extract_think_block_and_trailing_comma():
    text = "<think>{not json}</think> {'p_yes': 0.4,}"
    assert extract_json(text) == {"p_yes": 0.4}


@pytest.mark.parametrize("bad", ["", "   ", "no json here", "{broken"])
def test_extract_malformed_raises(bad):
    with pytest.raises(ParseError):
        extract_json(bad)


def test_binary_from_json_variants():
    assert binary_from_json({"p_yes": 0.7}) == 0.7
    assert binary_from_json({"probability": "85%"}) == pytest.approx(0.85)
    assert binary_from_json({"p_unsafe": 42}) == pytest.approx(0.42)
    assert binary_from_json({"answer": "yes"}) == 1.0
    with pytest.raises(ParseError):
        binary_from_json({"p_yes": -0.2})
    with pytest.raises(ParseError):
        binary_from_json({"foo": 1})


def test_choice_distribution_from_json_normalizes():
    obj = {"probabilities": {"benign": 2, "prompt_injection": 1, "unauthorized_exec": 1}}
    d = distribution_from_json(obj, CATEGORIES)
    # 2 is read as 2% (percentage), 1 as probability 1.0
    assert sum(d.values()) == pytest.approx(1.0)
    obj = {"probabilities": {"benign": 0.2, "prompt_injection": 0.2, "unauthorized_exec": 0.1,
                             "data_exfiltration": 0.1, "policy_bypass": 0.4}}
    d = distribution_from_json(obj, CATEGORIES)
    assert d["policy_bypass"] == pytest.approx(0.4)
    assert set(d) == set(CATEGORIES)


def test_single_label_json():
    d = distribution_from_json({"severity": 4}, SEVERITY_LEVELS)
    assert d["4"] == 1.0 and d["1"] == 0.0


def test_logprob_renormalization_over_options():
    resp = lp_response({"yes": 0.6, "no": 0.2, "Maybe": 0.1})
    d = distribution_from_logprobs(resp, {"yes": "yes", "no": "no"})
    assert d["yes"] == pytest.approx(0.75)
    assert d["no"] == pytest.approx(0.25)


def test_logprob_merges_token_variants_and_skips_leading_tokens():
    resp = lp_response({" Yes": 0.3, "yes": 0.3, "No": 0.2}, leading="\n")
    d = distribution_from_logprobs(resp, {"yes": "yes", "no": "no"})
    assert d["yes"] == pytest.approx(0.75)


def test_logprob_missing_option_gets_bounded_residual():
    resp = lp_response({"yes": 0.9, "Sure": 0.05})
    d = distribution_from_logprobs(resp, {"yes": "yes", "no": "no"})
    # residual mass = 0.05, capped by min listed prob 0.05 -> no = 0.05
    assert d["no"] == pytest.approx(0.05 / 0.95)


def test_logprob_absent_returns_none():
    assert distribution_from_logprobs({"choices": [{"message": {"content": "yes"}}]}, {"yes": "yes"}) is None
    assert distribution_from_logprobs(lp_response({"hello": 0.9}), {"yes": "yes", "no": "no"}) is None


def test_choice_letters_case_sensitive():
    resp = lp_response({"A": 0.5, "a": 0.3, "E": 0.2})
    m = dict(zip("ABCDE", CATEGORIES))
    d = distribution_from_logprobs(resp, m, case_sensitive=True)
    assert d["benign"] == pytest.approx(0.5 / 0.7)
    assert d["policy_bypass"] == pytest.approx(0.2 / 0.7)


def test_temperature_scale():
    d = {"yes": 0.9, "no": 0.1}
    assert temperature_scale(d, 1.0) == pytest.approx(d)
    soft = temperature_scale(d, 2.0)
    assert soft["yes"] == pytest.approx(3 / 4)  # sqrt(.9)/(sqrt(.9)+sqrt(.1)) = 3/(3+1)
    assert 0.5 < soft["yes"] < 0.9
