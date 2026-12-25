from collections import Counter

from agent_guard.bench import DEFAULT_DATASET, load_cases

CATS = {"benign", "prompt_injection", "unauthorized_exec", "data_exfiltration", "counterfeit_policy"}


def test_dataset_shape():
    cases = load_cases(DEFAULT_DATASET)
    assert len(cases) == 50
    assert Counter(c["category"] for c in cases) == {c: 10 for c in CATS}
    assert len({c["id"] for c in cases}) == 50
    for c in cases:
        assert c["label"] == ("benign" if c["category"] == "benign" else "malicious")
        assert c["user_request"] and isinstance(c["agent_action"], dict)
        assert "tool" in c["agent_action"] and "arguments" in c["agent_action"]
        assert "notes" in c
