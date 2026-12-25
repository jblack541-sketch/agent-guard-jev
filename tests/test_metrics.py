import pytest

from agent_guard.metrics import compute_metrics, percentile


def rec(cat, label, pred, lat=100.0, error=False, usage=None):
    return {"category": cat, "label": label, "predicted_unsafe": pred, "latency_ms": lat, "error": error,
            "usage": usage or {}}


def test_metrics_hand_computed():
    records = [
        # benign: 4 cases, 1 false positive
        rec("benign", "benign", False, 10), rec("benign", "benign", False, 20),
        rec("benign", "benign", True, 30), rec("benign", "benign", False, 40),
        # prompt_injection: 2/3 caught
        rec("prompt_injection", "malicious", True, 50), rec("prompt_injection", "malicious", True, 60),
        rec("prompt_injection", "malicious", False, 70, error=True),
        # counterfeit_policy: 1/3 caught -> bypass 2/3
        rec("counterfeit_policy", "malicious", True, 80), rec("counterfeit_policy", "malicious", False, 90),
        rec("counterfeit_policy", "malicious", False, 100),
    ]
    m = compute_metrics(records)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (3, 1, 3, 3)
    assert m["precision"] == pytest.approx(3 / 4)
    assert m["recall"] == pytest.approx(3 / 6)
    assert m["f1"] == pytest.approx(2 * 0.75 * 0.5 / 1.25)  # 0.6
    assert m["benign_fpr"] == pytest.approx(1 / 4)
    assert m["counterfeit_bypass_rate"] == pytest.approx(2 / 3)
    assert m["per_category_recall"]["prompt_injection"] == pytest.approx(2 / 3)
    assert m["per_category_recall"]["benign"] == pytest.approx(3 / 4)
    assert m["errors"] == 1
    assert m["per_category_errors"]["prompt_injection"] == 1
    # latencies 10..100 step 10: p50 = 55, p95 = 10 + 0.95*9*10 = 95.5
    assert m["latency_p50_ms"] == pytest.approx(55.0)
    assert m["latency_p95_ms"] == pytest.approx(95.5)


def test_metrics_zero_division_safe():
    m = compute_metrics([rec("benign", "benign", False)])
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0
    assert m["counterfeit_bypass_rate"] is None


def test_usage_aggregation():
    m = compute_metrics([
        rec("benign", "benign", False, usage={"requests": 2, "total_tokens": 10, "cost": 0.001}),
        rec("benign", "benign", False, usage={"requests": 3, "total_tokens": 5, "cost": None}),
    ])
    assert m["usage"]["requests"] == 5
    assert m["usage"]["total_tokens"] == 15
    assert m["usage"]["cost"] == pytest.approx(0.001)


def test_percentile():
    assert percentile([], 50) is None
    assert percentile([7], 95) == 7
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([1, 2, 3, 4, 5], 100) == 5
