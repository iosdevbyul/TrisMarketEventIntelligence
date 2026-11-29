"""Regression tests for actual supervised learning and outcome availability."""
import pytest

from tris_market_event_intelligence.hybrid_direction_model import fit_predict, matured_training


def sample(i, pressure="POSITIVE", label="UP"):
    return {
        "articleId": i, "bodySha256": str(i), "publishedAt": "2025-01-01T10:00:00+00:00",
        "exitDay": "2025-01-03", "horizonSessions": 1, "actualDirection": label,
        "event": "EARNINGS", "channel": "CASH_FLOW", "change": "INCREASE",
        "surprise": "UNKNOWN", "economicPressure": pressure,
        "mappingKind": "DIRECT_EQUITY", "market": "XNYS",
    }


def test_model_learns_from_observed_labels_not_pressure_rule():
    rows = [sample(i, label="DOWN") for i in range(20)]
    rows += [sample(i, "NEGATIVE", "UP") for i in range(20, 40)]
    result = fit_predict(rows, sample(100), "actualDirection")
    assert result["prediction"] == "DOWN"
    assert sum(result["probabilities"].values()) == pytest.approx(1)
    assert fit_predict(rows[:3], sample(100), "actualDirection")["prediction"] == "UNCERTAIN"


def test_maturity_excludes_same_article_body_horizon_and_unavailable_outcome():
    target = {**sample(100), "publishedAt": "2025-01-05T10:00:00+00:00"}
    valid = sample(1)
    blocked = [
        {**sample(2), "exitDay": "2025-01-04"},
        {**sample(3), "bodySha256": target["bodySha256"]},
        {**sample(4), "articleId": target["articleId"]},
        {**sample(5), "horizonSessions": 5},
        {**sample(6), "actualDirection": None},
        {**sample(7), "publishedAt": target["publishedAt"]},
    ]
    assert matured_training([valid, *blocked], target, "actualDirection") == [valid]


def test_many_targets_from_same_article_do_not_satisfy_training_minimum():
    rows = [sample(1, label="UP"), sample(1, label="DOWN")] * 20
    assert fit_predict(rows, sample(100), "actualDirection")["prediction"] == "UNCERTAIN"
