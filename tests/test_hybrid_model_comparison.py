"""Matched model comparison and feature quality regression tests."""
import pytest

from tris_market_event_intelligence.hybrid_market_research_cli import MODELS, evaluate
from tris_market_event_intelligence.hybrid_model_comparison import feature_quality, fit_softmax


def row(i, pressure="POSITIVE", actual="DOWN"):
    return {
        "articleId": i, "bodySha256": str(i), "publishedAt": "2025-01-01T10:00:00+00:00",
        "exitDay": "2025-01-03", "horizonSessions": 1,
        "actualDirection": actual, "relativeActualDirection": actual,
        "event": "EARNINGS", "channel": "CASH_FLOW", "change": "INCREASE",
        "surprise": "UNKNOWN", "economicPressure": pressure,
        "mappingKind": "DIRECT_EQUITY", "market": "XNYS", "symbol": "ABC",
    }


def test_softmax_learns_outcome_relationship():
    training = [row(i) for i in range(20)]
    training += [row(i, "NEGATIVE", "UP") for i in range(20, 40)]
    prediction = fit_softmax(training, row(100), "actualDirection")
    assert prediction["prediction"] == "DOWN"
    assert sum(prediction["probabilities"].values()) == pytest.approx(1.0)
    assert fit_softmax(training[:3], row(100), "actualDirection")["prediction"] == "UNCERTAIN"


def test_evaluation_matches_population_and_matured_training():
    training = [row(i) for i in range(20)]
    training += [row(i, "NEGATIVE", "UP") for i in range(20, 40)]
    target = {**row(100), "publishedAt": "2025-01-10T10:00:00+00:00",
              "exitDay": "2025-01-13"}
    result = evaluate([target, *training])
    for model in MODELS:
        m = result["metrics"][f"1d:actualDirection:{model}"]
        assert m["eligible"] == 41
        assert m["count"] == 1
        assert m["coverage"] == pytest.approx(1 / 41)
        assert m["multiclassBrier"] >= 0
        assert m["logLoss"] >= 0
    scored = [r for r in result["predictions"] if r["probabilities"] is not None]
    assert len(scored) == 6
    assert {r["trainingArticles"] for r in scored} == {40}
    assert {r["articleId"] for r in scored} == {100}


def test_feature_quality_counts_instruments_once_across_horizons():
    original = row(1)
    report = feature_quality([original, {**original, "horizonSessions": 5}], 3)
    assert report["instrumentRows"] == 1
    assert report["articlesWithoutFeatures"] == 2
    assert report["distributions"]["economicPressure"] == {"POSITIVE": 1}
    with pytest.raises(ValueError, match="Conflicting features"):
        feature_quality([original, {**original, "economicPressure": "NEGATIVE"}], 1)
