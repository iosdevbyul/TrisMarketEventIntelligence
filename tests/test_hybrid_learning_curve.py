"""Verify learning curve population matching and unavailable budgets."""
from tris_market_event_intelligence.hybrid_learning_curve import learning_curve


def sample(i, *, target=False):
    return {
        "articleId": i, "bodySha256": str(i), "market": "XNYS", "symbol": "ABC",
        "publishedAt": "2025-02-01T10:00:00+00:00" if target else "2025-01-01T10:00:00+00:00",
        "exitDay": "2025-02-03" if target else "2025-01-03",
        "horizonSessions": 1, "actualDirection": "UP" if i % 2 else "DOWN",
        "relativeActualDirection": "UP" if i % 2 else "DOWN",
        "event": "EARNINGS", "channel": "CASH_FLOW", "change": "INCREASE",
        "surprise": "UNKNOWN", "economicPressure": "POSITIVE" if i % 2 else "NEGATIVE",
        "mappingKind": "DIRECT_EQUITY",
    }


def test_curve_uses_same_targets_and_marks_missing_budgets():
    train = [sample(i) for i in range(40)]
    targets = [sample(100, target=True), sample(101, target=True)]
    report = learning_curve(train, targets)
    result = report["comparisons"]["1d:actualDirection:NAIVE_BAYES"]
    assert result["supportedBudgets"] == [20, 40]
    assert result["matchedPopulation"] == 2
    assert [p["matchedCount"] for p in result["points"]] == [2, 2, 0, 0, 0]
    assert all(p["accuracy"] is None for p in result["points"][2:])
    assert report["promotionAllowed"] is False


def test_curve_intersects_scored_targets_across_budgets():
    train = [sample(i) for i in range(20)]
    train += [
        {**sample(i), "publishedAt": "2025-01-15T10:00:00+00:00",
         "exitDay": "2025-01-17"}
        for i in range(20, 40)
    ]
    early = {**sample(100, target=True), "publishedAt": "2025-01-10T10:00:00+00:00"}
    late = sample(101, target=True)
    result = learning_curve(train, [early, late])["comparisons"][
        "1d:actualDirection:LOGISTIC_REGRESSION"
    ]
    assert result["matchedPopulation"] == 1
    assert [p["availableScored"] for p in result["points"][:2]] == [2, 1]
    assert [p["matchedCount"] for p in result["points"][:2]] == [1, 1]
