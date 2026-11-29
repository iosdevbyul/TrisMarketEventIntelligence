"""Independent validation must never learn from its own outcomes."""
import pytest

from tris_market_event_intelligence.hybrid_market_research_cli import MODELS, evaluate
from tris_market_event_intelligence.independent_hybrid_validation_cli import split_check


def identity(i, day):
    return {"articleId": i, "bodySha256": str(i),
            "packet": {"publishedAt": f"2025-01-{day:02d}T10:00:00+00:00"}}


def row(i, day, label):
    return {
        "articleId": i, "bodySha256": str(i),
        "publishedAt": f"2025-01-{day:02d}T10:00:00+00:00",
        "exitDay": f"2025-01-{day + 2:02d}", "horizonSessions": 1,
        "actualDirection": label, "relativeActualDirection": label,
        "event": "EARNINGS", "channel": "CASH_FLOW", "change": "INCREASE",
        "surprise": "UNKNOWN", "economicPressure": "POSITIVE",
        "mappingKind": "DIRECT_EQUITY", "market": "XNYS", "symbol": "ABC",
    }


def test_split_rejects_overlap_and_nonlater_articles():
    dev = [identity(1, 5)]
    split_check(dev, [identity(2, 6)])
    with pytest.raises(ValueError, match="overlapping"):
        split_check(dev, [identity(1, 6)])
    with pytest.raises(ValueError, match="overlapping"):
        split_check(dev, [{**identity(2, 6), "bodySha256": "1"}])
    with pytest.raises(ValueError, match="follow"):
        split_check(dev, [identity(2, 5)])


def test_validation_labels_never_enter_training():
    dev = [row(i, 1, "UP" if i % 2 else "DOWN") for i in range(20)]
    first = row(100, 10, "UP")
    second = row(101, 20, "UP")
    changed = {**first, "actualDirection": "DOWN", "relativeActualDirection": "DOWN"}
    original = evaluate(dev, targets=[first, second])
    altered = evaluate(dev, targets=[changed, second])
    for model in MODELS:
        for label in ("actualDirection", "relativeActualDirection"):
            a = [r for r in original["predictions"] if r["model"] == model and r["label"] == label]
            b = [r for r in altered["predictions"] if r["model"] == model and r["label"] == label]
            assert len(a) == len(b) == 2
            assert [r["probabilities"] for r in a] == [r["probabilities"] for r in b]
            assert all(r["trainingArticles"] == 20 for r in a + b)
