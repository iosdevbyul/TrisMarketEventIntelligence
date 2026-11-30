"""Independent validation must never learn from its own outcomes."""
from datetime import UTC, datetime

import pytest

from tris_market_event_intelligence.hybrid_market_research_cli import MODELS, evaluate
from tris_market_event_intelligence.independent_hybrid_validation_cli import (
    check_exposed,
    freeze_training,
    selection_coverage,
    split_check,
)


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


def test_previously_exposed_ids_and_bodies_cannot_enter_holdout():
    exposed = [identity(367, 7), identity(21, 8), identity(49, 9)]
    with pytest.raises(ValueError, match="previously exposed"):
        check_exposed([identity(367, 10)], exposed)
    with pytest.raises(ValueError, match="bodySha256"):
        check_exposed([{**identity(999, 10), "bodySha256": "21"}], exposed)
    check_exposed([identity(999, 10)], exposed)


def test_fixed_maturity_does_not_expand_during_holdout():
    early = row(1, 1, "UP")
    late = row(2, 4, "DOWN")
    frozen = freeze_training([early, late], datetime(2025, 1, 7, tzinfo=UTC))
    assert frozen == [early]
    # The later row would mature on Jan 8, but it is not admitted mid-holdout.
    assert freeze_training([early, late], datetime(2025, 1, 10, tzinfo=UTC)) == [early, late]


def test_selection_coverage_includes_unselected_and_empty_articles():
    a = identity(1, 1)
    b = identity(2, 2)
    a["packet"]["instruments"] = [{"market": "XNYS", "symbol": "ABC"},
                                  {"market": "XNYS", "symbol": "DEF"}]
    b["packet"]["instruments"] = [{"market": "XNYS", "symbol": "ABC"}]
    result = selection_coverage([a, b], [row(1, 1, "UP"), row(1, 1, "UP")])
    assert result["candidateArticleInstrumentPairs"] == 3
    assert result["selectedPairs"] == 1
    assert result["unselectedPairs"] == 2
    assert result["articlesWithoutSelectedTargets"] == 1
    with pytest.raises(ValueError, match="outside frozen"):
        selection_coverage([a, b], [{**row(1, 1, "UP"), "symbol": "BAD"}])
