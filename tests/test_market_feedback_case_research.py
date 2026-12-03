from tris_market_event_intelligence.autonomous_continuous_learning_cli import hypothesis_cases
from tris_market_event_intelligence.market_feedback_report_cli import summarize


def row(article, a, b):
    return {
        "articleId": article, "symbol": "ABC", "market": "XNYS",
        "fromChannel": "OTHER", "toChannel": "DEMAND",
        "aCorrect": a, "bCorrect": b, "actualDirection": "UP",
        "aPrediction": "UP" if a else "DOWN", "bPrediction": "UP" if b else "DOWN",
        "stockReturn": .1, "benchmarkReturn": .02, "excessReturn": .08,
        "exitDay": "2025-01-07",
    }


def test_case_samples_preserve_counterexamples_and_bound_size():
    rows = [row(i, False, True) for i in range(1, 5)] + [row(5, True, False)]
    cases = hypothesis_cases(rows, {"OTHER->DEMAND": {}})["OTHER->DEMAND"]
    assert [r["articleId"] for r in cases["corrected"]] == [1, 2]
    assert cases["regressed"][0]["articleId"] == 5
    assert cases["regressed"][0]["bPrediction"] == "DOWN"


def test_report_never_treats_pending_as_wrong():
    result = summarize({1: [], 5: []}, [], 118)
    assert result["status"] == "NO_OBSERVED_MARKET_FEEDBACK"
    assert result["horizons"]["1"]["aAccuracy"] is None
    assert result["horizons"]["5"]["unscoredPairs"] == 118


def test_independent_horizon_counts():
    result = summarize({1: [row(1, True, False), row(2, False, True)], 5: []}, [], 3)
    h1, h5 = result["horizons"]["1"], result["horizons"]["5"]
    assert h1["aAccuracy"] == h1["bAccuracy"] == .5
    assert h1["corrected"] == h1["regressed"] == 1
    assert h1["unscoredPairs"] == 1
    assert h5["aAccuracy"] is None
