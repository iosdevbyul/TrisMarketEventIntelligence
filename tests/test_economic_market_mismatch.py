from tris_market_event_intelligence.economic_market_mismatch_cli import diagnosis, select_cases


def row(article, a, b, actual, pressure="POSITIVE", surprise="UNKNOWN"):
    return {
        "articleId": article, "market": "XNYS", "symbol": "ABC", "mappingKind": "DIRECT",
        "entryDay": "2026-11-30", "exitDay": "2026-12-01",
        "aPrediction": a, "bPrediction": b, "actualDirection": actual,
        "aCorrect": a == actual, "bCorrect": b == actual,
        "fromChannel": "OTHER", "toChannel": "DEMAND",
        "AFeatures": {"event": "EARNINGS", "channel": "OTHER", "change": "INCREASE",
                      "surprise": surprise, "economicPressure": pressure},
    }


def test_diagnosis_keeps_semantics_and_returns_distinct_and_counts_controls():
    rows = [row(1, "DOWN", "UP", "DOWN"), row(2, "DOWN", "UP", "UP"),
            row(3, "UP", "UP", "NEUTRAL", surprise="ABOVE")]
    report = diagnosis({"horizons": {"1": {"cases": rows, "unscoredPairs": 4},
                                    "5": {"cases": [], "unscoredPairs": 7}}})
    h1, h5 = report["horizons"]["1"], report["horizons"]["5"]
    assert h1["pairs"] == 3 and h1["articles"] == 3 and h1["priceWindows"] == 1
    assert h1["a"]["correct"] == 1 and h1["a"]["wrong"] == 2
    assert h1["corrected"] == h1["regressed"] == 1
    pressure = h1["breakdown"]["economicPressure"]["POSITIVE"]
    assert pressure["actualCounts"] == {"UP": 1, "DOWN": 1, "NEUTRAL": 1}
    assert h1["unknownFeatures"]["surprise"]["count"] == 2
    assert h1["a"]["confusion"]["NEUTRAL"]["UP"] == 1
    assert h5["a"]["accuracy"] is None and h5["unscoredPairs"] == 7
    assert report["promotionAllowed"] is False


def test_review_sampling_includes_success_controls_and_respects_limit():
    def case(article, correct):
        return {"identity": {"articleId": article, "packet": {"publishedAt": "2026-12-01"}},
                "forecastSha256": "sha", "observations": [{"horizon": 1, "correct": correct}]}
    cases = [case(4, True), case(3, False), case(2, False), case(1, False)]
    assert [r["identity"]["articleId"] for r in select_cases(cases, 3)] == [1, 4, 2]
    assert select_cases(cases, 0) == []
