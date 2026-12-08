import pytest

from tris_market_event_intelligence.target_relevance_research_cli import (
    join,
    metrics,
    row_key,
    same_session_day,
    source_packet,
    summarize,
    validate,
)


def case():
    inst = {"id": "M1", "name": "Market", "symbol": "ABC", "market": "XNYS",
            "mappingKind": "MARKET_INDEX", "actualDirection": "DOWN"}
    return {"forecastSha256": "sha", "identity": {
        "articleId": 1, "packet": {
            "title": "Company announcement", "publishedAt": "2026-12-03T12:00:00Z",
            "sourcePassages": [{"id": "E1", "text": "A company launches a product",
                                "stockReturn": -.05}],
            "actualDirection": "DOWN",
        }}, "instruments": [inst], "outcome": "DOWN"}


def test_source_only_and_explicit_abstention():
    packet = source_packet(case())
    assert "actualDirection" not in packet and "stockReturn" not in packet["sourcePassages"][0]
    assert "actualDirection" not in packet["instruments"][0]
    answer = {"decisions": {"M1": {"decision": "ABSTAIN", "evidence_id": "",
                                  "reason": "No aggregate market link"}}}
    assert validate(answer, packet)["M1"]["evidenceQuote"] is None
    with pytest.raises(ValueError, match="INCOMPLETE_TARGET_COVERAGE"):
        validate({"decisions": {}}, packet)
    answer["decisions"]["M1"]["decision"] = "RELEVANT"
    with pytest.raises(ValueError, match="INVALID_RELEVANCE_EVIDENCE"):
        validate(answer, packet)
    answer["decisions"]["M1"]["evidence_id"] = "E1"
    assert validate(answer, packet)["M1"]["evidenceQuote"] == packet["sourcePassages"][0]["text"]


def baseline(article, prediction, horizon=1, label="actualDirection"):
    return {"forecastSha256": "sha", "articleId": article, "instrumentId": "M1",
            "market": "XNYS", "symbol": "ABC", "mappingKind": "MARKET_INDEX",
            "horizon": horizon, "label": label,
            "A": {"prediction": prediction, "probabilities": {"UP": .5, "DOWN": .5}}}


def test_gate_preserves_denominator_and_correct_abstentions():
    rows = [baseline(1, "UP"), baseline(2, "DOWN"), baseline(3, "DOWN"),
            baseline(4, "UP"), baseline(5, "UP", 5)]
    observed = {row_key(r): {"A": r["A"], "status": "SCORED", "actualDirection": "DOWN",
                             "entryDay": "2026-12-03", "exitDay": "2026-12-04"}
                for r in rows[:3]}
    reviews = [{"forecastSha256": "sha", "articleId": article,
                "decisions": {"M1": {"decision": "ABSTAIN"}}} for article in (1, 2)]
    joined = join(rows, observed, reviews)
    report = summarize(joined)
    h1 = report["1:actualDirection"]
    assert h1["sealedPairs"] == 4 and h1["baselineScored"] == 3
    assert h1["baselineCorrect"] == 2 and h1["candidateCorrect"] == 1
    assert h1["withheldWrong"] == h1["withheldCorrect"] == 1
    assert h1["scoredCoverage"] == 1 / 3
    assert h1["candidateSelectiveAccuracy"] == 1
    assert h1["correctPerOriginalScoredPair"] == 1 / 3
    assert h1["baselinePriceWindows"] == 1
    assert report["5:actualDirection"]["baselineAccuracy"] is None
    assert metrics([])["scoredCoverage"] is None


def test_relative_and_absolute_remain_separate():
    rows = [baseline(1, "UP"), baseline(1, "UP", label="relativeActualDirection")]
    observed = {row_key(r): {"A": r["A"], "status": "SCORED", "actualDirection": "DOWN",
                             "relativeActualDirection": "UP", "entryDay": "2026-12-03",
                             "exitDay": "2026-12-04"} for r in rows}
    report = summarize(join(rows, observed, []))
    assert report["1:actualDirection"]["baselineCorrect"] == 0
    assert report["1:relativeActualDirection"]["baselineCorrect"] == 1


def test_forward_gate_must_precede_first_possible_session():
    forecast = {"sealedAt": "2026-12-03T12:00:00Z",
                "articles": [{"forecasts": [{"instrument": {"market": "XKRX"}}]}]}
    assert same_session_day(forecast, [{"reviewedAt": "2026-12-03T13:00:00Z"}])
    assert not same_session_day(forecast, [{"reviewedAt": "2026-12-03T16:00:00Z"}])
    assert not same_session_day(forecast, [{"reviewedAt": "2026-12-03T11:00:00Z"}])
