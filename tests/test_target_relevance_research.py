import httpx
import pytest

from tris_market_event_intelligence import autonomous_continuous_learning_cli as engine
from tris_market_event_intelligence import target_relevance_research_cli as relevance
from tris_market_event_intelligence.experience_memory import digest
from tris_market_event_intelligence.market_feedback_report_cli import inspect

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


def write_cohort(path, state, article):
    inst = {"id": "M1", "name": "Market", "symbol": "ABC", "market": "XNYS",
            "mappingKind": "MARKET_INDEX"}
    identity = {"articleId": article, "bodySha256": str(article),
                "packet": {"title": "Fixture", "publishedAt": "2026-11-30T12:00:00Z",
                           "instruments": [inst], "sourcePassages": [{"id": "E1", "text": "Fact"}]}}
    plan = engine.seal(path / "cohort.json", {"identities": [identity]})
    feature = engine.seal(path / (digest(identity) + ".channel-features.json"),
                          {"identity": identity})
    features = {"channel": "SUPPLY", "event": "EARNINGS", "change": "INCREASE",
                "surprise": "UNKNOWN", "economicPressure": "POSITIVE"}
    predictions = [
        {"model": relevance.MODEL, "horizonSessions": h, "label": label,
         "A": {"prediction": "UP", "probabilities": {"UP": .8, "DOWN": .1, "NEUTRAL": .1}},
         "B": {"prediction": "UP", "probabilities": {"UP": .8, "DOWN": .1, "NEUTRAL": .1}}}
        for h in (1, 5) for label in relevance.LABEL_KEYS
    ]
    forecast = engine.seal(path / "forecast.json", {
        "cohortSha256": plan["recordSha256"], "status": "LOCAL_FORWARD_FORECASTS_SEALED",
        "evaluationPricesRead": False, "promotionAllowed": False,
        "policy": engine.forward.POLICY, "window": engine.forward.WINDOW,
        "sealedAt": "2026-11-30T13:00:00+00:00", "computeReservationId": f"reservation-{article}",
        "articles": [{"articleId": article, "featureRecordSha256": feature["recordSha256"],
                      "forecasts": [{"instrument": inst, "AFeatures": features,
                                     "BFeatures": features, "predictions": predictions}]}],
    })
    report = engine.seal(path / "evaluation-fixture.json", {
        "forecastSha256": forecast["recordSha256"], "status": "COMPLETE",
        "evaluationPolicy": "retryable-market-feedback-v2",
        "rows": [{**p, "articleId": article, "symbol": "ABC", "market": "XNYS",
                  "status": "SCORED", "actualDirection": "DOWN", "relativeActualDirection": "UP",
                  "stockReturn": -.01, "benchmarkReturn": -.02, "excessReturn": .01,
                  "entryDay": "2026-12-01", "exitDay": "2026-12-02"}
                 for p in predictions if p["horizonSessions"] == 1],
    })
    engine.save_feedback(state, forecast, report)
    return forecast["recordSha256"]


def test_exposed_development_real_nested_artifact_binding(tmp_path, monkeypatch):
    state = tmp_path / engine.ENGINE
    engine.seal(state / "config.json", {})
    (state / "engine.lock").touch()
    write_cohort(tmp_path / engine.SEED, state, 1)
    batch = state / "batches" / "batch-000001"
    engine.seal(batch / "batch.json", {})
    write_cohort(batch, state, 2)
    p1 = tmp_path / "p1-economic-market-mismatch-v1"
    p1plan = engine.seal(p1 / "diagnosis-plan.json", {"feedback": inspect(tmp_path, state)})
    engine.seal(p1 / "diagnosis-report.json", {
        "status": "DIAGNOSIS_COMPLETE", "planSha256": p1plan["recordSha256"],
    })
    reviewed = []

    def review(client, model, case, out):
        packet = source_packet(case)
        assert set(packet) == {"title", "publishedAt", "sourcePassages", "instruments", "bodyTruncated"}
        reviewed.append(case["identity"]["articleId"])
        return {"forecastSha256": case["forecastSha256"], "articleId": case["identity"]["articleId"],
                "status": "COMPLETE", "reviewedAt": "2026-12-08T12:00:00Z",
                "decisions": {"M1": {"decision": "ABSTAIN"}}}

    monkeypatch.setattr(relevance, "review", review)
    out = tmp_path / "p1-target-relevance-test"
    out.mkdir()
    with httpx.Client() as client:
        report = relevance.run_development(tmp_path, out, p1, "gemma4:e2b", 1, client)
        assert relevance.run_development(tmp_path, out, p1, "gemma4:e2b", 1, client) == report
    assert reviewed == [1]
    absolute = report["metrics"]["1:actualDirection"]
    relative = report["metrics"]["1:relativeActualDirection"]
    assert absolute["baselineScored"] == relative["baselineScored"] == 2
    assert absolute["withheldWrong"] == relative["withheldCorrect"] == 1
    assert absolute["gateCountsScored"] == {"ABSTAIN": 1, "UNCHANGED_A": 1}
    assert relative["baselineCorrect"] == 2 and relative["candidateCorrect"] == 1
    assert report["metrics"]["5:actualDirection"]["baselineUnscored"] == 2
    assert report["independentValidation"] is False


def test_join_rejects_changed_baseline():
    r = baseline(1, "UP")
    with pytest.raises(ValueError, match="Evaluation changed baseline prediction"):
        join([r], {row_key(r): {"A": {"prediction": "DOWN"}}}, [])
