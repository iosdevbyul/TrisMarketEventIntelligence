import httpx
import pytest

from tris_market_event_intelligence import autonomous_continuous_learning_cli as engine
from tris_market_event_intelligence import economic_market_mismatch_cli as mismatch
from tris_market_event_intelligence.autonomous_runtime_validation import snapshot
from tris_market_event_intelligence.economic_market_mismatch_cli import diagnosis, select_cases
from tris_market_event_intelligence.experience_memory import digest
from tris_market_event_intelligence.market_feedback_report_cli import inspect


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


def write_cohort(path, state, article_id):
    """Sealed artifacts using the real seed/batch layout and feedback contracts."""
    inst = {"id": "I1", "market": "XNYS", "symbol": "ABC", "mappingKind": "DIRECT"}
    identity = {
        "articleId": article_id, "bodySha256": str(article_id),
        "packet": {"title": "Fixture", "publishedAt": "2026-11-30T12:00:00+00:00",
                   "instruments": [inst], "sourcePassages": [{"id": "E1", "text": "Evidence"}]},
    }
    features = row(article_id, "DOWN", "UP", "UP")["AFeatures"]
    plan = engine.seal(path / "cohort.json", {"identities": [identity]})
    original = engine.seal(path / (digest(identity) + ".channel-features.json"), {
        "identity": identity, "baseline": [
            {**features, "instrument": inst, "evidenceQuote": "Evidence"},
        ],
    })
    forecast = engine.seal(path / "forecast.json", {
        "cohortSha256": plan["recordSha256"],
        "status": "LOCAL_FORWARD_FORECASTS_SEALED",
        "evaluationPricesRead": False, "promotionAllowed": False,
        "policy": engine.forward.POLICY, "window": engine.forward.WINDOW,
        "sealedAt": "2026-11-30T13:00:00+00:00",
        "computeReservationId": f"reservation-{article_id}",
        "articles": [{
            "articleId": article_id, "featureRecordSha256": original["recordSha256"],
            "forecasts": [{"instrument": inst, "AFeatures": features,
                           "BFeatures": {**features, "channel": "DEMAND"}}],
        }],
    })
    report = engine.seal(path / "evaluation-fixture.json", {
        "forecastSha256": forecast["recordSha256"], "status": "COMPLETE",
        "evaluationPolicy": "retryable-market-feedback-v2",
        "rows": [{
            "articleId": article_id, "symbol": "ABC", "market": "XNYS",
            "horizonSessions": 1, "label": "actualDirection",
            "model": "LOGISTIC_REGRESSION", "status": "SCORED", "actualDirection": "UP",
            "A": {"prediction": "DOWN", "probabilities": {"DOWN": 1}},
            "B": {"prediction": "UP", "probabilities": {"UP": 1}},
            "stockReturn": 0.02, "benchmarkReturn": 0.01, "excessReturn": 0.01,
            "entryDay": "2026-11-30", "exitDay": "2026-12-01",
        }],
    })
    engine.save_feedback(state, forecast, report)
    return forecast["recordSha256"]


def test_nested_batch_and_seed_diagnosis_uses_verified_inventory(tmp_path, monkeypatch):
    state = tmp_path / engine.ENGINE
    engine.seal(state / "config.json", {})
    (state / "engine.lock").touch()
    seed_sha = write_cohort(tmp_path / engine.SEED, state, 1)
    batch = state / "batches" / "batch-000001"
    engine.seal(batch / "batch.json", {})
    batch_sha = write_cohort(batch, state, 2)
    # A similarly named directory under root is not an inventory cohort.
    (tmp_path / batch.name).mkdir()
    feedback = inspect(tmp_path, state)
    inventory = snapshot(tmp_path, state)
    assert {c["run"] for c in feedback["cohorts"]} == {engine.SEED, batch.name}
    assert inventory["forecasts"][batch_sha]["run"] == str(batch.relative_to(tmp_path))
    cases = mismatch.bind_cases(tmp_path, feedback, inventory)
    assert {c["forecastSha256"] for c in cases} == {seed_sha, batch_sha}
    assert {c["identity"]["articleId"] for c in cases} == {1, 2}
    assert all(c["observations"][0]["actual"] == "UP" for c in cases)

    # Exercise the actual CLI orchestration; only local inference is mocked.
    reviewed = []

    def review(client, model, case, out):
        reviewed.append(case["identity"]["articleId"])
        return {"status": "REVIEWED", "error": None, "hypotheses": []}

    monkeypatch.setattr(mismatch, "review_case", review)
    out = tmp_path / "p1-economic-market-mismatch-test"
    with httpx.Client() as client:
        report = mismatch.run(tmp_path, out, "gemma4:e2b", 10, client)
    assert report["status"] == "DIAGNOSIS_COMPLETE"
    assert report["horizons"]["1"]["pairs"] == report["reviewed"] == 2
    assert sorted(reviewed) == [1, 2]
    assert engine.read(out / "diagnosis-report.json") == report

    feedback["cohorts"][0]["run"] = "not-a-cohort"
    with pytest.raises(ValueError, match="Feedback cohort inventory mismatch"):
        mismatch.bind_cases(tmp_path, feedback, inventory)
