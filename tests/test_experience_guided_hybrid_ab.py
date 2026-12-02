"""Matched A/B research must preserve identity, labels and training populations."""
import json
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from tris_market_event_intelligence import experience_guided_hybrid_ab_cli as ab
from tris_market_event_intelligence.hybrid_direction_model import FIELDS
from tris_market_event_intelligence.hybrid_market_research_cli import MODELS


def identity(i, symbols):
    return {
        "articleId": i, "bodySha256": str(i),
        "packet": {"publishedAt": "2025-02-01T12:00:00+00:00",
                   "instruments": [{"market": "XNYS", "symbol": s} for s in symbols]},
    }


def row(i, symbol, direction, *, model="LOGISTIC_REGRESSION", pressure="POSITIVE"):
    probabilities = {d: .8 if d == direction else .1 for d in ab.LABELS}
    return {
        "articleId": i, "bodySha256": str(i), "market": "XNYS", "symbol": symbol,
        "publishedAt": "2025-02-01T12:00:00+00:00", "entryDay": "2025-01-31",
        "exitDay": "2025-02-03", "horizonSessions": 1, "label": "actualDirection",
        "model": model, "prediction": direction, "probabilities": probabilities,
        "actualDirection": "UP", "relativeActualDirection": "UP", "stockReturn": .02,
        "benchmarkReturn": .01, "excessReturn": .01, "pricesSha256": "price",
        "trainingRows": 40, "trainingArticles": 20, "mappingKind": "DIRECT_EQUITY",
        **{k: values[0] for k, values in FIELDS.items()}, "economicPressure": pressure,
    }


def test_matched_delta_does_not_reward_different_selection():
    identities = [identity(1, ["A", "B", "C", "D"])]
    a = [row(1, "A", "DOWN"), row(1, "B", "UP")]
    b = [row(1, "A", "UP", pressure="NEGATIVE"), row(1, "C", "UP")]
    result = ab.compare(identities, a, b)[ab.PRIMARY]
    assert result["matchedCount"] == 1
    assert result["aOnlyScored"] == result["bOnlyScored"] == 1
    assert result["bCorrectedAErrors"] == 1 and result["bLostACorrect"] == 0
    assert result["accuracyDelta"] == 1
    assert result["aAllCandidateCorrectYield"] == .25
    assert result["bAllCandidateCorrectYield"] == .5
    assert result["aNotScored"] == result["bNotScored"] == 2
    assert ab.feature_changes(a, b)["changedFields"] == {"economicPressure": 1}


@pytest.mark.parametrize("field,value", [
    ("actualDirection", "DOWN"), ("pricesSha256", "wrong"), ("trainingRows", 41),
    ("stockReturn", .03), ("exitDay", "2025-02-04"),
])
def test_outcome_or_training_mismatch_rejected(field, value):
    a = row(1, "A", "UP")
    with pytest.raises(ValueError, match="mismatch"):
        ab.compare([identity(1, ["A"])], [a], [{**a, field: value}])


def test_prior_and_unchanged_features_are_invariant():
    a = row(1, "A", "UP", model="TRAINING_PRIOR")
    b = row(1, "A", "DOWN", model="TRAINING_PRIOR", pressure="NEGATIVE")
    with pytest.raises(ValueError, match="different predictions"):
        ab.compare([identity(1, ["A"])], [a], [b])
    a, b = row(1, "A", "UP"), row(1, "A", "DOWN")
    with pytest.raises(ValueError, match="different predictions"):
        ab.compare([identity(1, ["A"])], [a], [b])


def test_no_match_reports_null_and_duplicate_rejected():
    a = row(1, "A", "UP")
    result = ab.compare([identity(1, ["A", "B"])], [a], [row(1, "B", "UP")])
    assert result[ab.PRIMARY]["accuracyDelta"] is None
    assert result[ab.PRIMARY]["matchedCount"] == 0
    with pytest.raises(ValueError, match="Duplicate"):
        ab.compare([identity(1, ["A"])], [a, a], [])


def test_cutoff_includes_latest_outcome_maturity():
    assert ab.policy_cutoff({
        "latestSourcePublication": "2025-01-10T12:00:00+00:00",
        "latestObservedExitDay": "2025-01-17",
    }) == datetime(2025, 1, 19, tzinfo=UTC)


def test_arm_same_packet_only_guidance_and_resumable(tmp_path, monkeypatch):
    from contextlib import contextmanager

    article = identity(1, ["A"])
    policy = {"recordSha256": "candidate"}
    monkeypatch.setattr(ab, "candidate_guidance", Mock(return_value="instrument-specific"))
    extract = Mock(return_value=[])
    monkeypatch.setattr(ab, "extract", extract)

    @contextmanager
    def capture(*args):
        yield [{"model": "gemma4:e2b", "model_digest": ab.approved_digest("gemma4:e2b"),
                "ollama_version": ab.APPROVED_OLLAMA_VERSION, "request_id": str(args)}]

    monkeypatch.setattr(ab, "capture_inference", capture)
    for arm in ("A", "B"):
        ab.seal_arm(Mock(), "gemma4:e2b", [article], tmp_path / arm, policy, "cohort", arm)
    assert extract.call_args_list[0].args[2] == extract.call_args_list[1].args[2] == article["packet"]
    assert extract.call_args_list[0].kwargs["guidance"] == ""
    assert extract.call_args_list[1].kwargs["guidance"] == "instrument-specific"
    ab.seal_arm(Mock(), "gemma4:e2b", [article], tmp_path / "B", policy, "cohort", "B")
    assert extract.call_count == 2
    with pytest.raises(ValueError, match="binding"):
        ab.seal_arm(Mock(), "gemma4:e2b", [article], tmp_path / "B", policy, "other", "B")


def test_real_model_fits_hold_training_fixed_and_prior_invariant():
    from tris_market_event_intelligence.hybrid_market_research_cli import evaluate

    train = []
    for i in range(20):
        r = row(i + 10, "A", "UP", pressure="POSITIVE" if i % 2 else "NEGATIVE")
        label = "UP" if i % 2 else "DOWN"
        train.append({**r, "publishedAt": "2025-01-01T12:00:00+00:00",
                      "exitDay": "2025-01-03", "actualDirection": label,
                      "relativeActualDirection": label})
    a = evaluate(train, targets=[row(1, "A", "UP")])
    b = evaluate(train, targets=[row(1, "A", "UP", pressure="NEGATIVE")])
    result = ab.compare([identity(1, ["A"])], a["predictions"], b["predictions"])
    for model in MODELS:
        assert result[f"1d:actualDirection:{model}"]["matchedCount"] == 1
    assert result["1d:actualDirection:TRAINING_PRIOR"]["accuracyDelta"] == 0


def test_separate_price_snapshot_is_source_bound(tmp_path, monkeypatch):
    mappings = tmp_path / "mappings.csv"
    mappings.write_text("reviewed mapping")
    monkeypatch.setattr(ab, "_mappings", lambda path: {"Issuer": {"symbol": "ABC", "benchmark": "SPY"}})
    prices = tmp_path / "evaluation.csv"
    expected = {s for _, symbol, benchmark, _ in ab.BASE.values() for s in (symbol, benchmark)} | {"ABC"}
    prices.write_text("symbol,date,adjusted_close,source\n"
                      "ABC,2025-01-21,100,Yahoo Finance via yfinance; daily auto_adjust=True\n")
    manifest_path = prices.with_name(prices.name + ".manifest.json")
    manifest = {
        "schemaVersion": "market_price_collection_v1", "provider": "Yahoo Finance via yfinance",
        "adjustment": "yfinance history(auto_adjust=True) Close", "pointInTimeArchive": False,
        "includesResearchUniverse": True, "outputSha256": ab.sha(prices),
        "mappingsSha256": ab.sha(mappings), "requestedSymbols": sorted(expected),
        "missingSymbols": sorted(expected - {"ABC"}), "priceRows": 1,
        "periodStartInclusive": "2025-01-15", "periodEndExclusive": "2025-02-01",
        "retrievedAt": "2025-02-01T12:00:00+00:00",
    }
    manifest_path.write_text(json.dumps(manifest))
    assert ab.evaluation_snapshot(prices, mappings) == ab.sha(manifest_path)
    prices.write_text(prices.read_text().replace("100", "101"))
    with pytest.raises(ValueError, match="manifest or source"):
        ab.evaluation_snapshot(prices, mappings)
    manifest["outputSha256"] = ab.sha(prices)
    manifest["missingSymbols"] = []
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="coverage"):
        ab.evaluation_snapshot(prices, mappings)


def test_later_cohort_scans_all_verified_articles_and_reports_price_gap(tmp_path, monkeypatch):
    import argparse
    import sqlite3

    from tris_market_event_intelligence import autonomous_market_experience_cli as autonomous

    db = tmp_path / "news.sqlite3"
    with sqlite3.connect(db):
        pass
    early = {"articleId": 1, "bodySha256": "early", "title": "Early", "body": "Early",
             "publishedAt": "2025-01-01T00:00:00+00:00", "detectedAt": "2025-01-02T00:00:00+00:00"}
    late = {**early, "articleId": 10001, "bodySha256": "late",
            "publishedAt": "2025-02-01T00:00:00+00:00", "detectedAt": "2025-02-02T00:00:00+00:00"}
    fetch = Mock(return_value=([early, late], {"selected": 2, "validCompleteRows": 2}))
    monkeypatch.setattr(autonomous, "verified_articles", fetch)
    monkeypatch.setattr(autonomous, "_mappings", lambda path: {})
    monkeypatch.setattr(autonomous, "_prices", lambda path: [])
    monkeypatch.setattr(autonomous, "evidence_passages", lambda body: [{"id": "E1", "text": "source"}])
    monkeypatch.setattr(autonomous, "substantive", lambda text: True)
    monkeypatch.setattr(autonomous, "universe", lambda article, mappings: [
        {"market": "XNYS", "symbol": "ABC", "benchmark": "SPY"},
    ])
    diagnostics = {}
    args = argparse.Namespace(db=db, mappings=tmp_path, prices=tmp_path, exclude_run=[],
                              model="gemma4:e2b", limit=30, scan_all_articles=True,
                              published_after=datetime(2025, 1, 20, tzinfo=UTC),
                              coverage_diagnostics=diagnostics)
    assert autonomous.cohort(args, [], []) == []
    fetch.assert_called_once_with(db, None)
    assert diagnostics["afterPublicationCutoff"] == 1
    assert diagnostics["noFullPriceWindow"] == 1
    assert diagnostics["latestValidPublication"] == late["publishedAt"]
