"""Actual P1 failure regressions and source-only candidate contract."""
import json
from contextlib import contextmanager

import pytest

from tris_market_event_intelligence import prediction_error_correction_cli as p2

# Recorded in PR339 actual case 63. The annual observation rose, while the
# monthly observation fell. These are source values, not subsequent prices.
FACTS = [
    {"evidence_id": "F5", "metric": "OUTPUT_PRICE", "subject": "총산출물가지수",
     "period": "MONTHLY", "value": "0.1", "change": "DECREASE",
     "measurement_basis": "UNSPECIFIED", "quote": "총산출물가지수는 전월대비 0.1% 하락"},
    {"evidence_id": "F6", "metric": "OUTPUT_PRICE", "subject": "총산출물가지수",
     "period": "ANNUAL", "value": "14.7", "change": "INCREASE",
     "measurement_basis": "UNSPECIFIED", "quote": "전년동월대비 14.7% 상승"},
]
OPTIONS = [
    {"id": "M5", "name": "Korean KOSPI stocks", "market": "XKRX", "symbol": "^KS11",
     "benchmark": "^KQ11", "mappingKind": "MARKET_INDEX"},
    {"id": "M6", "name": "Korean KOSDAQ stocks", "market": "XKRX", "symbol": "^KQ11",
     "benchmark": "^KS11", "mappingKind": "MARKET_INDEX"},
]


def claim(fact, transmission):
    return {key: fact[key] for key in ("period", "change", "measurement_basis")} | {
        "fact_id": fact["evidence_id"], "transmission": transmission,
    }


def proposal():
    return {
        "instrument_id": "M5",
        "upside": claim(FACTS[0], "If selling prices pass through to buyers, costs can ease."),
        "downside": claim(FACTS[1], "Sustained higher output prices can pressure purchasers."),
        "economic_direction": "UNKNOWN", "economic_basis": "UNRESOLVED",
        "economic_reason": "Net exposure is uncertain.",
        "market_direction": "UP", "market_basis": "POSITIVE_DOMINANT",
        "market_reason": "If near-term cost relief dominates, expected margins may improve.",
    }


def bind(row, options=None):
    return p2.bind_corrected_answer({"candidates": [row]}, options or OPTIONS[:1], FACTS)


def test_actual_period_and_sign_failure_is_rejected_not_rewritten():
    row = proposal()
    row["downside"]["change"] = "DECREASE"
    economic, market, _ = bind(row)
    assert economic[0]["status"] == market[0]["status"] == "VALIDATION_FAILED"
    assert market[0]["error"] == "FACT_CHANGE_MISMATCH"
    assert market[0]["direction"] == "UNCERTAIN"
    row = proposal()
    row["downside"]["period"] = "MONTHLY"
    assert bind(row)[1][0]["error"] == "FACT_PERIOD_MISMATCH"


def test_actual_f5_f6_counterargument_cannot_bypass_structured_claims():
    row = proposal()
    row["downside"]["transmission"] = (
        "Decreasing output prices (F5, F6) suggest some downward pressure on final "
        "goods prices, which might offset some PPI effects."
    )
    assert bind(row)[1][0]["error"] == "UNSTRUCTURED_FACT_REFERENCE_OR_NUMBER"


@pytest.mark.parametrize("reason", [
    "Mixed trade data points to an uncertain near-term direction.",
    (
        "The data shows mixed signals: falling prices but rising volume. "
        "Without firm-level data, the net effect is unclear."
    ),
    (
        "The overall picture is mixed within the producer price data, suggesting no "
        "strong directional signal for the broader KOSDAQ sector based solely on this data."
    ),
])
def test_actual_uncertainty_as_neutral_is_rejected(reason):
    row = proposal()
    row.update(market_direction="NEUTRAL", market_basis="UNRESOLVED", market_reason=reason)
    assert bind(row)[1][0]["error"] == "DIRECTION_BASIS_MISMATCH"
    row["market_basis"] = "BOUNDED_REACTION"
    market = bind(row)[1][0]
    assert market["error"] == "NEUTRAL_WITHOUT_AFFIRMATIVE_BOUNDED_BASIS"
    assert market["rejected_direction"] == "NEUTRAL"


def test_legitimate_neutral_hypothesis_and_separate_directions_retained():
    row = proposal()
    row.update(
        economic_direction="NEGATIVE", economic_basis="NEGATIVE_DOMINANT",
        economic_reason="Purchaser cost pressure may outweigh relief for exposed businesses.",
        market_direction="NEUTRAL", market_basis="BOUNDED_REACTION",
        market_reason="If the near-term cost relief offsets persistent cost pressure, "
                      "a small net repricing is plausible.",
    )
    economic, market, _ = bind(row)
    assert economic[0]["model_net_direction_unverified"] == "NEGATIVE"
    assert market[0]["direction"] == "NEUTRAL"
    assert market[0]["status"] == "PROPOSED"
    assert economic[0]["magnitude"] is None
    row["upside"] = None
    assert bind(row)[1][0]["error"] == "NEUTRAL_WITHOUT_AFFIRMATIVE_BOUNDED_BASIS"


def test_unknown_is_not_neutral_and_positive_not_forbidden():
    row = proposal()
    economic, market, _ = bind(row)
    assert economic[0]["model_net_direction_unverified"] == "UNKNOWN"
    assert market[0]["direction"] == "UP"
    assert market[0]["upside"]["fact"]["value"] == "0.1"
    assert market[0]["downside"]["fact"]["value"] == "14.7"
    row.update(market_direction="UNCERTAIN", market_basis="UNRESOLVED",
               market_reason="Competing channels cannot be ranked.")
    assert bind(row)[1][0]["status"] == "ABSTAINED"


def test_missing_duplicate_and_unbound_targets_remain_in_denominator():
    row = proposal()
    unknown = {**row, "instrument_id": "INVENTED"}
    economics, market, diagnostics = p2.bind_corrected_answer(
        {"candidates": [row, row, unknown]}, OPTIONS, FACTS,
    )
    assert len(economics) == len(market) == 2
    assert [m["status"] for m in market] == ["VALIDATION_FAILED", "NO_PREDICTION"]
    assert market[0]["error"] == "DUPLICATE_TARGET"
    assert diagnostics == [{"error": "UNBOUND_INSTRUMENT"}]
    assert all(m["direction"] == "UNCERTAIN" for m in market)


def test_currency_basis_claim_cannot_be_changed():
    row = proposal()
    row["upside"]["measurement_basis"] = "KRW"
    assert bind(row)[1][0]["error"] == "FACT_MEASUREMENT_BASIS_MISMATCH"


def test_candidate_single_call_uses_source_only_and_keeps_fixed_targets(monkeypatch):
    seen = []

    @contextmanager
    def capture(*_):
        yield [{"model_digest": "approved"}]

    monkeypatch.setattr(p2, "capture_inference", capture)
    monkeypatch.setattr(p2, "approved_digest", lambda _: "approved")

    class Adapter:
        def chat(self, payload):
            seen.append(payload)
            return {"done_reason": "stop", "message": {
                "content": json.dumps({"candidates": [proposal()]}),
            }}

    article = {
        "articleId": 123, "bodySha256": "a" * 64, "rawSha256": "a" * 64,
        "packet": {"title": "Output prices", "source": "bok_all",
                   "publishedAt": "2026-01-01T09:00:00+09:00",
                   "horizons": [1, 5], "window": "existing H1/H5",
                   "facts": [{**f, "futureReturn": 0.2} for f in FACTS],
                   "instruments": OPTIONS, "actualDirection": "DOWN"},
    }
    economic, market = p2.infer_corrected_instrument_pilot(
        Adapter(), "gemma4:e2b", article, "b" * 64,
    )
    assert len(seen) == market["inferenceAttempts"] == 1
    packet = json.loads(seen[0]["messages"][1]["content"])
    assert packet["facts"] == FACTS
    assert "actualDirection" not in packet
    assert len(economic["candidates"]) == len(market["forecasts"]) == 2
    assert market["forecasts"][1]["status"] == "NO_PREDICTION"
    assert market["identity"]["planSha256"] == "b" * 64


def test_incomplete_call_does_not_drop_targets(monkeypatch):
    @contextmanager
    def capture(*_):
        yield [{"model_digest": "approved"}]

    monkeypatch.setattr(p2, "capture_inference", capture)
    monkeypatch.setattr(p2, "approved_digest", lambda _: "approved")

    class Adapter:
        def chat(self, payload):
            return {"done_reason": "length"}

    article = {
        "articleId": 123, "bodySha256": "a" * 64, "rawSha256": "a" * 64,
        "packet": {"title": "Output prices", "source": "bok_all",
                   "publishedAt": "2026-01-01T09:00:00+09:00",
                   "horizons": [1, 5], "window": "existing H1/H5",
                   "facts": FACTS, "instruments": OPTIONS},
    }
    _, market = p2.infer_corrected_instrument_pilot(Adapter(), "gemma4:e2b", article, "b" * 64)
    assert market["status"] == "FAILED"
    assert len(market["forecasts"]) == 2
    assert all(row["error"] == "INCOMPLETE_INFERENCE" for row in market["forecasts"])


def test_source_packet_requires_fixed_targets_and_windows():
    packet = {"title": "Test", "source": "bok_all", "publishedAt": "date",
              "horizons": [1, 5], "window": "existing", "facts": FACTS,
              "instruments": OPTIONS}
    with pytest.raises(ValueError, match="Duplicate precommitted"):
        p2.source_packet({**packet, "instruments": [OPTIONS[0], OPTIONS[0]]})
    with pytest.raises(ValueError, match="preserve H1/H5"):
        p2.source_packet({**packet, "horizons": [1, 20]})



def test_paired_metadata_excludes_protected_and_actual_exposed_ids():
    split = {
        "schemaVersion": "news_holdout_plan_v1",
        "testSetReservedForFinalIndependentEvaluation": True,
        "stockPricesUsed": False, "humanGoldValuesExposed": False,
        "items": [
            {"articleId": 123, "split": "VALIDATION", "textSha256": "a" * 64,
             "firstObservedAt": "2026-01-01T09:00:00+09:00"},
            {"articleId": 456, "split": "TEST"},
            {"articleId": 789, "split": "TRAIN"},
        ],
    }
    exposure = {
        "schemaVersion": "p2-exposure-index-v1",
        "reviewedHistoricalExposureInventory": True, "reviewReference": "local review",
        "articleIds": [321], "storyGroupIds": [9],
        "bodySha256s": ["b" * 64], "canonicalUrls": ["https://example.com/a?utm_source=x"],
    }
    allowed, excluded, families, bodies, urls = p2.metadata_inputs(split, exposure)
    assert set(allowed) == {123}
    assert {5, 63, 100, 60155, 456, 789, 321} <= excluded
    assert families == {9}
    assert bodies == {"b" * 64}
    assert urls == {"https://example.com/a"}
    with pytest.raises(ValueError, match="Reviewed source-only"):
        p2.metadata_inputs(split, {**exposure, "reviewedHistoricalExposureInventory": False})


def test_metadata_expands_exposure_without_article_body():
    import sqlite3

    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE articles(id INTEGER,url TEXT);
        CREATE TABLE story_members(article_id INTEGER,story_id INTEGER);
        CREATE TABLE article_full_text(article_id INTEGER,body_sha256 TEXT);
        INSERT INTO articles VALUES (5,'https://example.com/a'),
            (21,'https://example.com/b'), (22,'https://example.com/c'),
            (23,'https://example.com/d');
        INSERT INTO story_members VALUES (5,8),(21,8),(22,9),(23,10);
        INSERT INTO article_full_text VALUES (5,'hash-a'),(21,'hash-b'),
            (22,'hash-b'),(23,'hash-c');
    """)
    ids = {5}
    families, bodies, urls = set(), set(), set()
    p2.metadata_groups(db, ids, families, bodies, urls)
    assert ids == {5, 21, 22}
    assert families == {8, 9}
    db.close()


def test_pair_padding_preserves_missing_baseline_target():
    article = {
        "articleId": 123, "bodySha256": "a" * 64, "rawSha256": "b" * 64,
        "packet": {"instruments": OPTIONS},
    }
    plan = {"recordSha256": "c" * 64, "modelDigest": "approved"}
    record = {
        "identity": p2.pair_identity(article, plan), "inferenceAttempts": 1,
        "inferenceProvenance": [{"model_digest": "approved"}],
        "forecasts": [{"instrument": OPTIONS[0], "direction": "DOWN"}],
    }
    completed = p2.complete_market_record(record, article, plan)
    assert len(record["forecasts"]) == 1
    assert len(completed["forecasts"]) == 2
    assert completed["forecasts"][1]["direction"] == "UNCERTAIN"
    assert completed["forecasts"][1]["status"] == "NO_PREDICTION"
    with pytest.raises(ValueError, match="provenance"):
        p2.complete_market_record({**record, "inferenceProvenance": []}, article, plan)


def paired_example(prediction, actual, symbol, horizon=1):
    return {
        "articleId": 123, "symbol": symbol, "market": "XKRX",
        "source": "bok_all", "timing": p2.TIMING, "horizon": horizon,
        "prediction": prediction, "status": "SCORED",
        "actualDirection": actual, "relativeActualDirection": actual,
        "entryDay": "2026-01-02", "exitDay": "2026-01-05",
    }


def test_pair_accuracy_gain_from_abstention_alone_is_not_success():
    baseline = [paired_example("NEUTRAL", "UP", "^KS11"),
                paired_example("DOWN", "DOWN", "^KQ11")]
    candidate = [{**baseline[0], "prediction": "UNCERTAIN"}, baseline[1]]
    report = p2.compare_rows(baseline, candidate)
    assert report["baseline"]["overall"]["absolute"]["accuracy"] == 0.5
    assert report["candidate"]["overall"]["absolute"]["accuracy"] == 1.0
    assert report["candidate"]["overall"]["decided"] == 1
    assert report["developmentImprovementGatePassed"] is False
    assert report["independentImprovementEstablished"] is False


def test_pair_correct_counts_and_coverage_improve_on_identical_rows():
    baseline = [paired_example("NEUTRAL", "UP", "^KS11"),
                paired_example("DOWN", "DOWN", "^KQ11")]
    candidate = [{**baseline[0], "prediction": "UP"}, baseline[1]]
    report = p2.compare_rows(baseline, candidate)
    assert report["candidate"]["overall"]["absolute"]["correct"] == 2
    assert report["candidate"]["overall"]["absolute"]["balancedAccuracySupportedClasses"] == 1.0
    assert report["pairedOutcomes"]["H1:absolute"]["candidateOnly"] == 1
    assert report["developmentImprovementGatePassed"] is True
    with pytest.raises(ValueError, match="outcome mismatch"):
        p2.compare_rows(baseline, [{**candidate[0], "actualDirection": "DOWN"}, candidate[1]])


def test_pair_evaluation_cannot_read_prices_before_both_arms(tmp_path, monkeypatch):
    from tris_market_event_intelligence import source_integrity_research_cli as integrity

    def forbidden(*args, **kwargs):
        pytest.fail("Price read before sealed paired forecasts")

    monkeypatch.setattr(integrity, "score_pilot", forbidden)
    plan = {
        "recordSha256": "a" * 64, "selected": [{"articleId": 123}],
    }
    monkeypatch.setattr(p2, "checked_plan", lambda _: plan)
    with pytest.raises(ValueError, match="Missing or symlink"):
        p2.evaluate_pair(tmp_path, tmp_path / "prices.csv")
