"""Forward research isolates channel and uses only post-seal price windows."""
from datetime import UTC, date, datetime
from unittest.mock import Mock

import pytest

from tris_market_event_intelligence import prospective_channel_validation_cli as forward
from tris_market_event_intelligence.hybrid_direction_model import FIELDS


def fixture():
    inst = {"id": "M1", "symbol": "ABC", "market": "XNYS", "benchmark": "SPY",
            "mappingKind": "DIRECT_EQUITY"}
    identity = {"articleId": 1, "bodySha256": "body", "detectedAt": "2025-01-03T10:00:00+00:00",
                "packet": {"publishedAt": "2025-01-03T09:00:00+00:00",
                           "sourcePassages": [{"id": "E1", "text": "Evidence."}],
                           "instruments": [inst]}}
    features = {**{k: v[0] for k, v in FIELDS.items()}, "instrument": inst,
                "evidenceQuote": "Evidence."}
    return identity, features


@pytest.mark.parametrize("answer", [
    {"changesByInstrument": {"M2": {"channel": "DEMAND", "evidence_id": "E1"}}},
    {"changesByInstrument": {"M1": {"channel": "DEMAND", "evidence_id": "BAD"}}},
    {"changesByInstrument": {"M1": {"channel": "DEMAND", "evidence_id": "E1", "event": "GROWTH"}}},
    {"changesByInstrument": {"M1": {"channel": "DISCOUNT_RATE", "evidence_id": "E1"}}},
])
def test_only_valid_channel_changes(answer):
    identity, features = fixture()
    with pytest.raises(forward.FeatureValidationError):
        forward.validate_changes(answer, [features], identity["packet"])


def test_bounded_repair_and_fallback(monkeypatch):
    identity, features = fixture()
    ask = Mock(side_effect=[{"bad": True}, {"changesByInstrument": {
        "M1": {"channel": "DEMAND", "evidence_id": "E1"},
    }}])
    monkeypatch.setattr(forward, "_ask", ask)
    changes, errors = forward.revise(Mock(), "gemma4:e2b", identity["packet"], [features])
    assert changes["M1"]["channel"] == "DEMAND" and len(errors) == 1
    assert "previousValidationError" in ask.call_args.args[3]
    ask.side_effect = [{"bad": True}, {"bad": True}]
    changes, errors = forward.revise(Mock(), "gemma4:e2b", identity["packet"], [features])
    assert not changes and len(errors) == 2


def test_price_window_excludes_every_preseal_and_same_day_close():
    identity, features = fixture()
    seal = datetime(2025, 1, 3, 15, tzinfo=UTC)
    days = [date(2025, 1, d) for d in (2, 3, 6, 7, 8, 9, 10, 13)]
    series = {"ABC": dict(zip(days, (1, 1000, 100, 110, 110, 110, 110, 120), strict=True)),
              "SPY": dict.fromkeys(days, 100)}
    inst = features["instrument"]
    first = forward.outcome(inst, seal, 1, series, date(2025, 1, 9))
    assert first["entryDay"] == "2025-01-06" and first["exitDay"] == "2025-01-07"
    assert first["stockReturn"] == pytest.approx(.1)
    assert forward.outcome(inst, seal, 5, series, date(2025, 1, 14))["status"] == "PENDING"
    fifth = forward.outcome(inst, seal, 5, series, date(2025, 1, 15))
    assert fifth["stockReturn"] == pytest.approx(.2)
    del series["ABC"][date(2025, 1, 6)]
    assert forward.outcome(inst, seal, 1, series, date(2025, 1, 9))["status"] == "UNAVAILABLE_WINDOW"
    assert identity["articleId"] == 1


def test_real_fixed_models_forecast_without_outcomes_and_score():
    identity, features = fixture()
    train = []
    for i in range(20):
        for h in (1, 5):
            direction = "UP" if i % 2 else "DOWN"
            train.append({
                **{k: features[k] for k in FIELDS}, "channel": "DEMAND" if i % 2 else "DISCOUNT_RATE",
                "articleId": i + 10, "bodySha256": str(i), "market": "XNYS",
                "mappingKind": "DIRECT_EQUITY", "publishedAt": "2024-12-01T00:00:00+00:00",
                "exitDay": "2024-12-10", "horizonSessions": h,
                "actualDirection": direction, "relativeActualDirection": direction,
            })
    record = {"identity": identity, "baseline": [features], "recordSha256": "features",
              "baselineStatus": "COMPLETE", "channelStatus": "COMPLETE",
              "changes": {"M1": {"channel": "DEMAND", "evidence_id": "E1"}}}
    articles = forward.predict_batch(train, [record])
    forecast = articles[0]["forecasts"][0]
    assert all(forecast["AFeatures"][k] == forecast["BFeatures"][k] for k in FIELDS if k != "channel")
    assert len(forecast["predictions"]) == 12
    assert "actualDirection" not in forecast["predictions"][0]
    sealed = {"sealedAt": "2025-01-03T15:00:00+00:00", "articles": articles}
    days = [date(2025, 1, d) for d in (6, 7, 8, 9, 10, 13)]
    series = {"ABC": dict(zip(days, (100, 110, 111, 112, 113, 114), strict=True)),
              "SPY": dict.fromkeys(days, 100)}
    score = forward.score_forecasts({"identities": [identity]}, sealed, series, date(2025, 1, 15))
    primary = score["metrics"][forward.PRIMARY]
    assert primary["matchedCount"] == 1
    assert primary["A"]["correct"] == 0 and primary["B"]["correct"] == 1
    forecast["BFeatures"]["event"] = "GROWTH"
    with pytest.raises(ValueError, match="Non-channel"):
        forward.score_forecasts({"identities": [identity]}, sealed, series, date(2025, 1, 15))


def test_fallback_counts_as_unchanged_not_dropped():
    identity, features = fixture()
    record = {"identity": identity, "baseline": [features], "recordSha256": "features",
              "baselineStatus": "COMPLETE", "channelStatus": "FALLBACK_A", "changes": {}}
    articles = forward.predict_batch([], [record])
    forecast = articles[0]["forecasts"][0]
    assert forecast["AFeatures"] == forecast["BFeatures"]
    assert all(p["A"] == p["B"] for p in forecast["predictions"])
