"""Matched A/B research must preserve identity, labels and training populations."""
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
