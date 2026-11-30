"""Failure learning must never condition source audit on realized prices."""
from unittest.mock import Mock

import pytest

from tris_market_event_intelligence import hybrid_feature_failure_learning_cli as learning
from tris_market_event_intelligence.experience_memory import digest
from tris_market_event_intelligence.historical_experience_abc_v2_cli import _sealed
from tris_market_event_intelligence.local_ai_adapter import LocalInferenceFailure


def fixture():
    instruments = [{"id": "I1", "market": "XNYS", "symbol": "AAA"},
                   {"id": "I2", "market": "XNYS", "symbol": "BBB"}]
    identity = {
        "articleId": 1, "bodySha256": "body", "packet": {
            "title": "Demand rises", "publishedAt": "2025-01-01T12:00:00+00:00",
            "instruments": instruments, "sourcePassages": [{"id": "E1", "text": "Demand rises"}],
            "actualDirection": "DOWN", "stockReturn": -0.3,
        },
    }
    feature = {
        "instrument": instruments[0], "evidenceQuote": "Demand rises",
        "event": "GROWTH", "channel": "SUPPLY", "change": "INCREASE",
        "surprise": "UNKNOWN", "economicPressure": "POSITIVE",
    }
    return identity, feature


def issue(**kwargs):
    return {"instrument_id": "I1", "field": "channel", "proposed_value": "DEMAND",
            "evidence_id": "E1", "reason": "Demand is explicit.", **kwargs}


def observation(**kwargs):
    return {"observationId": "O1", "instrumentId": "I1", "model": "NAIVE_BAYES",
            "correct": False, **kwargs}


def hypothesis(**kwargs):
    return {"observation_id": "O1", "issue_id": "I1", "hypothesis": "Channel may be wrong.",
            "alternative": "Other market movement.", "falsification_test": "Compare fresh cases.",
            **kwargs}


def test_source_packet_is_outcome_free_and_corrections_are_grounded():
    identity, feature = fixture()
    packet = learning.source_packet(identity, [feature])
    assert "stockReturn" not in packet and "actualDirection" not in packet
    issues = learning.validate_issues({"issues": [issue()]}, packet)
    assert issues[0]["evidenceQuote"] == "Demand rises"
    for invalid in (issue(evidence_id="fake"), issue(proposed_value="SUPPLY"),
                    issue(instrument_id="I2"), issue(field="TARGET_ADD", proposed_value="")):
        with pytest.raises(learning.ReviewError):
            learning.validate_issues({"issues": [invalid]}, packet)
    assert learning.validate_issues({"issues": [
        issue(instrument_id="I2", field="TARGET_ADD", proposed_value=""),
    ]}, packet)


def test_reflection_cannot_cite_correct_or_other_instrument_prediction():
    identity, feature = fixture()
    issues = learning.validate_issues({"issues": [issue()]}, learning.source_packet(identity, [feature]))
    assert learning.validate_hypotheses({"hypotheses": [hypothesis()]}, [observation()], issues)
    for obs in (observation(correct=True), observation(instrumentId="I2")):
        with pytest.raises(learning.ReviewError):
            learning.validate_hypotheses({"hypotheses": [hypothesis()]}, [obs], issues)


def test_candidate_requires_distinct_support_and_blocks_exposed_articles():
    identity, feature = fixture()
    issues = learning.validate_issues({"issues": [issue()]}, learning.source_packet(identity, [feature]))
    base = {"status": "REVIEWED", "articleId": 1, "bodySha256": "body", "issues": issues,
            "observations": [observation()], "hypotheses": [hypothesis()]}
    one = learning.learn_policy([base, base], "report", "cohort")
    assert one["status"] == "NO_SUPPORTED_CANDIDATE"
    second = {**base, "articleId": 2, "bodySha256": "other"}
    policy = learning.learn_policy([base, second], "report", "cohort")
    assert policy["candidates"][0]["action"] == "channel"
    with pytest.raises(ValueError, match="Exposed"):
        learning.candidate_guidance(policy, identity)
    new = {**identity, "articleId": 3, "bodySha256": "new"}
    assert learning.candidate_guidance(policy, new) == learning.ACTIONS["channel"]


def test_review_separates_source_and_outcomes_and_reuses_checkpoints(tmp_path, monkeypatch):
    identity, feature = fixture()
    artifact = _sealed(tmp_path / "feature.json", {"identity": identity, "features": [feature]})
    case = {"identity": identity, "artifact": artifact, "observations": [observation()]}
    call = Mock(side_effect=[{"issues": [issue()]}, {"hypotheses": [hypothesis()]}])
    monkeypatch.setattr(learning, "_ask", call)
    first = learning.review_case(Mock(), "gemma4:e2b", case, tmp_path)
    assert first["status"] == "REVIEWED"
    assert "observations" not in call.call_args_list[0].args[3]
    assert call.call_args_list[1].args[3]["observations"] == case["observations"]
    assert learning.review_case(Mock(), "gemma4:e2b", case, tmp_path) == first
    assert call.call_count == 2


def test_uncertain_dispatch_is_not_recorded_as_semantic_failure(tmp_path, monkeypatch):
    identity, feature = fixture()
    artifact = _sealed(tmp_path / "feature.json", {"identity": identity, "features": [feature]})
    case = {"identity": identity, "artifact": artifact, "observations": [observation()]}
    call = Mock(side_effect=LocalInferenceFailure("LOCAL_AI_EXECUTION_TIMEOUT", uncertain=True))
    monkeypatch.setattr(learning, "_ask", call)
    with pytest.raises(LocalInferenceFailure):
        learning.review_case(Mock(), "gemma4:e2b", case, tmp_path)
    assert not (tmp_path / (digest(identity) + ".source-review.json")).exists()
