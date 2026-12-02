"""Failure learning must never condition source audit on realized prices."""
from datetime import UTC, datetime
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
    base = {"status": "REVIEWED", "articleId": 1, "bodySha256": "body", "publishedAt": identity["packet"]["publishedAt"], "issues": issues,
            "observations": [observation()], "hypotheses": [hypothesis()]}
    one = learning.learn_policy([base, base], "report", "cohort")
    assert one["status"] == "NO_SUPPORTED_CANDIDATE"
    second = {**base, "articleId": 2, "bodySha256": "other"}
    policy = learning.learn_policy([base, second], "report", "cohort")
    assert policy["candidates"][0]["action"] == "channel"
    with pytest.raises(ValueError, match="Exposed"):
        learning.candidate_guidance(policy, identity)
    new = {**identity, "articleId": 3, "bodySha256": "new",
           "packet": {**identity["packet"], "publishedAt": datetime(2025, 2, 1, tzinfo=UTC).isoformat()}}
    assert learning.candidate_guidance(policy, new) == learning.ACTIONS["channel"]


def test_review_separates_source_and_outcomes_and_reuses_checkpoints(tmp_path, monkeypatch):
    identity, feature = fixture()
    artifact = _sealed(tmp_path / "feature.json", {"identity": identity, "features": [feature]})
    case = {"identity": identity, "artifact": artifact, "observations": [observation()]}
    packet = learning.source_packet(identity, [feature])
    cid = next(k for k, v in learning.correction_options(packet).items()
               if v == ("I1", "channel", "DEMAND"))
    call = Mock(side_effect=[
        {"issues": [{"correction_id": cid, "evidence_id": "E1", "reason": "Demand is explicit."}]},
        {"hypotheses": [{"link_id": "L2", **{k: hypothesis()[k]
                        for k in ("hypothesis", "alternative", "falsification_test")}}]},
    ])
    monkeypatch.setattr(learning, "_ask", call)
    first = learning.review_case(Mock(), "gemma4:e2b", case, tmp_path)
    assert first["status"] == "REVIEWED"
    assert "observations" not in call.call_args_list[0].args[3]
    assert call.call_args_list[1].args[3]["observations"] == learning.compact_observations(case["observations"])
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


def test_candidate_hook_applies_only_sealed_static_guidance(tmp_path, monkeypatch):
    identity, feature = fixture()
    issues = learning.validate_issues({"issues": [issue()]}, learning.source_packet(identity, [feature]))
    base = {
        "status": "REVIEWED", "articleId": 1, "bodySha256": "body",
        "publishedAt": identity["packet"]["publishedAt"], "issues": issues,
        "observations": [observation(exitDay="2025-01-03")], "hypotheses": [hypothesis()],
    }
    policy = learning.learn_policy([base, {**base, "articleId": 2, "bodySha256": "other"}],
                                   "report", "cohort")
    path = tmp_path / "candidate-policy.json"
    sealed = _sealed(path, policy)
    new = {**identity, "articleId": 3, "bodySha256": "new",
           "packet": {**identity["packet"], "publishedAt": "2025-02-01T12:00:00+00:00"}}
    extract = Mock(return_value=[feature])
    monkeypatch.setattr(learning, "extract", extract)
    result = learning.extract_candidate(Mock(), "gemma4:e2b", new, path)
    assert result["candidatePolicySha256"] == sealed["recordSha256"]
    assert extract.call_args.kwargs["guidance"] == learning.ACTIONS["channel"]
    assert "stockReturn" not in extract.call_args.args[2]
    assert "previousFeatures" not in extract.call_args.args[2]
    early = {**new, "packet": {**new["packet"], "publishedAt": "2025-01-04T12:00:00+00:00"}}
    with pytest.raises(ValueError, match="matured"):
        learning.extract_candidate(Mock(), "gemma4:e2b", early, path)
    assert extract.call_count == 1


def test_observations_bind_prediction_to_exact_feature_and_market_outcome(tmp_path):
    identity, feature = fixture()
    artifact = _sealed(tmp_path / "feature.json", {"identity": identity, "features": [feature]})
    row = {
        **{k: feature[k] for k in learning.FIELDS},
        "forecastId": digest({"article": digest(identity), "index": 0}),
        "forecastSha256": artifact["recordSha256"],
        "articleId": identity["articleId"], "bodySha256": identity["bodySha256"],
        "publishedAt": identity["packet"]["publishedAt"],
        "horizonSessions": 1, "label": "actualDirection", "model": "NAIVE_BAYES",
        "market": "XNYS", "symbol": "AAA", "prediction": "UP", "actualDirection": "DOWN",
        "probabilities": {"UP": .6, "DOWN": .3, "NEUTRAL": .1},
        "stockReturn": -.02, "benchmarkReturn": -.01, "excessReturn": -.01,
        "entryDay": "2024-12-31", "exitDay": "2025-01-02",
    }
    rows = learning.bind_observations(identity, artifact, [row])
    assert rows[0]["actual"] == "DOWN"
    assert rows[0]["correct"] is False
    assert rows[0]["stockReturn"] == -.02
    with pytest.raises(ValueError, match="provenance"):
        learning.bind_observations(identity, artifact, [{**row, "forecastSha256": "wrong"}])
    with pytest.raises(ValueError, match="provenance"):
        learning.bind_observations(identity, artifact, [row, row])


def test_aliases_exclude_invalid_correction_triples():
    identity, feature = fixture()
    packet = learning.source_packet(identity, [feature])
    _, props, options = learning.source_alias_request(packet)
    assert ("I1", "channel", "SUPPLY") not in options.values()
    assert ("I1", "channel", "UP") not in options.values()
    assert ("I1", "TARGET_ADD", "") not in options.values()
    assert ("I2", "TARGET_ADD", "") in options.values()
    assert all(v[1] == "TARGET_ADD" for v in options.values() if v[0] == "I2")
    for key in options:
        result = learning.decode_source_aliases(
            {"issues": [{"correction_id": key, "evidence_id": "E1", "reason": "Review."}]},
            packet, props, options,
        )
        assert (result[0]["instrument_id"], result[0]["field"], result[0]["proposed_value"]) == options[key]


def test_alias_links_only_wrong_observations_and_same_instrument():
    identity, feature = fixture()
    packet = learning.source_packet(identity, [feature])
    issues = learning.validate_issues({"issues": [issue()]}, packet)
    obs = [observation(), observation(observationId="O2", instrumentId="I2"),
           observation(observationId="O3", correct=True)]
    _, props, options = learning.reflection_alias_request(packet, obs, issues)
    assert set(options.values()) == {("O1", "NONE"), ("O1", "I1"), ("O2", "NONE")}
    answer = {"hypotheses": [{"link_id": "L2", **{k: hypothesis()[k]
                               for k in ("hypothesis", "alternative", "falsification_test")}}]}
    assert learning.decode_reflection_aliases(answer, obs, issues, props, options)[0]["issue_id"] == "I1"


def test_completed_invalid_alias_gets_one_repair_but_unknown_outcome_escapes(monkeypatch):
    call = Mock(side_effect=[{"bad": True}, {"issues": []}])
    monkeypatch.setattr(learning, "_ask", call)

    def decode(answer):
        return learning.objects(answer, "issues", {})

    result, error, errors = learning.ask_review(Mock(), "gemma4:e2b", "review", {},
                                               "issues", {}, decode)
    assert result == [] and error is None and errors == ["INVALID_ENVELOPE"]
    assert call.call_count == 2
    assert call.call_args_list[1].args[3]["previousValidationError"] == "INVALID_ENVELOPE"
    call = Mock(side_effect=LocalInferenceFailure("TIMEOUT", uncertain=True))
    monkeypatch.setattr(learning, "_ask", call)
    with pytest.raises(LocalInferenceFailure):
        learning.ask_review(Mock(), "gemma4:e2b", "review", {}, "issues", {}, decode)
    assert call.call_count == 1


@pytest.mark.parametrize("source_error,reflection_error,expected", [
    (None, None, (True, True)),
    (None, "INVALID_ISSUE_LINK", (True, False)),
    ("INVALID_PROPOSED_CORRECTION", "INVALID_PROPOSED_CORRECTION", (False, False)),
])
def test_recovery_reuses_only_verified_successful_stages(tmp_path, source_error, reflection_error, expected):
    identity, feature = fixture()
    artifact = _sealed(tmp_path / "feature.json", {"identity": identity, "features": [feature]})
    obs = [observation()]
    case = {"identity": identity, "artifact": artifact, "observations": obs}
    key = digest(identity)
    binding = digest({"identity": identity, "feature": artifact["recordSha256"],
                      "model": "gemma4:e2b", "policy": learning.POLICY})
    packet = learning.source_packet(identity, [feature])
    issues = [] if source_error else learning.validate_issues({"issues": [issue()]}, packet)
    source = _sealed(tmp_path / (key + ".source-review.json"), {
        "binding": binding, "issues": issues, "error": source_error, "priceOutcomesProvided": False,
    })
    review = _sealed(tmp_path / (key + ".failure-review.json"), {
        "binding": digest([binding, source["recordSha256"], obs]),
        "sourceReviewSha256": source["recordSha256"], "observations": obs, "issues": issues,
        "articleId": identity["articleId"], "bodySha256": identity["bodySha256"],
        "featureSha256": artifact["recordSha256"], "error": reflection_error,
        "status": "REVIEW_FAILED" if reflection_error else "REVIEWED",
        "hypotheses": [] if reflection_error else [hypothesis()],
    })
    reused = learning.reusable_reviews(tmp_path, case, "gemma4:e2b", {1: review})
    assert tuple(x is not None for x in reused) == expected
    with pytest.raises(ValueError, match="binding"):
        learning.reusable_reviews(tmp_path, case, "gemma4:e2b", {1: {**review, "issues": []}} if issues
                                  else {1: {**review, "articleId": 99}})


def test_partial_or_legacy_candidate_policy_cannot_drive_extraction():
    identity, feature = fixture()
    issues = learning.validate_issues({"issues": [issue()]}, learning.source_packet(identity, [feature]))
    base = {"status": "REVIEWED", "articleId": 1, "bodySha256": "body",
            "publishedAt": identity["packet"]["publishedAt"], "issues": issues,
            "observations": [observation()], "hypotheses": [hypothesis()]}
    second = {**base, "articleId": 2, "bodySha256": "other"}
    failed = {**base, "articleId": 3, "bodySha256": "failed", "status": "REVIEW_FAILED"}
    policy = learning.learn_policy([base, second, failed], "report", "cohort")
    assert policy["candidates"]
    assert policy["status"] == "PARTIAL_REVIEW_ONLY"
    new = {**identity, "articleId": 4, "bodySha256": "new",
           "packet": {**identity["packet"], "publishedAt": "2025-02-01T12:00:00+00:00"}}
    with pytest.raises(ValueError, match="Research-only"):
        learning.candidate_guidance(policy, new)
    legacy = {k: v for k, v in policy.items() if k != "reviewCoverage"}
    legacy["status"] = "CANDIDATE_ONLY"
    with pytest.raises(ValueError, match="Research-only"):
        learning.candidate_guidance(legacy, new)
