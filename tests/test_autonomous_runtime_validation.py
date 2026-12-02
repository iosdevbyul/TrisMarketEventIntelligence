from copy import deepcopy

import pytest

from tris_market_event_intelligence.autonomous_continuous_learning_cli import seal
from tris_market_event_intelligence.autonomous_runtime_validation import compare, snapshot
from tris_market_event_intelligence.experience_memory import digest


def seed(root):
    state = root / "autonomous-continuous-learning-v1"
    run = root / "prospective-channel-validation-v1"
    seal(state / "config.json", {"seedSha256": "fixture"})
    identity = {"articleId": 1, "bodySha256": "body"}
    plan = seal(run / "cohort.json", {"identities": [identity]})
    feature = seal(run / (digest(identity) + ".channel-features.json"), {
        "identity": identity, "baselineProvenance": [{"request_id": "r1"}],
        "channelProvenance": [{"request_id": "r2"}],
    })
    forecast = seal(run / "forecast.json", {
        "cohortSha256": plan["recordSha256"], "evaluationPricesRead": False,
        "promotionAllowed": False, "computeReservationId": "lease",
        "sealedAt": "2026-01-01T00:00:00+00:00",
        "articles": [{"articleId": 1, "featureRecordSha256": feature["recordSha256"],
                      "forecasts": [{}]}],
    })
    return state, run, forecast


def result():
    return {
        "forecast": {"status": "NO_RECENT_ELIGIBLE_ARTICLES"},
        "collection": {"jobs": {"news": "DEFERRED_LOCK_BUSY"}},
        "evaluation": [], "promotionAllowed": False, "continuousServiceActivated": False,
    }


def test_idle_cycle_preserves_seed_and_does_not_count_old_requests(tmp_path):
    state, _, _ = seed(tmp_path)
    before = snapshot(tmp_path, state)
    after = snapshot(tmp_path, state)
    report = compare(before, after, result())
    assert report["status"] == "RUNTIME_CHECKS_PASSED"
    assert report["newSealedInferenceRequests"] == 0
    assert report["preservedFeatureCheckpoints"] == 1
    assert report["totalForecastArticles"] == 1
    assert report["pendingForecastCohorts"] == 1


def test_changed_artifact_is_failure(tmp_path):
    state, _, _ = seed(tmp_path)
    before = snapshot(tmp_path, state)
    after = deepcopy(before)
    after["artifacts"][next(iter(after["artifacts"]))] = "changed"
    report = compare(before, after, result())
    assert report["status"] == "RUNTIME_CHECKS_FAILED"
    assert "EXISTING_ARTIFACT_CHANGED" in report["issues"]


def test_duplicate_article_in_new_cohort(tmp_path):
    state, _, _ = seed(tmp_path)
    before = snapshot(tmp_path, state)
    batch = state / "batches" / "batch-00000001"
    seal(batch / "batch.json", {})
    seal(batch / "cohort.json", {"identities": [{"articleId": 1, "bodySha256": "different"}]})
    report = compare(before, snapshot(tmp_path, state), result())
    assert "DUPLICATE_COHORT_IDENTITY" in report["issues"]


def test_experience_requires_actual_linked_evaluation(tmp_path):
    state, _, forecast = seed(tmp_path)
    sha = forecast["recordSha256"]
    seal(state / "experiences" / (sha + ".json"), {
        "forecastSha256": sha, "evaluationSha256": "absent",
        "rows": [], "promotionAllowed": False,
    })
    with pytest.raises(ValueError, match="Experience evaluation mismatch"):
        snapshot(tmp_path, state)


def test_new_requests_are_delta_not_log_count(tmp_path):
    state, _, _ = seed(tmp_path)
    before = snapshot(tmp_path, state)
    after = deepcopy(before)
    after["requestIds"]["r3"] = {"inferenceMs": 123}
    report = compare(before, after, result())
    assert report["newSealedInferenceRequests"] == 1
    assert report["newInferenceEvidence"] == {"r3": {"inferenceMs": 123}}
