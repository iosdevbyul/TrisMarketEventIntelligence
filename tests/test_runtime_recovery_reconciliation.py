from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from tris_market_event_intelligence import prospective_channel_validation_cli as forward
from tris_market_event_intelligence.resource_reconciliation_cli import reconcile
from tris_market_event_intelligence.local_ai_adapter import CLIENT_ID


def test_baseline_pause_resumes_without_reextracting(tmp_path, monkeypatch):
    now = datetime.now(UTC).isoformat()
    identity = {"articleId": 1, "packet": {"publishedAt": now}}
    path = tmp_path / "test.channel-features.json"
    extract = Mock(return_value=[{"instrument": {"id": "X"}}])
    revise = Mock(return_value=({}, []))
    monkeypatch.setattr(forward, "extract", extract)
    monkeypatch.setattr(forward, "revise", revise)
    monkeypatch.setattr(forward, "verify_provenance", Mock())
    with pytest.raises(forward.BaselineCheckpointPause):
        forward.features_for_article(Mock(), "gemma4:e2b", identity, path, "cohort",
                                     pause_after_baseline=True)
    assert not path.exists()
    assert (tmp_path / "test.baseline-stage.json").exists()
    revise.assert_not_called()
    result = forward.features_for_article(Mock(), "gemma4:e2b", identity, path, "cohort")
    assert result["baselineStatus"] == "COMPLETE"
    extract.assert_called_once()
    revise.assert_called_once()


def test_reconciliation_requires_explicit_terminal_release():
    inventory = {"requestIds": {"i": {}}, "reservations": ["c"], "issues": []}
    status = {"live": [], "halted": False, "journal_error": False}
    inference = {"client": CLIENT_ID, "kind": "inference", "state": "completed",
                 "finished": 1, "error": None}
    compute = {**inference, "kind": "external_compute",
               "workload": "prospective-channel-forecast"}
    assert reconcile(inventory, {"i": inference}, status)["computeReleased"] == 0
    good = reconcile(inventory, {"i": inference, "c": compute}, status)
    assert good["status"] == "RESOURCE_RECONCILIATION_PASSED"
    assert good["computeReleased"] == 1
    live = reconcile(inventory, {"i": inference, "c": compute},
                     {**status, "live": [{"request_id": "c"}]})
    assert live["unresolved"]["c"]["status"] == "STILL_LIVE"
    bad = reconcile(inventory, {"i": inference, "c": {**compute, "state": "failed"}}, status)
    assert bad["computeReleased"] == 0
    assert bad["status"] == "RESOURCE_RECONCILIATION_INCOMPLETE"
