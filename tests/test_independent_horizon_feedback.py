from datetime import UTC, date, datetime
from unittest.mock import Mock

import pytest

from tris_market_event_intelligence import autonomous_continuous_learning_cli as engine
from tris_market_event_intelligence import prospective_channel_validation_cli as forward


def test_missing_price_retry_does_not_change_legacy_or_window():
    inst = {"symbol": "ABC", "benchmark": "SPY", "market": "XNYS"}
    sealed = datetime(2025, 1, 3, 15, tzinfo=UTC)
    entry, exit_day = date(2025, 1, 6), date(2025, 1, 7)
    series = {"SPY": {entry: 100, exit_day: 101}, "ABC": {exit_day: 110}}
    assert forward.outcome(inst, sealed, 1, series, date(2025, 1, 9))["status"] == "UNAVAILABLE_WINDOW"
    pending = forward.outcome(inst, sealed, 1, series, date(2025, 1, 9), retry_missing=True)
    assert pending["status"] == "PENDING"
    assert pending["actualDirection"] is None
    series["ABC"][entry] = 100
    scored = forward.outcome(inst, sealed, 1, series, date(2025, 1, 9), retry_missing=True)
    assert scored["stockReturn"] == pytest.approx(.1)
    assert scored["entryDay"] == "2025-01-06"
    assert forward.outcome(inst, sealed, 5, series, date(2025, 1, 9), retry_missing=True)["status"] == "PENDING"


def test_retry_expiry_is_unscored():
    inst = {"symbol": "ABC", "benchmark": "SPY", "market": "XNYS"}
    result = forward.outcome(inst, datetime(2025, 1, 3, tzinfo=UTC), 1, {},
                             date(2025, 2, 10), retry_missing=True)
    assert result["status"] == "UNAVAILABLE_WINDOW"
    assert result["actualDirection"] is None


def test_first_observed_horizon_feedback_is_preserved(tmp_path, monkeypatch):
    forecast = {"recordSha256": "forecast"}
    report = {"recordSha256": "eval1", "forecastSha256": "forecast",
              "evaluationPolicy": "retryable-market-feedback-v2"}
    row = {"articleId": 1, "symbol": "ABC", "market": "XNYS", "aCorrect": True}
    mock = Mock(side_effect=lambda f, r, h: [row] if h == 1 else [])
    monkeypatch.setattr(engine, "experience", mock)
    first = engine.save_feedback(tmp_path, forecast, report)
    assert first["1"]["newRows"] == 1 and first["5"]["newRows"] == 0
    mock.side_effect = lambda f, r, h: [{**row, "aCorrect": False}]
    second = engine.save_feedback(tmp_path, forecast, {**report, "recordSha256": "eval2"})
    assert second["1"]["revisedObservedRows"] == 1 and second["5"]["newRows"] == 1
    memories = engine.feedback_memories(tmp_path)
    assert len(memories) == 1 and memories[0]["rows"] == [row]
    assert memories[0]["evaluationSha256"] == "eval1"


def test_failed_price_attempt_is_not_replayed_same_hour(tmp_path, monkeypatch):
    mock = Mock(return_value={"exitCode": 2, "stderrTail": "provider failure"})
    monkeypatch.setattr(engine, "run_module", mock)
    today = datetime.now(UTC).date()
    for _ in range(2):
        path, result = engine.feedback_prices(tmp_path, tmp_path / "state", date(2025, 1, 1), today)
        assert path is None and result["status"] == "PRICE_COLLECTION_RETRY_PENDING"
    mock.assert_called_once()


def test_feedback_report_names_preserve_legacy(tmp_path):
    assert forward.evaluation_path(tmp_path, "p", "m", feedback_v2=True) != (
        forward.evaluation_path(tmp_path, "p", "m", feedback_v2=False)
    )
