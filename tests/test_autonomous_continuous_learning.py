import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

import pytest

from tris_market_event_intelligence import autonomous_continuous_learning_cli as engine
from tris_market_event_intelligence.autonomous_continuous_learning_cli import (
    candidate_predictions,
    candidate_score,
    evidence_options,
    seal,
)


def test_immutable_checkpoint(tmp_path: Path):
    path = tmp_path / "record.json"
    assert seal(path, {"value": 1}) == seal(path, {"value": 1})
    with pytest.raises(ValueError, match="Immutable"):
        seal(path, {"value": 2})


def test_evidence_requires_distinct_articles_and_positive_gain():
    row = {"articleId": 1, "fromChannel": "OTHER", "toChannel": "DEMAND",
           "aCorrect": False, "bCorrect": True}
    assert evidence_options([row, row]) == {}
    other = {**row, "articleId": 2}
    assert evidence_options([row, other])["OTHER->DEMAND"]["netCorrectGain"] == 2
    assert evidence_options([row, {**other, "aCorrect": True, "bCorrect": False}]) == {}


def test_candidate_frozen_projection():
    pair = {
        "instrument": {"symbol": "X", "market": "US"},
        "AFeatures": {"channel": "OTHER"}, "BFeatures": {"channel": "DEMAND"},
        "predictions": [{"horizonSessions": 1, "label": "actualDirection",
                         "model": "LOGISTIC_REGRESSION", "A": {"prediction": "DOWN"},
                         "B": {"prediction": "UP"}}],
    }
    forecast = {"articles": [{"articleId": 1, "forecasts": [pair]}]}
    selected = candidate_predictions(forecast, {"transition": "OTHER->DEMAND"})
    assert selected[0]["prediction"] == {"prediction": "UP"}
    assert selected[0]["selectedArm"] == "B"
    baseline = candidate_predictions(forecast, {"transition": "RISK->DEMAND"})
    assert baseline[0]["selectedArm"] == "A"


def test_candidate_rejects_unbound_rows():
    with pytest.raises(ValueError, match="pair mismatch"):
        candidate_score({"predictions": []}, {"rows": [{
            "articleId": 1, "symbol": "X", "market": "US", "horizonSessions": 1,
            "label": "actualDirection", "model": "LOGISTIC_REGRESSION",
        }]})


def test_immature_seed_never_fetches_prices(tmp_path, monkeypatch):
    run = tmp_path / "seed"
    state = tmp_path / "engine"
    forecast = {"sealedAt": datetime.now(UTC).isoformat(), "recordSha256": "seed"}
    monkeypatch.setattr(engine, "verify_run", Mock(return_value=({}, forecast)))
    collect = Mock(side_effect=AssertionError("Prices must not be fetched"))
    monkeypatch.setattr(engine, "run_module", collect)
    assert engine.evaluate(tmp_path, state, [run]) == [
        {"run": "seed", "status": "WAITING_FOR_FORWARD_SESSIONS"},
    ]
    collect.assert_not_called()


def test_existing_experience_not_rescored(tmp_path, monkeypatch):
    run = tmp_path / "seed"
    state = tmp_path / "engine"
    forecast = {"sealedAt": "2025-01-01T00:00:00+00:00", "recordSha256": "seed"}
    monkeypatch.setattr(engine, "verify_run", Mock(return_value=({}, forecast)))
    engine.seal(engine.memory_path(state, forecast), {
        "forecastSha256": "seed", "rows": [{"articleId": 1}],
    })
    collect = Mock(side_effect=AssertionError("Completed experience must be reused"))
    monkeypatch.setattr(engine, "run_module", collect)
    assert engine.evaluate(tmp_path, state, [run])[0]["status"] == "EXPERIENCE_REUSED"
    collect.assert_not_called()


def test_candidate_cannot_postdate_selection(tmp_path):
    hypothesis = {"status": "RESEARCH_HYPOTHESIS", "createdAt": "2025-01-02T00:00:00+00:00"}
    with pytest.raises(ValueError, match="postdates"):
        engine.finish_candidate(
            tmp_path, {"selectedAt": "2025-01-01T00:00:00+00:00"}, {},
            {"hypothesis": hypothesis},
        )



def test_collect_isolates_economic_lock_and_ignores_stale_report(tmp_path, monkeypatch):
    state = tmp_path / "engine"
    out = state / "collection"
    out.mkdir(parents=True)
    (out / "economic-latest.json").write_text(
        json.dumps({"job": "economic", "status": "OK"}), encoding="utf-8",
    )
    calls = []

    def run(module, args, timeout):
        assert module == "unified_collection_cli"
        assert args.count("--job") == 1
        job = args[args.index("--job") + 1]
        calls.append(job)
        if job == "economic":
            return {"exitCode": 2, "stderrTail": "Collection job already running: economic\\n"}
        (out / (job + "-latest.json")).write_text(
            json.dumps({"job": job, "status": "OK"}), encoding="utf-8",
        )
        return {"exitCode": 0, "stderrTail": ""}

    monkeypatch.setattr(engine, "run_module", run)
    result = engine.collect(tmp_path, state, tmp_path / "economic.sqlite3")
    assert calls == ["news", "sec", "economic"]
    assert result["status"] == "PARTIAL"
    assert result["jobs"] == {"news": "OK", "sec": "OK", "economic": "DEFERRED_LOCK_BUSY"}
    assert result["jobResults"]["economic"]["exitCode"] == 2


def test_collect_busy_first_job_does_not_block_following_jobs(tmp_path, monkeypatch):
    state = tmp_path / "engine"
    out = state / "collection"
    out.mkdir(parents=True)
    calls = []

    def run(module, args, timeout):
        job = args[args.index("--job") + 1]
        calls.append(job)
        if job == "news":
            return {"exitCode": 2, "stderrTail": "Collection job already running: news\n"}
        if job == "sec":
            raise subprocess.TimeoutExpired(module, timeout)
        (out / "economic-latest.json").write_text(
            json.dumps({"job": "economic", "status": "OK"}), encoding="utf-8",
        )
        return {"exitCode": 0, "stderrTail": ""}

    monkeypatch.setattr(engine, "run_module", run)
    result = engine.collect(tmp_path, state, tmp_path / "economic.sqlite3")
    assert calls == ["news", "sec", "economic"]
    assert result["jobs"] == {"news": "DEFERRED_LOCK_BUSY", "sec": "FAILED", "economic": "OK"}
    assert result["jobResults"]["sec"]["error"] == "TimeoutExpired"


def test_collect_distinguishes_other_exit_two_and_all_busy(tmp_path, monkeypatch):
    mock = Mock(return_value={"exitCode": 2, "stderrTail": "Invalid database path"})
    monkeypatch.setattr(engine, "run_module", mock)
    result = engine.collect(tmp_path, tmp_path / "engine", tmp_path / "economic.sqlite3")
    assert set(result["jobs"].values()) == {"FAILED"}

    def busy(module, args, timeout):
        return {"exitCode": 2, "stderrTail": "Collection job already running: " + args[-1]}

    monkeypatch.setattr(engine, "run_module", busy)
    result = engine.collect(tmp_path, tmp_path / "engine", tmp_path / "economic.sqlite3")
    assert result["status"] == "DEFERRED"
    assert set(result["jobs"].values()) == {"DEFERRED_LOCK_BUSY"}
