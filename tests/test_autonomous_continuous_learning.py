from pathlib import Path

import pytest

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
