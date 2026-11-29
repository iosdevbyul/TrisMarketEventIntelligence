"""Feature reference validation and bounded repair of completed responses."""
from unittest.mock import Mock

import pytest

from tris_market_event_intelligence import hybrid_market_research_cli as hybrid
from tris_market_event_intelligence.local_ai_adapter import LocalInferenceFailure


def packet():
    return {
        "instruments": [{"id": "I1", "symbol": "ABC"}, {"id": "I2", "symbol": "DEF"}],
        "sourcePassages": [{"id": "E1", "text": "Source evidence."}],
    }


def feature(**changes):
    return {
        "instrument_id": "I1", "evidence_id": "E1", "event": "EARNINGS",
        "channel": "CASH_FLOW", "change": "INCREASE", "surprise": "UNKNOWN",
        "economicPressure": "POSITIVE", **changes,
    }


@pytest.mark.parametrize(("rows", "code"), [
    ([feature(instrument_id="missing")], "UNKNOWN_INSTRUMENT_ID"),
    ([feature(evidence_id="missing")], "UNKNOWN_EVIDENCE_ID"),
    ([feature(), feature()], "DUPLICATE_INSTRUMENT_ID"),
    ([feature(instrument_id=[])], "UNKNOWN_INSTRUMENT_ID"),
])
def test_completed_invalid_reference_repaired_once(monkeypatch, rows, code):
    ask = Mock(side_effect=[{"features": rows}, {"features": [feature()]}])
    monkeypatch.setattr(hybrid, "_ask", ask)
    original = packet()
    result = hybrid.extract(Mock(), "gemma4:e2b", original)
    assert result[0]["instrument"] == original["instruments"][0]
    assert result[0]["evidenceQuote"] == "Source evidence."
    assert ask.call_count == 2
    first, second = ask.call_args_list
    assert first.args[3] == original
    assert second.args[3]["previousValidationError"].startswith(code)
    assert {k: v for k, v in second.args[3].items() if k != "previousValidationError"} == original
    assert first.args[2] == second.args[2] == hybrid.SYSTEM
    assert first.args[4] == second.args[4]
    assert first.kwargs == second.kwargs == {"seed": 20261128}


def test_valid_first_response_unchanged(monkeypatch):
    ask = Mock(return_value={"features": [feature()]})
    monkeypatch.setattr(hybrid, "_ask", ask)
    assert len(hybrid.extract(Mock(), "gemma4:e2b", packet())) == 1
    ask.assert_called_once()


def test_empty_valid_response_not_retried(monkeypatch):
    ask = Mock(return_value={"features": []})
    monkeypatch.setattr(hybrid, "_ask", ask)
    assert hybrid.extract(Mock(), "gemma4:e2b", packet()) == []
    ask.assert_called_once()


def test_repeated_invalid_response_fails_closed(monkeypatch):
    ask = Mock(return_value={"features": [feature(), feature()]})
    monkeypatch.setattr(hybrid, "_ask", ask)
    with pytest.raises(hybrid.FeatureValidationError, match="DUPLICATE_INSTRUMENT_ID"):
        hybrid.extract(Mock(), "gemma4:e2b", packet())
    assert ask.call_count == 2


def test_unknown_inference_outcome_never_retried(monkeypatch):
    ask = Mock(side_effect=LocalInferenceFailure("LOCAL_AI_IPC_FAILURE", uncertain=True))
    monkeypatch.setattr(hybrid, "_ask", ask)
    with pytest.raises(LocalInferenceFailure, match="LOCAL_AI_IPC_FAILURE"):
        hybrid.extract(Mock(), "gemma4:e2b", packet())
    ask.assert_called_once()


def test_unknown_outcome_during_repair_never_retried(monkeypatch):
    ask = Mock(side_effect=[
        {"features": [feature(), feature()]},
        LocalInferenceFailure("LOCAL_AI_EXECUTION_TIMEOUT", uncertain=True),
    ])
    monkeypatch.setattr(hybrid, "_ask", ask)
    with pytest.raises(LocalInferenceFailure, match="LOCAL_AI_EXECUTION_TIMEOUT"):
        hybrid.extract(Mock(), "gemma4:e2b", packet())
    assert ask.call_count == 2
