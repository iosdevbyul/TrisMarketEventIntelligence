"""Feature reference validation and bounded repair of completed responses."""
from unittest.mock import Mock

import pytest

from tris_market_event_intelligence import hybrid_market_research_cli as hybrid
from tris_market_event_intelligence.historical_experience_abc_v2_cli import (
    CompletedResponseError,
    reject_duplicate_keys,
)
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
    keyed = {k: v for k, v in feature().items() if k != "instrument_id"}
    ask = Mock(side_effect=[{"features": rows}, {"featuresByInstrument": {"I1": keyed}}])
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
    assert first.args[2] == hybrid.SYSTEM
    assert second.args[2].startswith(hybrid.SYSTEM)
    repair = second.args[4]["properties"]["featuresByInstrument"]
    assert set(repair["properties"]) == {"I1", "I2"}
    assert repair["maxProperties"] == 3
    assert not repair["additionalProperties"]
    assert first.kwargs == second.kwargs == {"strict_json": True}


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
    with pytest.raises(hybrid.FeatureValidationError, match="INVALID_REPAIR_ENVELOPE"):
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


def test_duplicate_json_object_keys_rejected():
    with pytest.raises(CompletedResponseError, match="DUPLICATE_JSON_KEY"):
        reject_duplicate_keys([("I1", {}), ("I1", {"economicPressure": "NEGATIVE"})])


@pytest.mark.parametrize("repair", [
    {"featuresByInstrument": {"unknown": {
        k: v for k, v in feature().items() if k != "instrument_id"
    }}},
    {"featuresByInstrument": {"I1": feature()}},
    {"featuresByInstrument": {"I1": {
        k: v for k, v in feature(evidence_id="unknown").items() if k != "instrument_id"
    }}},
])
def test_invalid_keyed_repair_is_not_accepted(monkeypatch, repair):
    ask = Mock(side_effect=[{"features": [feature(), feature()]}, repair])
    monkeypatch.setattr(hybrid, "_ask", ask)
    with pytest.raises(hybrid.FeatureValidationError):
        hybrid.extract(Mock(), "gemma4:e2b", packet())
    assert ask.call_count == 2


def test_failed_article_checkpoint_is_counted_and_not_replayed(monkeypatch, tmp_path):
    identities = [
        {"articleId": 1, "bodySha256": "a", "packet": packet()},
        {"articleId": 2, "bodySha256": "b", "packet": packet()},
    ]
    extract = Mock(side_effect=[
        hybrid.FeatureValidationError("INVALID_REPAIR_ENVELOPE"), [],
    ])
    monkeypatch.setattr(hybrid, "extract", extract)
    prices = tmp_path / "prices.csv"
    publication = Mock(return_value=[])
    monkeypatch.setattr(hybrid, "publication_rows", publication)
    assert hybrid.materialize_rows(identities, tmp_path, prices, "gemma4:e2b", Mock()) == []
    assert extract.call_count == 2
    assert publication.call_args.args[0] == []
    coverage = hybrid.extraction_coverage(identities, tmp_path)
    assert coverage["failedArticles"] == 1
    assert coverage["successfulArticles"] == 1
    assert coverage["validEmptyArticles"] == 1
    assert coverage["failures"][0]["articleId"] == 1
    assert coverage["status"] == "PARTIAL"
    hybrid.materialize_rows(identities, tmp_path, prices, "gemma4:e2b", Mock())
    assert extract.call_count == 2


def test_uncertain_request_does_not_create_failure_checkpoint(monkeypatch, tmp_path):
    identities = [{"articleId": 1, "bodySha256": "a", "packet": packet()}]
    monkeypatch.setattr(hybrid, "extract", Mock(
        side_effect=LocalInferenceFailure("LOCAL_AI_IPC_FAILURE", uncertain=True),
    ))
    with pytest.raises(LocalInferenceFailure):
        hybrid.materialize_rows(identities, tmp_path, tmp_path / "prices.csv", "gemma4:e2b", Mock())
    assert not list(tmp_path.glob("*.json"))
