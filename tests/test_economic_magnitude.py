import json
from unittest.mock import Mock

import pytest

from tris_market_event_intelligence.economic_magnitude import (
    WEIGHTS,
    FactorAssessment,
    calculate,
    classify,
)
from tris_market_event_intelligence.economic_magnitude_cli import assess, factor_schema


def sample(level: int | None) -> FactorAssessment:
    return FactorAssessment.model_validate({
        "event_type": "RATE",
        "target_role": "PRODUCER", "mechanism": "Financing costs",
        "metric": "Rate change", "comparison_period": "Previous decision",
        "metric_status": "CONSISTENT",
        "factors": {
            name: {"level": level, "rationale": "Example",
                   "evidence_id": "SUMMARY" if level is not None else None,
                   "support": "SUPPORTED" if level is not None else "INSUFFICIENT"}
            for name in WEIGHTS
        },
    })


@pytest.mark.parametrize(("score", "expected"), [
    (0, "SMALL"), (34.99, "SMALL"), (35, "MEDIUM"),
    (69.99, "MEDIUM"), (70, "LARGE"), (100, "LARGE"),
])
def test_thresholds(score: float, expected: str) -> None:
    assert classify(score) == expected


def test_complete_score() -> None:
    result = calculate(sample(2), {"SUMMARY": "Example"})
    assert result["score"] == 50
    assert result["magnitude"] == "MEDIUM"
    assert result["calibrated"] is False


def test_unknown_is_not_zero() -> None:
    result = calculate(sample(None), {})
    assert result["score"] is None
    assert result["magnitude"] is None
    assert result["score_bounds"] == [0, 100]


def test_invalid_evidence() -> None:
    with pytest.raises(ValueError, match="Unknown evidence"):
        calculate(sample(2), {})


def test_schema_constrains_evidence() -> None:
    fields = factor_schema()["properties"]["factors"]["properties"]
    assert set(fields) == set(WEIGHTS)
    for field in fields.values():
        assert field["properties"]["evidence_id"]["enum"] == ["SUMMARY", None]


def test_assess_recovers_invalid_evidence() -> None:
    valid = sample(2).model_dump()
    invalid = sample(2).model_dump()
    invalid["factors"]["scale"]["evidence_id"] = "invented"
    adapter = Mock()
    adapter.chat.side_effect = [
        {"done_reason": "stop", "message": {"content": json.dumps(invalid)}},
        {"done_reason": "stop", "message": {"content": json.dumps(valid)}},
    ]
    result = assess(adapter, "gemma4:e2b", {"summary": "Example"},
                    {"target": "Example", "magnitude": "MEDIUM"})
    assert result["magnitude"] == "MEDIUM"
    assert result["attempts"][0]["error"] == "Unknown evidence ID"
    assert len(result["attempts"]) == 2
    request = adapter.chat.call_args_list[0].args[0]
    packet = json.loads(request["messages"][1]["content"])
    assert packet["evidence"] == [{"id": "SUMMARY", "text": "Example"}]


@pytest.mark.parametrize("name", ["duration", "limited_offsets"])
def test_missing_support_cannot_be_scored(name: str) -> None:
    data = sample(2).model_dump()
    data["factors"][name]["support"] = "INSUFFICIENT"
    with pytest.raises(ValueError, match="requires null level"):
        FactorAssessment.model_validate(data)
    data["factors"][name]["level"] = None
    result = calculate(FactorAssessment.model_validate(data), {"SUMMARY": "Example"})
    assert result["magnitude"] is None
    assert name in result["unknown_factors"]


def test_conflicting_metric_blocks_scale() -> None:
    data = sample(2).model_dump()
    data["metric_status"] = "CONFLICTING"
    result = calculate(FactorAssessment.model_validate(data), {"SUMMARY": "Example"})
    assert result["magnitude"] is None
    assert result["contributions"]["scale"] is None


def test_unknown_role_blocks_exposure() -> None:
    data = sample(2).model_dump()
    data["target_role"] = "UNKNOWN"
    result = calculate(FactorAssessment.model_validate(data), {"SUMMARY": "Example"})
    assert result["magnitude"] is None
    assert {"exposure", "directness", "limited_offsets"} <= set(result["unknown_factors"])
