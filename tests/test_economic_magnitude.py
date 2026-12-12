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
        "factors": {
            name: {"level": level, "rationale": "Example",
                   "evidence_id": "SUMMARY" if level is not None else None}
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
