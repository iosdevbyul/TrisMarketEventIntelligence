import pytest

from tris_market_event_intelligence.economic_magnitude import (
    WEIGHTS,
    FactorAssessment,
    calculate,
    classify,
)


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
