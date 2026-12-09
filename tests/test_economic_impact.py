import pytest
from pydantic import ValidationError

from tris_market_event_intelligence.economic_impact import Assessment, Reference, score


def assessment() -> Assessment:
    return Assessment(
        target="Equities", has_impact=True, magnitude="MEDIUM",
        direction="NEGATIVE", mechanism="Funding costs", evidence_id="E1",
    )


def reference() -> Reference:
    return Reference(
        article_id=1, body_sha256="a" * 64, assessment=assessment(),
        status="VERIFIED", reviewer="Independent reviewer",
        rationale="Reviewed economic mechanism", rubric_version="economic-v1",
    )


def test_exact_match() -> None:
    assert all(score(assessment(), reference()).values())


def test_missing_prediction_is_failure() -> None:
    assert not any(score(None, reference()).values())


def test_draft_cannot_be_scored() -> None:
    ref = reference().model_copy(update={"status": "DRAFT"})
    with pytest.raises(ValueError, match="Independent review"):
        score(assessment(), ref)


def test_unknown_is_not_no_impact() -> None:
    prediction = Assessment(
        target="Equities", has_impact=None, magnitude=None,
        direction=None, mechanism="Insufficient evidence", evidence_id="E1",
    )
    assert score(prediction, reference())["impact"] is False


def test_no_impact_cannot_have_direction() -> None:
    with pytest.raises(ValidationError):
        Assessment(
            target="Equities", has_impact=False, magnitude=None,
            direction="NEGATIVE", mechanism="None", evidence_id="E1",
        )
