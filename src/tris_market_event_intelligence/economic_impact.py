"""Economic mechanism assessment, independent of observed market returns."""
from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator


class Assessment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    target: str
    has_impact: bool | None
    magnitude: Literal["SMALL", "MEDIUM", "LARGE"] | None
    direction: Literal["POSITIVE", "NEGATIVE", "NEUTRAL"] | None
    mechanism: str
    evidence_id: str

    @model_validator(mode="after")
    def check_consistency(self) -> Self:
        if not all(s.strip() for s in (self.target, self.mechanism, self.evidence_id)):
            raise ValueError("Empty assessment field")
        if self.has_impact is not True and (
            self.magnitude is not None or self.direction is not None
        ):
            raise ValueError("Non-impact or unknown cannot have magnitude or direction")
        return self


class Reference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    article_id: int
    body_sha256: str
    assessment: Assessment
    status: Literal["DRAFT", "VERIFIED", "DISPUTED", "INSUFFICIENT_EVIDENCE"]
    reviewer: str
    rationale: str
    rubric_version: Literal["economic-v1"]


def score(prediction: Assessment | None, reference: Reference) -> dict[str, bool | None]:
    """Only externally reviewed labels qualify; missing predictions count as misses."""
    expected = reference.assessment
    if reference.status != "VERIFIED" or not reference.reviewer.strip():
        raise ValueError("Independent review required")
    if not reference.rationale.strip() or expected.has_impact is None:
        raise ValueError("Reference is not evaluable")
    same_target = prediction is not None and (
        prediction.target.strip().casefold() == expected.target.strip().casefold()
    )
    impact = same_target and prediction is not None and (
        prediction.has_impact == expected.has_impact
    )
    magnitude = None
    direction = None
    if expected.has_impact:
        if expected.magnitude is not None:
            magnitude = impact and prediction is not None and (
                prediction.magnitude == expected.magnitude
            )
        if expected.direction is not None:
            direction = impact and prediction is not None and (
                prediction.direction == expected.direction
            )
    return {
        "target": same_target,
        "impact": impact,
        "magnitude": magnitude,
        "direction": direction,
        "joint": (
            (impact and magnitude and direction)
            if expected.has_impact and expected.magnitude is not None
            and expected.direction is not None
            else impact if expected.has_impact is False else None
        ),
    }
