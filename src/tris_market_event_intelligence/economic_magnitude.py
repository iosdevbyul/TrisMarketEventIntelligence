"""Experimental magnitude rubric; reproducibility is not economic validity."""
from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

VERSION = "economic-magnitude-experimental-v3"
WEIGHTS = {"scale": 25, "exposure": 25, "directness": 20,
           "duration": 15, "limited_offsets": 15}
EVENT_GUIDANCE = {
    "RATE": "Rate change in percentage points, policy level and financing exposure.",
    "INFLATION": "Price change, comparison period, affected input or output prices.",
    "EMPLOYMENT": "Employment or wage change, labor intensity and demand exposure.",
    "GDP": "Real growth change, comparison period and sector demand exposure.",
    "EARNINGS": "Revenue, profit or cash-flow change relative to a stated comparator.",
    "OTHER": "Explicit measurable event scale and relevant comparator.",
}
Magnitude = Literal["SMALL", "MEDIUM", "LARGE"]


class Factor(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    level: Literal[0, 1, 2, 3, 4] | None
    rationale: str = Field(min_length=1)
    evidence_id: str | None
    support: Literal["SUPPORTED", "INSUFFICIENT", "CONFLICTING"]

    @model_validator(mode="after")
    def evidence_required(self) -> Self:
        if not self.rationale.strip():
            raise ValueError("Missing rationale")
        if self.support != "SUPPORTED" and self.level is not None:
            raise ValueError("Insufficient or conflicting evidence requires null level")
        if self.support == "SUPPORTED" and self.level is None:
            raise ValueError("Supported factor requires level")
        if self.level is not None and not self.evidence_id:
            raise ValueError("Scored factor requires evidence")
        return self


class Factors(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    scale: Factor
    exposure: Factor
    directness: Factor
    duration: Factor
    limited_offsets: Factor


class FactorAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    event_type: Literal["RATE", "INFLATION", "EMPLOYMENT", "GDP", "EARNINGS", "OTHER"]
    factors: Factors
    target_role: Literal["PRODUCER", "BUYER", "INTERMEDIARY", "MIXED", "UNKNOWN"]
    mechanism: str = Field(min_length=1)
    metric: str | None
    comparison_period: str | None
    metric_quote: str | None
    conflict_quote: str | None
    metric_status: Literal["CONSISTENT", "CONFLICTING", "INSUFFICIENT"]

    @model_validator(mode="after")
    def check_target_context(self) -> Self:
        if not self.mechanism.strip():
            raise ValueError("Missing economic mechanism")
        if self.metric_status == "CONSISTENT" and not (
            self.metric and self.metric.strip()
            and self.comparison_period and self.comparison_period.strip()
            and self.metric_quote and self.metric_quote.strip()
        ):
            raise ValueError("Consistent metric requires metric and comparison period")
        if self.metric_status == "CONFLICTING" and not (
            self.metric_quote and self.metric_quote.strip()
            and self.conflict_quote and self.conflict_quote.strip()
            and self.metric_quote.strip() != self.conflict_quote.strip()
        ):
            raise ValueError("Conflicting metric requires two distinct source quotes")
        return self


def calculate(assessment: FactorAssessment, evidence: dict[str, str]) -> dict:
    """Unknown factors yield bounds, not fabricated point estimates."""
    lower = upper = 0.0
    unknown = []
    contributions = {}
    for name, weight in WEIGHTS.items():
        factor = getattr(assessment.factors, name)
        if factor.evidence_id is not None and not evidence.get(factor.evidence_id, "").strip():
            raise ValueError("Unknown evidence ID")
        blocked = (
            (name == "scale" and assessment.metric_status != "CONSISTENT")
            or (name in {"exposure", "directness", "limited_offsets"}
                and assessment.target_role == "UNKNOWN")
        )
        if factor.level is None or blocked:
            unknown.append(name)
            upper += weight
            contributions[name] = None
        else:
            points = weight * factor.level / 4
            lower += points
            upper += points
            contributions[name] = points
    # A partial assessment can still determine a grade if every feasible
    # completion of its unknown factors falls inside the same threshold band.
    low_grade = classify(lower)
    high_grade = classify(upper)
    magnitude = low_grade if low_grade == high_grade else None
    return {
        "rubric_version": VERSION, "score": None if unknown else lower,
        "score_bounds": [lower, upper], "magnitude": magnitude,
        "magnitude_basis": (
            "COMPLETE" if not unknown else
            "BOUNDED" if magnitude is not None else "UNRESOLVED"
        ),
        "unknown_factors": unknown, "contributions": contributions,
        "calibrated": False, "evidence_semantically_verified": False,
    }


def classify(score: float) -> Magnitude:
    if not 0 <= score <= 100:
        raise ValueError("Score outside rubric")
    if score < 35:
        return "SMALL"
    if score < 70:
        return "MEDIUM"
    return "LARGE"
