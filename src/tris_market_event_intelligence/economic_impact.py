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

# Experimental causal research contract. The existing Assessment/score API is unchanged.
class CausalPath(BaseModel):
    """A single conditional contribution, not a net profit or market prediction."""

    model_config = ConfigDict(extra="forbid", strict=True)
    target: str
    role: Literal[
        "SELLER", "BUYER", "CONSUMER", "BORROWER", "LENDER", "INVESTOR",
        "EMPLOYER", "OTHER",
    ]
    fact_quote: str
    exposure: str
    channel: Literal["REVENUE", "COST", "DEMAND", "FINANCING_COST", "DISCOUNT_RATE", "PROFIT"]
    change: Literal["INCREASE", "DECREASE", "UNCHANGED", "UNKNOWN"]
    transmission: str
    assumption: str

    @model_validator(mode="after")
    def check_text(self) -> Self:
        values = (self.target, self.fact_quote, self.exposure, self.transmission, self.assumption)
        if any(not v.strip() or len(v) > 500 for v in values):
            raise ValueError("Missing or excessive pathway field")
        if len(self.target) > 180 or len(self.fact_quote.strip()) < 4:
            raise ValueError("Invalid target or fact quote")
        if self.transmission.strip() == self.fact_quote.strip():
            raise ValueError("Fact repetition is not transmission")
        return self

    def contribution(self) -> str | None:
        if self.change == "UNKNOWN":
            return None
        if self.change == "UNCHANGED":
            return "NEUTRAL"
        adverse = self.channel in {"COST", "FINANCING_COST", "DISCOUNT_RATE"}
        positive = (self.change == "INCREASE") != adverse
        return "POSITIVE" if positive else "NEGATIVE"


class CausalDecision(BaseModel):
    """Net conditional economic assessment after considering every target pathway."""

    model_config = ConfigDict(extra="forbid", strict=True)
    target_id: str
    counter_status: Literal["NOT_IDENTIFIED", "UNRESOLVED", "OUTWEIGHED", "BALANCED"]
    counter_effect: str
    has_impact: bool | None
    direction: Literal["POSITIVE", "NEGATIVE", "NEUTRAL"] | None
    net_reason: str
    dominance_quote: str | None
    magnitude: Literal["SMALL", "MEDIUM", "LARGE"] | None
    magnitude_quote: str | None
    magnitude_basis: str | None

    @model_validator(mode="after")
    def check_text(self) -> Self:
        for value in (self.target_id, self.counter_effect, self.net_reason):
            if not value.strip() or len(value) > 500:
                raise ValueError("Missing or excessive decision field")
        for optional in (self.dominance_quote, self.magnitude_quote, self.magnitude_basis):
            if optional is not None and (not optional.strip() or len(optional) > 500):
                raise ValueError("Invalid optional decision field")
        if self.has_impact is not True and self.direction is not None:
            raise ValueError("Known direction requires economic relevance")
        if self.magnitude is not None and self.direction is None:
            raise ValueError("Unsupported magnitude on unknown net direction")
        return self



class CausalReviewArm(BaseModel):
    """Independent case-level judgments, not model-generated ground truth."""

    model_config = ConfigDict(extra="forbid", strict=True)
    factual_errors: list[str]
    target_quality: Literal["CORRECT", "PARTIAL", "INCORRECT", "UNASSESSABLE"]
    mechanism_quality: Literal["CORRECT", "PARTIAL", "INCORRECT", "UNASSESSABLE"]
    direction_quality: Literal["CORRECT", "PARTIAL", "INCORRECT", "UNASSESSABLE"]
    magnitude_quality: Literal["CORRECT", "PARTIAL", "INCORRECT", "UNASSESSABLE"]
    rationale: str

    @model_validator(mode="after")
    def check_review(self) -> Self:
        if not self.rationale.strip() or any(not e.strip() for e in self.factual_errors):
            raise ValueError("Review needs rationale and nonempty error descriptions")
        return self


class CausalCaseReview(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    article_id: int
    body_sha256: str
    input_sha256: str
    reviewer: str
    a: CausalReviewArm
    b: CausalReviewArm

    @model_validator(mode="after")
    def check_reviewer(self) -> Self:
        if not self.reviewer.strip():
            raise ValueError("Independent reviewer required")
        return self


def explanatory_text(value: str) -> bool:
    """Reject obvious placeholders; not a semantic correctness classifier."""
    value = value.strip()
    return 16 <= len(value) <= 500 and len(set(value.casefold())) >= 8


class CausalExposureV2(BaseModel):
    """A specific business exposure and its primary conditional contribution."""

    model_config = ConfigDict(extra="forbid", strict=True)
    target: str
    target_kind: Literal["COMPANY", "INDUSTRY", "INDEX", "ETF"]
    role: Literal["SELLER", "BUYER", "BORROWER", "LENDER", "INVESTOR", "OTHER"]
    evidence_id: str
    channel: Literal["REVENUE", "COST", "DEMAND", "FINANCING_COST", "DISCOUNT_RATE", "PROFIT"]
    change: Literal["INCREASE", "DECREASE", "UNCHANGED", "UNKNOWN"]
    mechanism: str
    condition: str

    @model_validator(mode="after")
    def check_explanation(self) -> Self:
        if not self.target.strip() or len(self.target) > 180:
            raise ValueError("Invalid equity target")
        if not explanatory_text(self.mechanism) or not explanatory_text(self.condition):
            raise ValueError("Pathway needs explanatory sentences, not keywords")
        if self.mechanism.strip().casefold() == self.condition.strip().casefold():
            raise ValueError("Mechanism duplicates condition")
        return self

    def contribution(self) -> str | None:
        if self.change == "UNKNOWN":
            return None
        if self.change == "UNCHANGED":
            return "NEUTRAL"
        adverse = self.channel in {"COST", "FINANCING_COST", "DISCOUNT_RATE"}
        return "POSITIVE" if (self.change == "INCREASE") != adverse else "NEGATIVE"


class CausalConclusionV2(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    target_id: str
    has_impact: bool | None
    countereffect: str
    resolution: Literal["NO_MATERIAL_OFFSET", "UNRESOLVED", "IMMATERIAL"]
    reason: str
    magnitude: Literal["SMALL", "MEDIUM", "LARGE"] | None
    magnitude_evidence_id: str | None
    magnitude_basis: str | None

    @model_validator(mode="after")
    def check_explanation(self) -> Self:
        if not explanatory_text(self.countereffect) or not explanatory_text(self.reason):
            raise ValueError("Decision needs explanatory sentences")
        if self.magnitude is not None:
            if (self.has_impact is not True or self.resolution != "NO_MATERIAL_OFFSET"
                    or not self.magnitude_evidence_id
                    or not explanatory_text(self.magnitude_basis or "")):
                raise ValueError("Magnitude requires resolved impact and materiality evidence")
        elif self.magnitude_evidence_id is not None or self.magnitude_basis is not None:
            raise ValueError("Unknown magnitude has no materiality claim")
        return self


class SourceEconomicFact(BaseModel):
    """Model proposes a source-bound observation, not an arbitrary investment target."""

    model_config = ConfigDict(extra="forbid", strict=True)
    evidence_id: str
    subject: str
    metric: Literal[
        "POLICY_RATE", "PRODUCER_PRICE", "SUPPLY_PRICE", "OUTPUT_PRICE",
        "EXPORT_PRICE", "IMPORT_PRICE", "EXPORT_VOLUME", "IMPORT_VOLUME",
        "REGULATORY_EVENT",
    ]
    period: Literal["EVENT", "MONTHLY", "ANNUAL", "UNSPECIFIED"]
    value: str | None
    change: Literal["INCREASE", "DECREASE", "UNCHANGED", "UNKNOWN"]

    @model_validator(mode="after")
    def check_fact(self) -> Self:
        if not self.subject.strip() or len(self.subject) > 100:
            raise ValueError("Source subject must be a short literal source label")
        if self.metric == "REGULATORY_EVENT":
            if self.value is not None or self.change != "UNKNOWN" or self.period != "EVENT":
                raise ValueError("Regulatory action is not a signed price or financing change")
        elif self.change == "UNKNOWN":
            raise ValueError("Unsupported directional observation")
        elif self.change != "UNCHANGED" and not self.value:
            raise ValueError("Directional change needs source value")
        return self
