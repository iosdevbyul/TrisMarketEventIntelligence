import json
from unittest.mock import Mock

import pytest

from tris_market_event_intelligence.economic_magnitude import (
    WEIGHTS,
    FactorAssessment,
    calculate,
    classify,
)
from tris_market_event_intelligence.economic_magnitude_cli import (
    assess,
    factor_schema,
    observed_mentions,
    validate_metric_quotes,
)


def sample(level: int | None) -> FactorAssessment:
    return FactorAssessment.model_validate({
        "event_type": "RATE",
        "target_role": "PRODUCER", "mechanism": "Financing costs",
        "metric": "Rate change", "comparison_period": "Previous decision",
        "metric_status": "CONSISTENT",
        "metric_quote": "Example", "conflict_quote": None,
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
    assert result["magnitude"] == "MEDIUM"
    assert result["score"] is None
    assert result["magnitude_basis"] == "BOUNDED"
    assert name in result["unknown_factors"]


def test_conflicting_metric_blocks_scale() -> None:
    data = sample(2).model_dump()
    data.update(metric_status="CONFLICTING", metric_quote="Example 1%",
                conflict_quote="Example 2%")
    result = calculate(FactorAssessment.model_validate(data), {"SUMMARY": "Example"})
    assert result["magnitude"] == "MEDIUM"
    assert result["magnitude_basis"] == "BOUNDED"
    assert result["contributions"]["scale"] is None


def test_unknown_role_blocks_exposure() -> None:
    data = sample(2).model_dump()
    data["target_role"] = "UNKNOWN"
    result = calculate(FactorAssessment.model_validate(data), {"SUMMARY": "Example"})
    assert result["magnitude"] is None
    assert {"exposure", "directness", "limited_offsets"} <= set(result["unknown_factors"])


@pytest.mark.parametrize(("null_fields", "expected"), [
    (["duration", "limited_offsets"], "LARGE"),
    (["duration", "limited_offsets", "directness"], None),
])
def test_partial_bounds_allow_only_certain_grades(
    null_fields: list[str], expected: str | None,
) -> None:
    data = sample(4).model_dump()
    for name in null_fields:
        data["factors"][name].update(level=None, support="INSUFFICIENT")
    result = calculate(FactorAssessment.model_validate(data), {"SUMMARY": "Example"})
    assert result["score"] is None
    assert result["magnitude"] == expected
    assert result["magnitude_basis"] == ("BOUNDED" if expected else "UNRESOLVED")


def test_source_exact_target_price_mentions() -> None:
    summary = (
        "화학제품은 1.0% 상승했습니다. DRAM이 418.1% 상승했습니다. "
        "주택용전력 등이 13.4% 상승했습니다."
    )
    for target, expected in [
        ("화학제품 관련 주식", "1.0%"),
        ("DRAM 관련 주식", "418.1%"),
        ("주택용전력 관련 주식", "13.4%"),
    ]:
        rows = observed_mentions(summary, target)
        assert rows[0]["percentage_text"] == expected
        assert rows[0]["source_quote"] in summary
        assert rows[0]["status"] == "SUMMARY_MENTION_ONLY"


def test_metric_quote_must_be_in_summary() -> None:
    data = sample(2).model_dump()
    data["metric_quote"] = "invented"
    factors = FactorAssessment.model_validate(data)
    with pytest.raises(ValueError, match="not found verbatim"):
        validate_metric_quotes(factors, "Example", "Example")


def test_conflict_cannot_compare_different_products() -> None:
    summary = "DRAM이 418.1% 상승. 화학제품은 1.0% 상승."
    data = sample(2).model_dump()
    data.update(
        event_type="INFLATION",
        metric_status="CONFLICTING",
        metric_quote="DRAM이 418.1% 상승",
        conflict_quote="화학제품은 1.0% 상승",
    )
    factors = FactorAssessment.model_validate(data)
    with pytest.raises(ValueError, match="same target product"):
        validate_metric_quotes(factors, summary, "DRAM 관련 주식")


def test_insufficient_metric_requires_no_fabricated_quote() -> None:
    data = sample(None).model_dump()
    data.update(metric_status="INSUFFICIENT", metric_quote=None)
    factors = FactorAssessment.model_validate(data)
    validate_metric_quotes(factors, "Example", "Example")
    result = calculate(factors, {"SUMMARY": "Example"})
    assert result["magnitude"] is None


@pytest.mark.parametrize("support", ["INSUFFICIENT", "CONFLICTING"])
def test_assess_discards_unsupported_level_without_retry(support: str) -> None:
    data = sample(2).model_dump()
    data["factors"]["duration"]["support"] = support
    raw = json.dumps(data)
    adapter = Mock()
    adapter.chat.return_value = {"done_reason": "stop", "message": {"content": raw}}
    result = assess(adapter, "gemma4:e2b", {"summary": "Example"},
                    {"target": "Example", "magnitude": "MEDIUM"})
    assert adapter.chat.call_count == 1
    assert result["score"] is None
    assert result["contributions"]["duration"] is None
    assert result["contributions"]["scale"] == 12.5
    assert result["attempts"][0]["response"] == raw
    assert result["attempts"][0]["normalizations"] == [{
        "factor": "duration", "original_level": 2,
        "normalized_level": None, "support": support,
    }]


def test_assess_all_unsupported_levels_abstains() -> None:
    data = sample(2).model_dump()
    for factor in data["factors"].values():
        factor["support"] = "INSUFFICIENT"
    adapter = Mock()
    adapter.chat.return_value = {
        "done_reason": "stop", "message": {"content": json.dumps(data)},
    }
    result = assess(adapter, "gemma4:e2b", {"summary": "Example"},
                    {"target": "Example", "magnitude": "MEDIUM"})
    assert adapter.chat.call_count == 1
    assert result["magnitude"] is None
    assert result["score_bounds"] == [0, 100]
    assert len(result["attempts"][0]["normalizations"]) == 5


@pytest.mark.parametrize("second_quote", [None, "DRAM 2% again"])
def test_unproven_conflict_preserves_other_factors(second_quote: str | None) -> None:
    data = sample(2).model_dump()
    data.update(
        event_type="INFLATION", metric_status="CONFLICTING",
        metric_quote="DRAM 2%", conflict_quote=second_quote,
    )
    raw = json.dumps(data)
    adapter = Mock()
    adapter.chat.return_value = {"done_reason": "stop", "message": {"content": raw}}
    result = assess(adapter, "gemma4:e2b", {"summary": "DRAM 2% and DRAM 2% again"},
                    {"target": "DRAM 관련 주식", "magnitude": "MEDIUM"})
    assert adapter.chat.call_count == 1
    assert result["factors"]["metric_status"] == "INSUFFICIENT"
    assert result["contributions"]["scale"] is None
    assert result["contributions"]["exposure"] == 12.5
    assert result["attempts"][0]["response"] == raw
    assert len(result["attempts"][0]["metric_normalizations"]) == 1


def test_distinct_conflict_quotes_are_retained() -> None:
    data = sample(2).model_dump()
    data.update(
        event_type="INFLATION", metric_status="CONFLICTING",
        metric_quote="DRAM 2%", conflict_quote="DRAM 3%",
    )
    adapter = Mock()
    adapter.chat.return_value = {
        "done_reason": "stop", "message": {"content": json.dumps(data)},
    }
    result = assess(adapter, "gemma4:e2b", {"summary": "DRAM 2% and DRAM 3%"},
                    {"target": "DRAM 관련 주식", "magnitude": "MEDIUM"})
    assert result["factors"]["metric_status"] == "CONFLICTING"
    assert result["contributions"]["scale"] is None
    assert result["attempts"][0]["metric_normalizations"] == []
