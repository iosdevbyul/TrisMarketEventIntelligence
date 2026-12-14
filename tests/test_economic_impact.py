import hashlib
import json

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


def test_select_draft_articles_pins_article_and_hash(tmp_path) -> None:
    from tris_market_event_intelligence.economic_impact_cli import select_draft_articles

    body = "The Committee decided to raise the target range for the federal funds rate."
    source_hash = hashlib.sha256(body.encode()).hexdigest()
    article = {"articleId": 42, "bodySha256": source_hash, "body": body}
    draft = reference().model_copy(update={
        "article_id": 42, "body_sha256": source_hash, "status": "DRAFT",
        "reviewer": "",
    })
    path = tmp_path / "drafts.json"
    path.write_text(json.dumps([draft.model_dump()]), encoding="utf-8")
    assert select_draft_articles([article], path) == [article]
    path.write_text(json.dumps([draft.model_copy(update={
        "body_sha256": "b" * 64,
    }).model_dump()]), encoding="utf-8")
    with pytest.raises(ValueError, match="hash changed"):
        select_draft_articles([article], path)


def test_empty_drafts_prevent_wasted_inference(tmp_path) -> None:
    from tris_market_event_intelligence.economic_impact_cli import select_draft_articles

    path = tmp_path / "drafts.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="No draft candidates"):
        select_draft_articles([], path)


def test_inspect_distinguishes_sealing_from_validity(tmp_path) -> None:
    from tris_market_event_intelligence.economic_impact_cli import digest, inspection

    a = {"article_id": 1, "assessments": [], "error": "ValidationError"}
    b = {"article_id": 2, "assessments": []}
    raw_a = json.dumps(a).encode()
    raw_b = json.dumps(b).encode()
    (tmp_path / "1.json").write_bytes(raw_a)
    (tmp_path / "2.json").write_bytes(raw_b)
    (tmp_path / "manifest.json").write_text(json.dumps({
        "1.json": digest(raw_a), "2.json": digest(raw_b),
    }), encoding="utf-8")
    report = inspection(tmp_path)
    assert report["sealed_records"] == 2
    assert report["valid_analyses"] == 1
    assert report["invalid_analyses"] == 1
    assert report["no_target_articles"] == 1
    (tmp_path / "2.json").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        inspection(tmp_path)


def test_analysis_schema_is_flat_and_source_bounded() -> None:
    from tris_market_event_intelligence.economic_impact_cli import analysis_schema

    schema = analysis_schema(["E1", "E2"])
    assert "$defs" not in json.dumps(schema)
    assert schema["properties"]["assessments"]["maxItems"] == 3
    properties = schema["properties"]["assessments"]["items"]["properties"]
    assert properties["evidence_id"]["enum"] == ["E1", "E2"]
    assert "null" in properties["has_impact"]["type"]


def test_empty_assessments_are_valid_abstention() -> None:
    from tris_market_event_intelligence.economic_impact_cli import validated_assessments

    response = {"done_reason": "stop", "message": {"content": '{"assessments": []}'}}
    assert validated_assessments(response, {"E1": "Official source"}) == []


def test_model_missing_field_has_safe_diagnostic() -> None:
    from tris_market_event_intelligence.economic_impact_cli import (
        ModelAnswerError,
        validated_assessments,
    )

    response = {"done_reason": "stop", "message": {"content": json.dumps({
        "assessments": [{
            "target": "Corporate borrowers", "magnitude": None, "direction": "NEGATIVE",
            "mechanism": "Financing costs", "evidence_id": "E1",
        }],
    })}}
    with pytest.raises(ModelAnswerError) as exc:
        validated_assessments(response, {"E1": "Official text"})
    assert exc.value.code == "MODEL_SCHEMA_INVALID"
    assert "has_impact" in exc.value.detail
    assert "Financing costs" not in exc.value.detail


def test_semantic_contradiction_is_not_silently_corrected() -> None:
    from tris_market_event_intelligence.economic_impact_cli import (
        ModelAnswerError,
        validated_assessments,
    )

    response = {"done_reason": "stop", "message": {"content": json.dumps({
        "assessments": [{
            "target": "Corporate borrowers", "has_impact": False,
            "magnitude": None, "direction": "NEGATIVE",
            "mechanism": "Contradiction", "evidence_id": "E1",
        }],
    })}}
    with pytest.raises(ModelAnswerError, match="MODEL_SCHEMA_INVALID"):
        validated_assessments(response, {"E1": "Official text"})


def test_model_invalid_evidence_id_is_rejected() -> None:
    from tris_market_event_intelligence.economic_impact_cli import (
        ModelAnswerError,
        validated_assessments,
    )

    response = {"done_reason": "stop", "message": {"content": json.dumps({
        "assessments": [{
            "target": "Corporate borrowers", "has_impact": True,
            "magnitude": None, "direction": "NEGATIVE",
            "mechanism": "Financing costs", "evidence_id": "E99",
        }],
    })}}
    with pytest.raises(ModelAnswerError, match="MODEL_EVIDENCE_INVALID"):
        validated_assessments(response, {"E1": "Official text"})


def test_bounded_retry_recovers_invalid_model_answer() -> None:
    from tris_market_event_intelligence.economic_impact_cli import assess_with_retry

    class FakeAdapter:
        def __init__(self) -> None:
            self.requests = []

        def chat(self, payload):
            self.requests.append(payload)
            if len(self.requests) == 1:
                return {"done_reason": "stop", "message": {
                    "content": '{"assessments": [{"target": "Borrowers"}]}',
                }}
            return {"done_reason": "stop", "message": {"content": json.dumps({
                "assessments": [{
                    "target": "Borrowers", "has_impact": True,
                    "magnitude": None, "direction": "NEGATIVE",
                    "mechanism": "Financing costs", "evidence_id": "E1",
                }],
            })}}

    adapter = FakeAdapter()
    analyses, diagnostics = assess_with_retry(
        adapter, "gemma4:e2b", {"title": "Federal Reserve decision"},
        [{"id": "E1", "text": "The Committee decided to raise rates."}],
    )
    assert len(analyses) == 1
    assert diagnostics[0]["code"] == "MODEL_SCHEMA_INVALID"
    assert len(adapter.requests) == 2
    assert adapter.requests[1]["options"]["num_predict"] == 3072


def test_failed_retry_is_not_a_valid_empty_abstention() -> None:
    from tris_market_event_intelligence.economic_impact_cli import assess_with_retry

    class InvalidAdapter:
        def chat(self, payload):
            return {"done_reason": "stop", "message": {"content": "{}"}}

    result, diagnostics = assess_with_retry(
        InvalidAdapter(), "gemma4:e2b", {"title": "Event"},
        [{"id": "E1", "text": "Official statement"}],
    )
    assert result == []
    assert len(diagnostics) == 2
    assert all(row["code"] == "MODEL_SCHEMA_INVALID" for row in diagnostics)


def test_incomplete_generation_is_not_accepted() -> None:
    from tris_market_event_intelligence.economic_impact_cli import (
        ModelAnswerError,
        validated_assessments,
    )

    with pytest.raises(ModelAnswerError, match="MODEL_INCOMPLETE"):
        validated_assessments(
            {"done_reason": "length", "message": {"content": '{"assessments": []}'}},
            {"E1": "Official statement"},
        )


def test_inspect_recovered_outputs_and_failure_fields(tmp_path) -> None:
    from tris_market_event_intelligence.economic_impact_cli import digest, inspection

    first = {
        "article_id": 1, "assessments": [], "inference_attempts": 2,
        "diagnostics": [{"code": "MODEL_SCHEMA_INVALID",
                         "detail": "assessments.0.has_impact:missing"}],
    }
    second = {
        "article_id": 2, "assessments": [], "error": "MODEL_SCHEMA_INVALID",
        "inference_attempts": 2,
        "diagnostics": [{"code": "MODEL_SCHEMA_INVALID",
                         "detail": "assessments:missing"}],
    }
    manifest = {}
    for record in (first, second):
        name = f"{record['article_id']}.json"
        raw = json.dumps(record).encode()
        (tmp_path / name).write_bytes(raw)
        manifest[name] = digest(raw)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    report = inspection(tmp_path)
    assert report["valid_analyses"] == 1
    assert report["invalid_analyses"] == 1
    assert report["retried_articles"] == 2
    assert report["recovered_after_retry"] == 1
    assert report["validation_details"]["assessments.0.has_impact:missing"] == 1


def test_local_inference_error_does_not_trigger_retry() -> None:
    from tris_market_event_intelligence.economic_impact_cli import assess_with_retry

    class FailedAdapter:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, payload):
            self.calls += 1
            raise RuntimeError("Coordinator unavailable")

    adapter = FailedAdapter()
    with pytest.raises(RuntimeError, match="Coordinator unavailable"):
        assess_with_retry(
            adapter, "gemma4:e2b", {"title": "Rate decision"},
            [{"id": "E1", "text": "Decision"}],
        )
    assert adapter.calls == 1


def test_partial_independent_labels_do_not_count_as_full_joint_accuracy():
    expected = reference().model_copy(update={
        "assessment": assessment().model_copy(update={
            "magnitude": None,
        }),
    })
    outcome = score(assessment(), expected)
    assert outcome["impact"] is True
    assert outcome["direction"] is True
    assert outcome["magnitude"] is None
    assert outcome["joint"] is None


def test_complete_independent_labels_count_joint_accuracy():
    assert score(assessment(), reference())["joint"] is True
    wrong = assessment().model_copy(update={"direction": "POSITIVE"})
    assert score(wrong, reference())["joint"] is False


def test_summary_recovers_output_limit() -> None:
    from unittest.mock import Mock

    from tris_market_event_intelligence.economic_impact_cli import summarize_news

    adapter = Mock()
    adapter.chat.side_effect = [
        {"done_reason": "length", "message": {"content": "unfinished"}},
        {"done_reason": "stop", "message": {"content": "Rate increased."}},
    ]
    history: list[dict] = []
    assert summarize_news(adapter, "gemma4:e2b", {"title": "Rates"},
                          "Rate decision", history=history) == "Rate increased."
    assert [row["budget"] for row in history] == [1024, 2048]
    assert history[0]["response"] == "unfinished"
    assert not history[0]["accepted"]
    assert history[1]["accepted"]


def test_summary_splits_after_two_truncated_responses() -> None:
    from unittest.mock import Mock

    from tris_market_event_intelligence.economic_impact_cli import summarize_news

    adapter = Mock()
    adapter.chat.side_effect = [
        {"done_reason": "length", "message": {"content": "partial"}},
        {"done_reason": "length", "message": {"content": "partial again"}},
        {"done_reason": "stop", "message": {"content": "First"}},
        {"done_reason": "stop", "message": {"content": "Second"}},
    ]
    history: list[dict] = []
    assert summarize_news(adapter, "gemma4:e2b", {"title": "Report"},
                          "a" * 800, history=history) == "First\nSecond"
    assert adapter.chat.call_count == 4
    assert [row["depth"] for row in history] == [0, 0, 1, 1]


def test_summary_exhaustion_is_not_success() -> None:
    from unittest.mock import Mock

    from tris_market_event_intelligence.economic_impact_cli import (
        ModelAnswerError,
        summarize_news,
    )

    adapter = Mock()
    adapter.chat.return_value = {"done_reason": "length", "message": {"content": "partial"}}
    history: list[dict] = []
    with pytest.raises(ModelAnswerError, match="SUMMARY_RECOVERY_EXHAUSTED"):
        summarize_news(adapter, "gemma4:e2b", {"title": "Report"},
                       "short", history=history)
    assert len(history) == 2
    assert not any(row["accepted"] for row in history)


def test_summary_checkpoint_resume(tmp_path) -> None:
    from unittest.mock import Mock, patch

    from tris_market_event_intelligence.economic_impact_cli import event_analysis

    article = {
        "articleId": 42, "bodySha256": "a" * 64, "title": "Rates",
        "url": "https://example.com", "publishedAt": "2026-01-01",
    }
    passages = [{"id": "C0:10", "text": "Rate rises"}]
    checkpoint = tmp_path / "42.json"
    adapter = Mock()
    adapter.chat.return_value = {
        "done_reason": "stop", "message": {"content": "Rate rises"},
    }
    with patch(
        "tris_market_event_intelligence.economic_impact_cli.assess_with_retry",
        side_effect=KeyboardInterrupt,
    ), pytest.raises(KeyboardInterrupt):
        event_analysis(adapter, "gemma4:e2b", article, passages, checkpoint=checkpoint)
    assert checkpoint.exists()
    assert adapter.chat.call_count == 1
    with patch(
        "tris_market_event_intelligence.economic_impact_cli.assess_with_retry",
        return_value=([], []),
    ):
        result = event_analysis(
            adapter, "gemma4:e2b", article, passages, checkpoint=checkpoint,
        )
    assert adapter.chat.call_count == 1
    assert result["summary"] == "Rate rises"
    assert result["summary_coverage"] == "COMPLETE"
    assert len(result["summary_attempts"]) == 1
    with pytest.raises(ValueError, match="Checkpoint identity mismatch"):
        event_analysis(adapter, "different-model", article, passages, checkpoint=checkpoint)


def test_economic_reasoning_prompt_preserves_roles_and_channels() -> None:
    from tris_market_event_intelligence.economic_impact_cli import SYSTEM

    assert "distinguish them" in SYSTEM
    assert "revenue, cost, demand" in SYSTEM
    assert "not merely repeat a figure" in SYSTEM
    assert "not the raw percentage" in SYSTEM


def test_summary_prompt_preserves_metric_identity_and_period() -> None:
    from unittest.mock import Mock

    from tris_market_event_intelligence.economic_impact_cli import summarize_news

    adapter = Mock()
    adapter.chat.return_value = {
        "done_reason": "stop", "message": {"content": "Summary"},
    }
    summarize_news(adapter, "gemma4:e2b", {"title": "Price report"}, "Table")
    prompt = adapter.chat.call_args.args[0]["messages"][0]["content"]
    assert "month-on-month from year-on-year" in prompt
    assert "index levels from changes" in prompt
    assert "column headers" in prompt


def test_core_selection_excludes_historical_appendix_but_not_evidence() -> None:
    from tris_market_event_intelligence.economic_impact_cli import select_news_core

    source = ("[PDF PAGE 1]\nCurrent release\n"
              "[PDF PAGE 2]\nImportant monthly announcement\n"
              "[PDF PAGE 3]\n[통계표]\nHistorical series\n"
              "[PDF PAGE 4]\n[부 록]\nMethods")
    core, selection = select_news_core(source)
    assert "Important monthly announcement" in core
    assert "Historical series" not in core
    assert selection["excluded_pages"] == 2
    plain, metadata = select_news_core("Short report\nHistorical information")
    assert plain == "Short report\nHistorical information"
    assert metadata["strategy"] == "FULL_SOURCE"


def test_comparison_table_retains_distinct_monthly_and_annual_columns() -> None:
    from tris_market_event_intelligence.economic_impact_cli import label_two_period_rows

    text = ("[PDF PAGE 6]\n주요 등락 품목\n"
            "                       전월대비                    전년동월대비\n"
            "      화학제품    에틸렌   8.2,                황산  254.3,\n"
            "      전자제품    기억장치   -11.8,             DRAM  418.1,\n"
            "      전력서비스  주택용전력 13.4,           도시가스 38.9,\n"
            "      식품       배추      42.9              시금치 -19.3\n"
            "주 :기여도 순으로 나열")
    output = label_two_period_rows(text)
    assert "전월대비: 전자제품    기억장치   -11.8," in output
    assert "전년동월대비: DRAM  418.1," in output
    assert "전월대비: 전력서비스  주택용전력 13.4," in output
    assert "전년동월대비: 도시가스 38.9," in output


def test_event_summary_consolidates_multiple_groups(tmp_path) -> None:
    from unittest.mock import Mock, patch

    from tris_market_event_intelligence.economic_impact_cli import event_analysis

    article = {
        "articleId": 42, "bodySha256": "a" * 64,
        "title": "Release", "url": "https://example.com",
        "publishedAt": "2026-01-01",
    }
    passages = [{"id": "E1", "text": "New announcement. " * 320},
                {"id": "E2", "text": "Price changes. " * 320}]
    adapter = Mock()
    adapter.chat.return_value = {
        "done_reason": "stop", "message": {"content": "Key economic change"},
    }
    with patch(
        "tris_market_event_intelligence.economic_impact_cli.assess_with_retry",
        return_value=([], []),
    ):
        result = event_analysis(adapter, "gemma4:e2b", article, passages)
    assert result["summary"] == "Key economic change"
    assert any("one concise event brief" in call.args[0]["messages"][0]["content"]
               for call in adapter.chat.call_args_list)
    assert result["summary_source_selection"]["strategy"] == "FULL_SOURCE"


def test_chart_axes_do_not_become_reported_percentage_facts() -> None:
    from tris_market_event_intelligence.economic_impact_cli import omit_chart_axis_text

    source = ("[PDF PAGE 2]\n▣ 지수는 전월대비 0.2% 상승\n"
              "1. 생산자물가지수 등락률\n"
              "전월대비(좌축) 전년동월대비(우축)\n"
              "3 (%) 10 (%)\n"
              "[PDF PAGE 3]\n2. 국내공급물가지수 등락률\n"
              "전월대비(좌축) 전년동월대비(우축)\n"
              "6 (%) 18 (%)")
    selected = omit_chart_axis_text(source)
    assert "전월대비 0.2% 상승" in selected
    assert "3 (%) 10 (%)" not in selected
    assert "6 (%) 18 (%)" not in selected


def test_fact_packet_keeps_release_figures_without_table_weights() -> None:
    from tris_market_event_intelligence.economic_impact_cli import (
        extract_release_fact_packet,
    )

    report = (
        "[PDF PAGE 1]\nNotice\n"
        "[PDF PAGE 2]\n▣ 생산자물가지수는 전월대비 0.2% 상승, 전년동월대비 7.7% 상승\n"
        "1. 생산자물가지수 등락률\n3 (%) 10 (%)\n"
        "[PDF PAGE 3]\n2. 국내공급물가지수 등락률\n6 (%) 18 (%)\n"
        "[PDF PAGE 4]\n□ 2026년 생산자물가지수는 전월대비 0.2% 상승\n"
        "ㅇ 공산품 : 화학제품(1.0%) 상승\n"
        "                    생산자물가지수 등락률\n"
        "                    가중치    2026년\n"
        "식료품 68.1 0.4 0.7 2.1 1.1 2.9 0.8 1.2 2.6\n"
        "[PDF PAGE 5]\n□ 특수분류별로는\nㅇ 에너지는 전월대비 1.3% 상승\n"
        "                    특수분류지수 등락률\n"
        "에너지 78.3 0.0 -3.6 1.0 1.3 13.4 9.7 11.2 11.4\n"
        "[PDF PAGE 6]\n주요 등락 품목\n"
        "              전월대비                    전년동월대비\n"
        "  화학제품 에틸렌 8.2,                 황산 254.3,\n"
        "  컴퓨터·전자 기억장치 -11.8,         DRAM 418.1,\n"
    )
    packet, selected = extract_release_fact_packet(report)
    assert selected
    assert "전월대비 0.2% 상승" in packet
    assert "에너지는 전월대비 1.3% 상승" in packet
    assert "전년동월대비 DRAM 418.1%" in packet
    assert "전년동월대비 황산 254.3%" in packet
    assert "식료품 68.1" not in packet
    assert "에너지 78.3" not in packet
    assert "3 (%) 10 (%)" not in packet


def test_fact_packet_does_not_change_plain_article() -> None:
    from tris_market_event_intelligence.economic_impact_cli import (
        extract_release_fact_packet,
    )

    article = "The central bank raised rates by 25 basis points."
    packet, selected = extract_release_fact_packet(article)
    assert not selected
    assert packet == article

def example_causal_path(**changes) -> dict:
    return {
        "target": "Listed equipment manufacturers", "role": "BUYER",
        "fact_quote": "Steel prices increased", "exposure": "Purchases steel",
        "channel": "COST", "change": "INCREASE",
        "transmission": "Higher purchased steel costs compress margins",
        "assumption": "No immediate pass-through", **changes,
    }


def example_causal_decision(**changes) -> dict:
    return {
        "target_id": "T1", "counter_status": "NOT_IDENTIFIED",
        "counter_effect": "No material offset identified under the stated assumption",
        "has_impact": True, "direction": "NEGATIVE", "net_reason": "Higher input costs pressure margins",
        "dominance_quote": None, "magnitude": None, "magnitude_quote": None,
        "magnitude_basis": None, **changes,
    }


def test_causal_seller_buyer_and_discount_rate() -> None:
    from tris_market_event_intelligence.economic_impact_cli import causal_paths

    rows = [
        example_causal_path(),
        example_causal_path(target="Listed steel mills", role="SELLER",
                            channel="REVENUE", exposure="Sells steel"),
        example_causal_path(target="Listed growth equities", role="INVESTOR",
                            channel="DISCOUNT_RATE"),
    ]
    paths = causal_paths(rows, "Steel prices increased")
    assert [p["contribution"] for p in paths] == ["NEGATIVE", "POSITIVE", "NEGATIVE"]
    assert [p["target_id"] for p in paths] == ["T1", "T2", "T3"]


def test_causal_quote_and_repetition_are_rejected() -> None:
    from tris_market_event_intelligence.economic_impact_cli import causal_paths

    with pytest.raises(ValueError, match="fact quote"):
        causal_paths([example_causal_path(fact_quote="Steel prices fell")],
                     "Steel prices increased")
    with pytest.raises(ValueError, match="Fact repetition"):
        causal_paths([example_causal_path(transmission="Steel prices increased")],
                     "Steel prices increased")


def test_causal_conflicting_contributions_are_not_silently_dropped() -> None:
    from tris_market_event_intelligence.economic_impact_cli import causal_decisions, causal_paths

    summary = "Steel prices increased"
    paths = causal_paths([example_causal_path(),
                          example_causal_path(channel="REVENUE")], summary)
    with pytest.raises(ValueError, match="Mixed contributions"):
        causal_decisions([example_causal_decision()], paths, summary)
    result = causal_decisions([example_causal_decision(
        direction=None, counter_status="UNRESOLVED",
    )], paths, summary)
    assert result[0]["assessment"]["direction"] is None
    assert result[0]["assessment"]["has_impact"] is True
    assert result[0]["path_ids"] == ["P1", "P2"]


def test_causal_sign_magnitude_and_target_guards() -> None:
    from tris_market_event_intelligence.economic_impact_cli import causal_decisions, causal_paths

    summary = "Steel prices increased"
    paths = causal_paths([example_causal_path()], summary)
    with pytest.raises(ValueError, match="contradicts"):
        causal_decisions([example_causal_decision(direction="POSITIVE")], paths, summary)
    with pytest.raises(ValueError, match="Magnitude requires"):
        causal_decisions([example_causal_decision(magnitude="LARGE")], paths, summary)
    with pytest.raises(ValueError, match="Missing decision"):
        causal_decisions([], paths, summary)
    with pytest.raises(ValueError, match="Unknown or duplicate"):
        causal_decisions([example_causal_decision(target_id="T9")], paths, summary)
    result = causal_decisions([example_causal_decision()], paths, summary)
    assert result[0]["assessment"]["direction"] == "NEGATIVE"
    assert result[0]["assessment"]["magnitude"] is None


def test_causal_inference_is_staged_and_excludes_extra_fields() -> None:
    from tris_market_event_intelligence.economic_impact_cli import causal_analysis

    class Adapter:
        def __init__(self):
            self.requests = []

        def chat(self, payload):
            self.requests.append(payload)
            response = ({"pathways": [example_causal_path()]} if len(self.requests) == 1
                        else {"decisions": [example_causal_decision()]})
            return {"done_reason": "stop", "message": {"content": json.dumps(response)}}

    adapter = Adapter()
    result = causal_analysis(adapter, "gemma4:e2b", {
        "articleId": 1, "bodySha256": "a" * 64, "url": "https://example.com/source",
        "publishedAt": "2026-01-01", "title": "Steel",
        "future_return": "secret", "reference": "secret",
    }, "Steel prices increased")
    assert result["inference_attempts"] == 2
    assert result["assessments"][0]["direction"] == "NEGATIVE"
    assert result["economic_accuracy_verified"] is False
    assert result["market_returns_analyzed"] is False
    assert len(adapter.requests) == 2
    first = json.loads(adapter.requests[0]["messages"][1]["content"])
    second = json.loads(adapter.requests[1]["messages"][1]["content"])
    assert set(first) == {"title", "summary"}
    assert set(second) == {"title", "summary", "pathways"}
    assert "secret" not in json.dumps(adapter.requests)


def test_causal_infrastructure_failure_is_not_retried() -> None:
    from tris_market_event_intelligence.economic_impact_cli import causal_analysis
    from tris_market_event_intelligence.local_ai_adapter import LocalInferenceFailure

    class Adapter:
        def chat(self, payload):
            raise LocalInferenceFailure("LOCAL_AI_QUEUE_FULL", uncertain=False)

    with pytest.raises(LocalInferenceFailure):
        causal_analysis(Adapter(), "gemma4:e2b", {
            "articleId": 1, "bodySha256": "a" * 64, "url": "https://example.com/source",
            "publishedAt": "2026-01-01", "title": "Steel",
        }, "Steel prices increased")


def test_causal_empty_output_is_not_economic_accuracy() -> None:
    from tris_market_event_intelligence.economic_impact_cli import causal_analysis

    class Adapter:
        def chat(self, payload):
            return {"done_reason": "stop", "message": {"content": '{"pathways": []}'}}

    result = causal_analysis(Adapter(), "gemma4:e2b", {
        "articleId": 1, "bodySha256": "a" * 64, "url": "https://example.com/source",
        "publishedAt": "2026-01-01", "title": "Steel",
    }, "Steel prices increased")
    assert result["assessments"] == []
    assert result["inference_attempts"] == 1
    assert result["economic_accuracy_verified"] is False
    assert "error" not in result



def test_causal_relevance_and_direction_remain_separate() -> None:
    from tris_market_event_intelligence.economic_impact_cli import causal_decisions, causal_paths

    summary = "Steel prices increased"
    paths = causal_paths([example_causal_path()], summary)
    with pytest.raises(ValueError, match="No impact"):
        causal_decisions([example_causal_decision(
            has_impact=False, direction=None,
        )], paths, summary)
    result = causal_decisions([example_causal_decision(
        has_impact=True, direction=None, counter_status="UNRESOLVED",
    )], paths, summary)
    assert result[0]["assessment"]["has_impact"] is True
    assert result[0]["assessment"]["direction"] is None


def test_causal_case_review_requires_matching_sealed_pair(tmp_path) -> None:
    from tris_market_event_intelligence.economic_impact_cli import (
        atomic_json,
        causal_review_packets,
        causal_review_report,
        digest,
        seal_causal_arm,
    )

    source = {
        "article_id": 1, "body_sha256": "a" * 64, "input_sha256": "b" * 64,
        "summary": "Steel prices increased", "model": "gemma4:e2b", "assessments": [],
    }
    comparison = {}
    for arm in ("baseline", "candidate"):
        directory = tmp_path / arm
        directory.mkdir()
        atomic_json(directory / "1.json", source)
        seal_causal_arm(directory)
        comparison[f"{arm}_manifest_sha256"] = digest(
            (directory / "manifest.json").read_bytes()
        )
    atomic_json(tmp_path / "comparison.json", comparison)
    packets, keys = causal_review_packets(tmp_path)
    assert len(packets) == 1
    assert keys == {1: "candidate"}
    judgment = {
        "factual_errors": [], "target_quality": "CORRECT", "mechanism_quality": "CORRECT",
        "direction_quality": "UNASSESSABLE", "magnitude_quality": "UNASSESSABLE",
        "rationale": "Fixture review",
    }
    reviews = [{
        "article_id": 1, "body_sha256": "a" * 64, "input_sha256": "b" * 64,
        "reviewer": "Fixture reviewer", "a": judgment,
        "b": {**judgment, "mechanism_quality": "INCORRECT"},
    }]
    path = tmp_path / "reviews.json"
    path.write_text(json.dumps(reviews), encoding="utf-8")
    report = causal_review_report(tmp_path, path)
    assert report["paired"]["mechanism_quality"]["candidate_better"] == 1
    assert report["paired"]["direction_quality"]["unassessable"] == 1
    assert report["economic_accuracy_verified"] is False
    reviews[0]["input_sha256"] = "c" * 64
    path.write_text(json.dumps(reviews), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatched source"):
        causal_review_report(tmp_path, path)


def v2_exposure(**changes):
    return {
        "target": "Listed steel-consuming equipment manufacturers", "target_kind": "INDUSTRY",
        "role": "BUYER", "evidence_id": "S1", "channel": "COST", "change": "INCREASE",
        "mechanism": "Equipment makers pay more for purchased steel, reducing margins.",
        "condition": "Selling prices do not immediately offset higher purchase costs.",
        **changes,
    }


def v2_conclusion(**changes):
    return {
        "target_id": "T1", "has_impact": True, "resolution": "NO_MATERIAL_OFFSET",
        "countereffect": "Existing inventory could delay higher input costs.",
        "reason": "Margins decline under the stated no-pass-through condition.",
        "magnitude": None, "magnitude_evidence_id": None, "magnitude_basis": None,
        **changes,
    }


def test_v2_evidence_and_placeholder_guards():
    from tris_market_event_intelligence.economic_impact_cli import (
        exposure_paths_v2,
        numbered_brief,
    )

    evidence = numbered_brief("Steel prices increased.\nOther news.\n")
    paths = exposure_paths_v2([v2_exposure()], evidence)
    assert paths[0]["fact_quote"] == evidence["S1"]
    assert paths[0]["contribution"] == "NEGATIVE"
    with pytest.raises(ValueError, match="unknown evidence ID"):
        exposure_paths_v2([v2_exposure(evidence_id="S99")], evidence)
    with pytest.raises(ValueError, match="explanatory sentences"):
        exposure_paths_v2([v2_exposure(mechanism="persistence")], evidence)
    with pytest.raises(ValueError, match="copied fact"):
        exposure_paths_v2([v2_exposure(mechanism="Steel prices increased.")], evidence)
    with pytest.raises(ValueError, match="exposed businesses"):
        exposure_paths_v2([v2_exposure(target="화학제품")], evidence)
    with pytest.raises(ValueError, match="duplicate target"):
        exposure_paths_v2([v2_exposure(), v2_exposure(channel="REVENUE")], evidence)


def test_v2_derived_direction_and_materiality():
    from tris_market_event_intelligence.economic_impact_cli import (
        exposure_decisions_v2,
        exposure_paths_v2,
    )

    evidence = {"S1": "Steel prices increased."}
    paths = exposure_paths_v2([v2_exposure()], evidence)
    result = exposure_decisions_v2([v2_conclusion()], paths, evidence)
    assert result[0]["assessment"]["direction"] == "NEGATIVE"
    assert result[0]["assessment"]["magnitude"] is None
    unresolved = exposure_decisions_v2([
        v2_conclusion(resolution="UNRESOLVED"),
    ], paths, evidence)
    assert unresolved[0]["assessment"]["direction"] is None
    assert unresolved[0]["assessment"]["has_impact"] is True
    with pytest.raises(ValueError, match="materiality evidence"):
        exposure_decisions_v2([v2_conclusion(magnitude="LARGE")], paths, evidence)
    with pytest.raises(ValueError, match="immateriality"):
        exposure_decisions_v2([v2_conclusion(resolution="IMMATERIAL")], paths, evidence)


def test_v2_replay_reuses_sealed_baseline(tmp_path, monkeypatch):
    from tris_market_event_intelligence import economic_impact_cli as cli

    article = {
        "articleId": 7, "bodySha256": "a" * 64, "url": "https://example.com/source",
        "publishedAt": "2026-01-01", "title": "Steel", "body": "Steel prices increased.",
    }
    summary = article["body"]
    control = {
        "article_id": 7, "body_sha256": article["bodySha256"], "summary": summary,
        "model": "gemma4:e2b", "assessments": [], "inference_attempts": 1,
        "input_sha256": cli.digest(json.dumps({
            "title": article["title"], "summary": summary,
        }, ensure_ascii=False, sort_keys=True).encode()),
    }
    previous = tmp_path / "v1"
    previous.mkdir()
    comparison = {}
    for arm in ("baseline", "candidate"):
        directory = previous / arm
        directory.mkdir()
        cli.atomic_json(directory / "7.json", control)
        cli.seal_causal_arm(directory)
        comparison[f"{arm}_manifest_sha256"] = cli.digest(
            (directory / "manifest.json").read_bytes()
        )
    cli.atomic_json(previous / "comparison.json", comparison)
    monkeypatch.setattr(cli, "verified_articles", lambda *_: ([article], {}))
    calls = []

    class Adapter:
        def chat(self, payload):
            calls.append(payload)
            response = ({"pathways": [v2_exposure()]} if len(calls) == 1
                        else {"decisions": [v2_conclusion()]})
            return {"done_reason": "stop", "message": {"content": json.dumps(response)}}

    monkeypatch.setattr(cli, "LocalAIAdapter", Adapter)
    output = tmp_path / "v2"
    cli.causal_replay(tmp_path / "db", previous, output, "gemma4:e2b")
    report = json.loads((output / "comparison.json").read_text())
    assert len(calls) == 2
    assert report["baseline_new_inference_calls"] == 0
    assert report["summary_new_inference_calls"] == 0
    assert report["baseline_manifest_sha256"] == comparison["baseline_manifest_sha256"]
    assert report["pairs"][0]["candidate"]["directional"] == 1
    assert report["economic_accuracy_verified"] is False
    assert report["market_returns_analyzed"] is False
    assert (output / "baseline" / "7.json").read_bytes() == (
        previous / "baseline" / "7.json"
    ).read_bytes()
    props = calls[0]["format"]["properties"]["pathways"]["items"]["properties"]
    assert props["evidence_id"]["enum"] == ["S1"]
    assert calls[0]["format"]["properties"]["pathways"]["maxItems"] == 3


def test_v2_original_release_brief_refuses_oversized_input(monkeypatch):
    from tris_market_event_intelligence import economic_impact_cli as cli

    monkeypatch.setattr(cli, "select_news_core", lambda body: (body, {}))
    monkeypatch.setattr(cli, "extract_release_fact_packet", lambda body: (body, True))
    with pytest.raises(ValueError, match="too large"):
        cli.original_release_brief("x" * 6001)


def test_v3_source_blocks_cover_long_input():
    from tris_market_event_intelligence.economic_impact_cli import (
        source_blocks_v3,
        source_chunks_v3,
    )

    text = "Original paragraph.\n\n" * 800
    blocks = source_blocks_v3(text)
    chunks = source_chunks_v3(blocks)
    assert len(chunks) > 1
    assert "".join(b["source_text"] for group in chunks for b in group) == text
    assert blocks[0]["start"] == 0
    assert blocks[-1]["end"] == len(text)


def v3_fact(**changes):
    return {
        "evidence_id": "B1", "subject": "producer price index", "metric": "PRODUCER_PRICE",
        "period": "MONTHLY", "value": "2.0", "change": "INCREASE", **changes,
    }


def v3_bind(text, **changes):
    from tris_market_event_intelligence.economic_impact_cli import bind_fact_v3

    block = {"text": text, "source_text": text}
    return bind_fact_v3(v3_fact(**changes), {"B1": block}, "Economic release")


def test_v3_rejects_metric_and_period_transfer():
    from tris_market_event_intelligence.economic_impact_cli import conditional_effects_v3

    fact = v3_bind("The producer price index month-on-month 2.0 increased.")
    assert fact["metric"] == "PRODUCER_PRICE"
    assert all(e["assessment"]["direction"] is None for e in conditional_effects_v3(fact))
    with pytest.raises(ValueError, match="METRIC_SUBJECT_MISMATCH"):
        v3_bind("The total output price index month-on-month 2.0 increased.",
                subject="total output price index")
    with pytest.raises(ValueError, match="VALUE_PERIOD_OR_SIGN_NOT_BOUND"):
        v3_bind("The producer price index year-on-year 2.0 increased.")
    with pytest.raises(ValueError, match="SUBJECT_NOT_IN_SOURCE_BLOCK"):
        v3_bind("The producer price index month-on-month 2.0 increased.", subject="Apple")


def test_v3_residential_price_is_not_corporate_financing_cost():
    from tris_market_event_intelligence.economic_impact_cli import conditional_effects_v3

    fact = v3_bind("Producer price index: residential electricity month-on-month 13.4 increased.",
                   subject="residential electricity", value="13.4")
    effects = conditional_effects_v3(fact)
    assert len(effects) == 1
    assert effects[0]["role"] == "SELLER"
    assert effects[0]["channel"] == "REVENUE"
    assert effects[0]["assessment"]["direction"] == "POSITIVE"
    assert effects[0]["net_direction"] is None
    assert effects[0]["assessment"]["magnitude"] is None


def test_v3_policy_rate_cost_and_lending_offsets():
    from tris_market_event_intelligence.economic_impact_cli import conditional_effects_v3

    fact = v3_bind("The Committee decided to raise the target range for the federal funds rate "
                   "by 1/4 percentage point to 3-3/4 to 4 percent.",
                   subject="federal funds rate", metric="POLICY_RATE",
                   period="EVENT", value="1/4")
    effects = conditional_effects_v3(fact)
    assert effects[0]["assessment"]["direction"] == "NEGATIVE"
    assert effects[1]["channel"] == "DISCOUNT_RATE"
    assert effects[2]["assessment"]["direction"] is None
    with pytest.raises(ValueError, match="POLICY_RATE_CHANGE_NOT_BOUND"):
        v3_bind("The Committee decided to raise the federal funds rate by 1/4 percentage point "
                "to 4 percent.", subject="federal funds rate", metric="POLICY_RATE",
                period="EVENT", value="4")


def test_v3_regulatory_action_is_not_financing_cost():
    from tris_market_event_intelligence.economic_impact_cli import conditional_effects_v3

    fact = v3_bind("Order of Prohibition against a former employee of Example Bank, effective today.",
                   subject="Example Bank", metric="REGULATORY_EVENT", period="EVENT",
                   value=None, change="UNKNOWN")
    effect = conditional_effects_v3(fact)[0]
    assert effect["assessment"]["target"] == "Example Bank"
    assert effect["channel"] == "OPERATIONAL_COMPLIANCE"
    assert effect["assessment"]["direction"] is None
    with pytest.raises(ValueError, match="REGULATORY_INSTITUTION_LINK_NOT_SUPPORTED"):
        v3_bind("Order of Prohibition issued; Example Bank mentioned separately.",
                subject="Example Bank", metric="REGULATORY_EVENT", period="EVENT",
                value=None, change="UNKNOWN")


def test_v3_bad_fact_does_not_discard_other_facts():
    from tris_market_event_intelligence.economic_impact_cli import (
        extract_facts_v3,
        source_blocks_v3,
    )

    class Adapter:
        def chat(self, payload):
            assert payload["format"]["properties"]["facts"]["maxItems"] == 4
            return {"done_reason": "stop", "message": {"content": json.dumps({
                "facts": [v3_fact(subject="Invented company"), v3_fact()],
            })}}

    article = {"articleId": 1, "bodySha256": "a" * 64, "title": "Economic release"}
    blocks = source_blocks_v3("The producer price index month-on-month 2.0 increased.")
    facts, issues, _ = extract_facts_v3(Adapter(), "gemma4:e2b", article, blocks, 1)
    assert len(facts) == 1
    assert issues == [{"chunk": 1, "row": 1, "detail": "SUBJECT_NOT_IN_SOURCE_BLOCK"}]


def test_v3_rejects_price_to_volume_and_wrong_period():
    with pytest.raises(ValueError, match="METRIC_SUBJECT_MISMATCH"):
        v3_bind("Export price index month-on-month 2.0 increased.",
                subject="Export price index", metric="EXPORT_VOLUME")
    with pytest.raises(ValueError, match="VALUE_PERIOD_OR_SIGN_NOT_BOUND"):
        v3_bind("The producer price index month-on-month 2.0 decreased.")


def test_v3_binds_distinct_korean_comparison_periods():
    text = ("생산자물가지수는 전월대비 0.2% 상승, 전년동월대비 7.7% 상승. "
            "총산출물가지수는 전월대비 0.1% 하락.")
    monthly = v3_bind(text, subject="생산자물가지수", value="0.2")
    annual = v3_bind(text, subject="생산자물가지수", value="7.7", period="ANNUAL")
    assert monthly["period"] == "MONTHLY"
    assert annual["period"] == "ANNUAL"
    with pytest.raises(ValueError, match="VALUE_PERIOD_OR_SIGN_NOT_BOUND"):
        v3_bind(text, subject="생산자물가지수", value="7.7")
    with pytest.raises(ValueError, match="METRIC_SUBJECT_MISMATCH"):
        v3_bind(text, subject="총산출물가지수", value="0.1")


def test_v3_binds_product_with_trailing_period():
    text = "생산자물가지수: 주택용전력(13.4%) 등이 올라 전월대비 1.3% 상승"
    fact = v3_bind(text, subject="주택용전력", value="13.4")
    assert fact["change"] == "INCREASE"


def test_v4_extracts_rate_change_without_model():
    from tris_market_event_intelligence.economic_impact_cli import source_facts_v4

    source = ("The Committee decided to raise       the target range for the federal funds rate by\n"
              "\n1/4percentage point    to 3-3/4to 4percent.")
    facts = source_facts_v4(source)
    assert len(facts) == 1
    fact = facts[0]
    assert (fact["metric"], fact["value"], fact["change"]) == ("POLICY_RATE", "1/4", "INCREASE")
    assert source[fact["source_start"]:fact["source_end"]] == fact["quote"]
    assert source_facts_v4("The federal funds rate is 4 percent.") == []


def test_v4_distinct_metrics_and_comparison_periods():
    from tris_market_event_intelligence.economic_impact_cli import source_facts_v4

    source = ("▣ 생산자물가지수는 전월대비 0.2%상승, 전년동월대비 7.7% 상승\n"
              "▣ 국내공급물가지수는 전월대비 보합, 전년동월대비 8.5% 상승\n"
              "▣ 총산출물가지수는 전월대비 0.1% 하락, 전년동월대비 14.7% 상승")
    facts = source_facts_v4(source)
    actual = {(f["metric"], f["period"], f["value"], f["change"]) for f in facts}
    assert actual == {
        ("PRODUCER_PRICE", "MONTHLY", "0.2", "INCREASE"),
        ("PRODUCER_PRICE", "ANNUAL", "7.7", "INCREASE"),
        ("SUPPLY_PRICE", "MONTHLY", None, "UNCHANGED"),
        ("SUPPLY_PRICE", "ANNUAL", "8.5", "INCREASE"),
        ("OUTPUT_PRICE", "MONTHLY", "0.1", "DECREASE"),
        ("OUTPUT_PRICE", "ANNUAL", "14.7", "INCREASE"),
    }


def test_v4_extracts_trade_price_not_volume():
    from tris_market_event_intelligence.economic_impact_cli import source_facts_v4

    source = ("수출물가(원화기준)는 전월대비 3.7% 하락, 전년동월대비 42.4% 상승\n"
              "수입물가(원화기준)는 전월대비 2.4% 하락, 전년동월대비 15.6% 상승\n"
              "수출물량지수는 전년동월대비 25.9% 상승\n"
              "수출물가지수 2023 2024 2025 100.1 101.2")
    facts = source_facts_v4(source)
    assert {(f["metric"], f["value"]) for f in facts} == {
        ("EXPORT_PRICE", "3.7"), ("EXPORT_PRICE", "42.4"),
        ("IMPORT_PRICE", "2.4"), ("IMPORT_PRICE", "15.6"),
        ("EXPORT_VOLUME", "25.9"),
    }


def test_v4_product_exposure_and_regulatory_link():
    from tris_market_event_intelligence.economic_impact_cli import (
        conditional_effects_v3,
        source_facts_v4,
    )

    source = ("생산자물가지수는 전월대비 0.2% 상승\n"
              "ㅇ 전력·가스·수도및폐기물 : 주택용전력(13.4%) 등이 올라 "
              "전월대비 1.3% 상승")
    facts = source_facts_v4(source)
    item = next(f for f in facts if f["subject"] == "주택용전력")
    assert item["value"] == "13.4"
    assert len(conditional_effects_v3(item)) == 1
    source = "Order of Prohibition against a former employee of Example Bank, effective today."
    fact = source_facts_v4(source)[0]
    assert fact["subject"] == "Example Bank"
    assert conditional_effects_v3(fact)[0]["channel"] == "OPERATIONAL_COMPLIANCE"


def test_v4_model_cannot_erase_facts_or_invent_target():
    from tris_market_event_intelligence.economic_impact_cli import source_analysis_v4

    class Adapter:
        def chat(self, payload):
            assert payload["format"]["properties"]["selected_ids"]["items"]["enum"] == [
                "H1", "H2", "H3",
            ]
            return {"done_reason": "stop", "message": {"content": json.dumps({
                "selected_ids": ["invented"], "explanation": "Unsupported.",
            })}}

    article = {"articleId": 7, "bodySha256": "a" * 64, "url": "https://example.com",
               "publishedAt": "2026-01-01", "title": "Rate decision"}
    brief = ("The Committee decided to raise the target range for the federal funds rate "
             "by 1/4 percentage point to 4 percent.")
    record = source_analysis_v4(Adapter(), "gemma4:e2b", article, brief)
    assert record["rule_fact_count"] == 1
    assert len(record["hypotheses"]) == 3
    assert record["assessments"] == []
    assert record["model_selection_status"] == "FAILED"
    assert record["error"] == "MODEL_SELECTION_FAILED"


def test_v4_valid_selection_stays_conditional():
    from tris_market_event_intelligence.economic_impact_cli import source_analysis_v4

    class Adapter:
        def chat(self, payload):
            return {"done_reason": "stop", "message": {"content": json.dumps({
                "selected_ids": ["H1"], "explanation": "Floating rate debt costs rise conditionally.",
            })}}

    article = {"articleId": 7, "bodySha256": "a" * 64, "url": "https://example.com",
               "publishedAt": "2026-01-01", "title": "Rate decision"}
    brief = ("The Committee decided to raise the target range for the federal funds rate "
             "by 1/4 percentage point to 4 percent.")
    record = source_analysis_v4(Adapter(), "gemma4:e2b", article, brief)
    assert record["assessments"][0]["direction"] == "NEGATIVE"
    assert record["assessments"][0]["magnitude"] is None
    assert record["model_selection_status"] == "SELECTED"
    assert record["net_direction_verified"] is False
    assert record["economic_accuracy_verified"] is False


def test_v5_currency_basis_distinguishes_equal_values_and_exposure():
    from tris_market_event_intelligence.economic_impact_cli import (
        effects_v5,
        source_facts_v4,
    )

    source = ("수출물가(원화기준)는 전월대비 3.7% 하락\n"
              "수출물가(계약통화기준)는 전월대비 3.7% 하락\n"
              "수입물가(원화기준)는 전월대비 2.4% 하락")
    facts = source_facts_v4(source, basis_aware=True)
    assert len(facts) == 3
    assert [f["measurement_basis"] for f in facts] == ["KRW", "CONTRACT_CURRENCY", "KRW"]
    first, second, third = [effects_v5(f)[0] for f in facts]
    assert first["assessment"]["direction"] == "NEGATIVE"
    assert second["assessment"]["direction"] is None
    assert third["assessment"]["direction"] == "POSITIVE"
    assert third["role"] == "BUYER"
    assert first["market_price_eligible"] is False


def test_v5_removes_index_sellers_and_contrast_prefix():
    from tris_market_event_intelligence.economic_impact_cli import (
        effects_v5,
        select_hypotheses_v5,
        source_facts_v4,
    )

    source = ("생산자물가지수는 전월대비 0.2% 상승\n"
              "ㅇ 공산품 : 화학제품(1.0%) 등이 올랐으나 컴퓨터·전자및광학기기(-1.7%) "
              "등이 내려 전월대비 보합")
    facts = source_facts_v4(source, basis_aware=True)
    assert effects_v5(facts[0]) == []
    assert {f["subject"] for f in facts} == {"생산자물가지수", "화학제품", "컴퓨터·전자및광학기기"}
    hypotheses = select_hypotheses_v5(facts)
    assert len(hypotheses) == 4
    assert all("생산자물가지수" not in h["assessment"]["target"] for h in hypotheses)


def test_v5_enforcement_caption_and_defined_institution():
    from tris_market_event_intelligence.economic_impact_cli import (
        effects_v5,
        source_facts_v4,
    )

    source = ("In the Matter of\nEXAMPLE PERSON\nA Former Teller at\n"
              "EXAMPLE BANK\nCity, State\nOrder of Prohibition")
    facts = source_facts_v4(source, basis_aware=True)
    assert len(facts) == 1
    assert facts[0]["subject"] == "EXAMPLE BANK"
    assert effects_v5(facts[0])[0]["assessment"]["direction"] is None
    source = ('Order of Prohibition. Example Bank, City, State (“Bank”) '
              'formerly employed the respondent as a teller.')
    facts = source_facts_v4(source, basis_aware=True)
    assert len(facts) == 1
    assert facts[0]["subject"] == "Example Bank"
    assert source_facts_v4("Order of Prohibition. Example Bank mentioned.", basis_aware=True) == []


def test_v5_prioritizes_current_exposure_and_keeps_alternative_basis():
    from tris_market_event_intelligence.economic_impact_cli import (
        select_hypotheses_v5,
        source_facts_v4,
    )

    source = ("수출물가(원화기준)는 전월대비 3.7% 하락, 전년동월대비 42.4% 상승\n"
              "수출물가(계약통화기준)는 전월대비 2.2% 상승\n"
              "수입물가(원화기준)는 전월대비 2.4% 하락")
    facts = source_facts_v4(source, basis_aware=True)
    assert len(facts) == 4
    selected = select_hypotheses_v5(facts)
    assert len(selected) == 2
    assert all(h["source_fact"]["period"] == "MONTHLY" for h in selected)
    assert all(h["source_fact"]["measurement_basis"] == "KRW" for h in selected)


def test_v5_model_selected_exposure_is_not_market_mapping():
    from tris_market_event_intelligence.economic_impact_cli import source_analysis_v4

    class Adapter:
        def chat(self, payload):
            assert "measurement_basis" in payload["messages"][1]["content"]
            return {"done_reason": "stop", "message": {"content": json.dumps({
                "selected_ids": ["H1"], "explanation": "Import input costs decline conditionally.",
            })}}

    article = {"articleId": 7, "bodySha256": "a" * 64, "url": "https://example.com",
               "publishedAt": "2026-01-01", "title": "Trade prices"}
    record = source_analysis_v4(Adapter(), "gemma4:e2b", article,
                                "수입물가(원화기준)는 전월대비 2.4% 하락", basis_aware=True)
    assert record["context_mode"] == "source-causal-v5"
    assert record["model_selection_status"] == "SELECTED"
    assert record["assessments"][0]["direction"] == "POSITIVE"
    assert record["market_price_eligible"] is False
    assert record["net_direction_verified"] is False


def test_v6_preceding_currency_qualifier_and_source_offsets():
    from tris_market_event_intelligence.economic_impact_cli import source_facts_v4

    source = ("수출물가(원화기준)는 전월대비 3.7% 하락\n"
              "계 약 통 화 기 준 수출물가는 전월대비 2.2% 상승, 전년동월대비 41.0% 상승\n"
              "수입물가는 전월대비 2.4% 하락")
    facts = source_facts_v4(source, basis_aware=True, source_repair=True)
    assert [f["measurement_basis"] for f in facts] == [
        "KRW", "CONTRACT_CURRENCY", "CONTRACT_CURRENCY", "UNSPECIFIED",
    ]
    assert facts[1]["quote"].startswith("계 약 통 화 기 준")
    assert all(source[f["source_start"]:f["source_end"]] == f["quote"] for f in facts)


def test_v6_source_affiliation_recovery_is_not_net_impact():
    from tris_market_event_intelligence.economic_impact_cli import source_analysis_v4

    class Adapter:
        def __init__(self):
            self.calls = 0

        def chat(self, payload):
            self.calls += 1
            if self.calls == 1:
                result = {"associations": [{
                    "window_id": "W1", "institution": "Example Savings",
                    "quote": "The respondent was employed as a teller by Example Savings.",
                }]}
            else:
                result = {"selected_ids": ["H1"], "explanation": "Affiliation only."}
            return {"done_reason": "stop", "message": {"content": json.dumps(result)}}

    article = {"articleId": 7, "bodySha256": "a" * 64, "url": "https://example.com",
               "publishedAt": "2026-01-01", "title": "Order of Prohibition"}
    brief = "The respondent was employed as a teller\nby Example Savings."
    adapter = Adapter()
    record = source_analysis_v4(adapter, "gemma4:e2b", article, brief, source_repair=True)
    assert adapter.calls == record["inference_attempts"] == 2
    assert record["facts"][0]["quote"] == brief
    assert record["assessments"][0]["target"] == "Example Savings"
    assert record["assessments"][0]["has_impact"] is None
    assert record["assessments"][0]["direction"] is None
    assert record["economic_accuracy_verified"] is False


def test_v6_rejects_invented_affiliation_and_unrelated_quote():
    from tris_market_event_intelligence.economic_impact_cli import (
        bind_regulatory_association_v6,
        regulatory_source_windows_v6,
    )

    source = "The respondent was employed as a teller by Example Savings."
    windows = regulatory_source_windows_v6("Order of Prohibition", source)
    with pytest.raises(ValueError, match="UNBOUND_INSTITUTION_OR_QUOTE"):
        bind_regulatory_association_v6({
            "window_id": "W1", "institution": "Other Bank", "quote": source,
        }, windows, source)
    with pytest.raises(ValueError, match="AFFILIATION_NOT_IN_QUOTE"):
        bind_regulatory_association_v6({
            "window_id": "W1", "institution": "Example Savings",
            "quote": "Example Savings.",
        }, windows, source)


def test_v6_mapping_reuse_never_approves_a_market_forecast():
    from tris_market_event_intelligence.economic_impact_cli import attach_existing_mappings_v6

    record = {"assessments": [{"target": "Example Savings"}, {"target": "Unknown"}]}
    attach_existing_mappings_v6(record, {"Example Savings": {"symbol": "EXAMPLE"}})
    assert record["existing_mapping_matches"][0]["symbol"] == "EXAMPLE"
    assert len(record["existing_mapping_matches"]) == 1
    assert record["market_price_eligible"] is False


# Actual failing source excerpt supplied by the operator from article 60155.
# Preserve split PDF lines, nonbreaking spaces and the legal definition syntax.
ACTUAL_AFFILIATION_EXCERPT = (
    "Order of Prohibition Issued Upon\n"
    " A Former Institution-Affiliated Party of\u00a0 Consent Pursuant to Section 8(e) of\n"
    " the Federal Deposit Insurance Act, as\n"
    " BANK OF HAWAII, \u00a0 Amended\n Honolulu, Hawaii\n"
    " of Respondent Jordan Francis L. Valenzuela\u00a0 (“Valenzuela”), "
    "a former employee and institution-\n\naffiliated party, as defined in sections "
    "3(u) and 8(b)(3) of the FDI Act, 12 U.S.C. §§ 1813(u) and\n\n"
    "1818(b)(3), of Bank of Hawaii\u00a0 (the “Bank”), a state \u00a0 member bank;\n"
    " WHEREAS, Valenzuela was employed as a universal banker at the Bank from\n"
    " November 29, 2024, until h is termination on August 12, 2025;\n"
    " WHEREAS, Valenzuela embezzled at least $17,000 from his teller drawer."
)


def test_actual_statutory_affiliation_recovers_without_ai():
    from tris_market_event_intelligence.economic_impact_cli import source_analysis_v4

    class NoCalls:
        def chat(self, payload):
            pytest.fail("Actual statutory affiliation must not require inference")

    article = {
        "articleId": 60155, "bodySha256": "a" * 64, "url": "https://example.com",
        "publishedAt": "2026-12-01", "title": (
            "Federal Reserve Board issues enforcement actions with former employee of "
            "BancFirst, former employee of Bank of Hawaii, and former employee of Frost Bank"
        ),
    }
    record = source_analysis_v4(
        NoCalls(), "gemma4:e2b", article, ACTUAL_AFFILIATION_EXCERPT, source_repair=True,
    )
    assert record["inference_attempts"] == 0
    assert record["source_association_status"] == "RECOVERED"
    assert record["model_selection_status"] == "NOT_ATTEMPTED"
    assert record["error"] == "ECONOMIC_IMPACT_UNRESOLVED"
    assert len(record["facts"]) == 1
    fact = record["facts"][0]
    assert fact["subject"] == "Bank of Hawaii"
    assert fact["quote"] == ACTUAL_AFFILIATION_EXCERPT[fact["source_start"]:fact["source_end"]]
    assert "institution-\n\naffiliated party" in fact["quote"]
    assert record["assessments"][0]["has_impact"] is None
    assert record["assessments"][0]["direction"] is None
    assert record["assessments"][0]["magnitude"] is None


def test_statutory_affiliation_does_not_cross_unrelated_clause():
    from tris_market_event_intelligence.economic_impact_cli import legal_affiliation_clauses

    assert legal_affiliation_clauses(
        "Order of Prohibition. Bank of Hawaii mentioned without affiliation."
    ) == []
    assert legal_affiliation_clauses(
        "Order of Prohibition. A former employee and institution-affiliated party, "
        "as defined in sections 3(u); another action, of Example Bank (the “Bank”)."
    ) == []


def test_actual_h4_explanation_mismatch_is_not_successful_selection():
    from tris_market_event_intelligence.economic_impact_cli import source_analysis_v4

    class Adapter:
        def chat(self, payload):
            result = {
                "selected_ids": ["H1", "H2", "H3"],
                "explanation": (
                    "H1 and H3 suggest positive revenue impacts for sellers of agricultural "
                    "products and livestock, while H2 and H4 suggest negative cost impacts "
                    "for purchasers of agricultural products and livestock."
                ),
            }
            return {"done_reason": "stop", "message": {"content": json.dumps(result)}}

    article = {"articleId": 63, "bodySha256": "a" * 64, "url": "https://example.com",
               "publishedAt": "2026-01-01", "title": "Producer prices"}
    source = ("생산자물가지수는 전월대비 0.2% 상승\n"
              "ㅇ 농림수산품 : 농산물(3.7%), 축산물(2.7%) 등이 올라 전월대비 1.0% 상승")
    record = source_analysis_v4(Adapter(), "gemma4:e2b", article, source, source_repair=True)
    assert len(record["hypotheses"]) >= 4
    assert record["facts"]
    assert record["error"] == "MODEL_EXPLANATION_MISMATCH"
    assert record["diagnostics"][-1]["ids"] == ["H4"]
    assert record["model_selection_status"] == "FAILED"
    assert record["assessments"] == []


def test_repair_failed_affiliations_reuses_other_records(tmp_path, monkeypatch):
    from tris_market_event_intelligence import economic_impact_cli as cli

    previous = tmp_path / "previous"
    baseline, candidate = previous / "baseline", previous / "candidate"
    baseline.mkdir(parents=True)
    candidate.mkdir()
    articles = []
    pairs = []
    for article_id, body in [(60155, ACTUAL_AFFILIATION_EXCERPT), (5, "Other source")]:
        article = {
            "articleId": article_id, "bodySha256": cli.digest(body.encode()),
            "title": "Original source", "body": body,
        }
        articles.append(article)
        input_hash = cli.digest(json.dumps({
            "title": article["title"], "summary": body,
        }, ensure_ascii=False, sort_keys=True).encode())
        record = {
            "article_id": article_id, "body_sha256": article["bodySha256"],
            "input_sha256": input_hash, "summary": body, "model": "gemma4:e2b",
            "context_mode": cli.SOURCE_CAUSAL_V6, "facts": [], "hypotheses": [],
            "assessments": [], "selected_ids": [],
        }
        cli.atomic_json(baseline / f"{article_id}.json", record)
        if article_id == 60155:
            record["error"] = "NO_EXPLICIT_SUPPORTED_HYPOTHESES"
        cli.atomic_json(candidate / f"{article_id}.json", record)
        pairs.append({"article_id": article_id, "candidate": {}})
    cli.seal_causal_arm(baseline)
    cli.seal_causal_arm(candidate)
    cli.atomic_json(previous / "source-review.json", {})
    cli.atomic_json(previous / "comparison.json", {
        "pairs": pairs,
        "baseline_manifest_sha256": cli.digest((baseline / "manifest.json").read_bytes()),
        "candidate_manifest_sha256": cli.digest((candidate / "manifest.json").read_bytes()),
    })
    monkeypatch.setattr(cli, "verified_articles", lambda *_: (articles, {}))
    output = tmp_path / "repaired"
    cli.repair_failed_affiliations(tmp_path / "news.sqlite3", previous, output)
    report = json.loads((output / "comparison.json").read_text())
    assert report["new_inference_calls"] == 0
    assert report["recovered_source_associations"] == 1
    assert report["reused_candidate_records"] == 1
    assert (output / "candidate/5.json").read_bytes() == (candidate / "5.json").read_bytes()
    assert (output / "baseline/manifest.json").read_bytes() == (baseline / "manifest.json").read_bytes()
    repaired = json.loads((output / "candidate/60155.json").read_text())
    assert repaired["facts"][0]["subject"] == "Bank of Hawaii"
    assert repaired["error"] == "ECONOMIC_IMPACT_UNRESOLVED"
    assert json.loads((candidate / "60155.json").read_text())["facts"] == []


def test_pilot_existing_universe_geographic_and_regulatory_boundaries():
    from tris_market_event_intelligence.economic_impact_cli import existing_instrument_options

    article = {"source": "bok_ppi", "url": "https://www.bok.or.kr/example",
               "title": "2026년 9월 생산자물가지수(잠정)", "body": "농산물 가격"}
    options = existing_instrument_options(article, [{"metric": "PRODUCER_PRICE"}], {})
    assert {o["symbol"] for o in options} == {"^KS11", "^KQ11"}
    article.update(source="fed_monetary", url="https://www.federalreserve.gov/example",
                   title="Federal Reserve issues FOMC statement")
    options = existing_instrument_options(article, [{"metric": "POLICY_RATE"}], {})
    assert len(options) == 6
    assert all(o["market"] in {"XNAS", "XNYS"} for o in options)
    article.update(title="Former employee of BancFirst, Bank of Hawaii, Frost Bank",
                   body=ACTUAL_AFFILIATION_EXCERPT)
    options = existing_instrument_options(
        article, [{"metric": "REGULATORY_EVENT", "subject": "Bank of Hawaii"}], {},
    )
    assert options == []


def test_pilot_separates_economic_and_market_direction_and_rejects_bad_ids():
    from tris_market_event_intelligence.economic_impact_cli import bind_instrument_pilot

    options = [{"id": "M2", "name": "US technology stocks", "symbol": "XLK",
                "mappingKind": "SECTOR_ETF_PROXY"}]
    facts = [{"evidence_id": "F1", "metric": "POLICY_RATE", "quote": "raise by 1/4 percentage point"}]
    row = {"instrument_id": "M2", "fact_id": "F1", "economic_direction": "NEGATIVE",
           "mechanism": "Discount-rate sensitivity", "countereffect": "Expected move may be priced in",
           "market_direction": "UP", "market_reason": "Possible relief if less hawkish than feared"}
    economic, forecasts = bind_instrument_pilot({"candidates": [row]}, options, facts)
    assert economic[0]["model_net_direction_unverified"] == "NEGATIVE"
    assert economic[0]["magnitude"] is None
    assert forecasts[0]["direction"] == "UP"
    assert bind_instrument_pilot({"candidates": []}, options, facts) == ([], [])
    with pytest.raises(ValueError, match="UNBOUND_OR_DUPLICATE"):
        bind_instrument_pilot({"candidates": [{**row, "fact_id": "F99"}]}, options, facts)
    with pytest.raises(ValueError, match="UNBOUND_OR_DUPLICATE"):
        bind_instrument_pilot({"candidates": [row, row]}, options, facts)


def test_pilot_uses_all_facts_not_old_h1_h3_selection():
    from tris_market_event_intelligence import economic_impact_cli as cli

    source = ("생산자물가지수는 전월대비 0.2% 상승\n"
              "ㅇ 농림수산품 : 농산물(3.7%), 축산물(2.7%) 등이 올라 전월대비 1.0% 상승")
    article = {
        "articleId": 63, "bodySha256": cli.digest(source.encode()),
        "source": "bok_ppi", "url": "https://www.bok.or.kr/example",
        "title": "2026년 9월 생산자물가지수(잠정)", "body": source,
        "publishedAt": "2026-09-01T08:00:00+09:00", "detectedAt": "2026-09-01T09:00:00+09:00",
    }
    facts = cli.source_facts_v4(source, basis_aware=True, source_repair=True)
    record = {
        "body_sha256": article["bodySha256"], "summary": source, "facts": facts,
        "input_sha256": cli.digest(json.dumps({
            "title": article["title"], "summary": source,
        }, ensure_ascii=False, sort_keys=True).encode()),
        "selected_ids": ["H1", "H2", "H3"],
        "model_explanation_unverified": "H1 H2 H3 H4",
    }
    prepared = cli.instrument_pilot_input(article, record, {})
    assert prepared["packet"]["facts"] == facts
    assert "selected_ids" not in prepared["packet"]
    assert "model_explanation_unverified" not in prepared["packet"]
    with pytest.raises(ValueError, match="Prior fact source binding mismatch"):
        cli.instrument_pilot_input(article, {
            **record, "facts": [{**facts[0], "quote": "invented"}],
        }, {})


def test_pilot_no_regulatory_proxy_does_not_call_model():
    from tris_market_event_intelligence.economic_impact_cli import infer_instrument_pilot

    class NoCalls:
        def chat(self, payload):
            pytest.fail("Missing direct issuer mapping must not trigger inference")

    article = {"articleId": 60155, "bodySha256": "a" * 64, "rawSha256": "a" * 64,
               "packet": {"instruments": [], "facts": [{"metric": "REGULATORY_EVENT"}]}}
    economic, market = infer_instrument_pilot(NoCalls(), "gemma4:e2b", article, "b" * 64)
    assert economic["status"] == market["status"] == "NO_EXISTING_INSTRUMENT"
    assert market["inferenceAttempts"] == 0
    assert market["forecasts"] == []


def test_pilot_evaluation_refuses_unsealed_or_changed_records(tmp_path, monkeypatch):
    from tris_market_event_intelligence import autonomous_continuous_learning_cli as engine
    from tris_market_event_intelligence import economic_impact_cli as cli
    from tris_market_event_intelligence import source_integrity_research_cli as integrity

    def forbidden(*args):
        pytest.fail("Prices cannot be read before artifact validation")

    monkeypatch.setattr(integrity, "score_pilot", forbidden)
    with pytest.raises(ValueError):
        cli.evaluate_instrument_pilot(tmp_path, tmp_path / "prices.csv")
    plan = engine.seal(tmp_path / "plan.json", {
        "policy": cli.INSTRUMENT_PILOT,
        "selected": [{"articleId": 5, "packet": {"instruments": []}}],
    })
    economic = engine.seal(tmp_path / "economic-drafts.json", {
        "planSha256": plan["recordSha256"], "records": [],
    })
    assert economic["records"] == []
    engine.seal(tmp_path / "market-forecasts.json", {
        "planSha256": plan["recordSha256"], "records": [],
    })
    with pytest.raises(ValueError, match="Incomplete pilot record coverage"):
        cli.evaluate_instrument_pilot(tmp_path, tmp_path / "prices.csv")


# Actual historical instrument pilot labels from the operator's sealed result
# at 6b20477. Do not recompute thresholds or relabel the model output.
ACTUAL_PILOT_LABELS = (
    (100, "^KS11", "XKRX", "bok_all", 1, "NEUTRAL", "NEUTRAL", "DOWN", "2026-09-16", "2026-09-17"),
    (100, "^KS11", "XKRX", "bok_all", 5, "NEUTRAL", "UP", "UP", "2026-09-16", "2026-09-23"),
    (100, "^KQ11", "XKRX", "bok_all", 1, "NEUTRAL", "UP", "UP", "2026-09-16", "2026-09-17"),
    (100, "^KQ11", "XKRX", "bok_all", 5, "NEUTRAL", "UP", "DOWN", "2026-09-16", "2026-09-23"),
    (5, "^GSPC", "XNYS", "fed_monetary", 1, "DOWN", "UP", "UP", "2026-09-17", "2026-09-18"),
    (5, "^GSPC", "XNYS", "fed_monetary", 5, "DOWN", "UP", "UP", "2026-09-17", "2026-09-24"),
    (5, "XLF", "XNYS", "fed_monetary", 1, "DOWN", "NEUTRAL", "DOWN", "2026-09-17", "2026-09-18"),
    (5, "XLF", "XNYS", "fed_monetary", 5, "DOWN", "DOWN", "DOWN", "2026-09-17", "2026-09-24"),
    (63, "^KS11", "XKRX", "bok_all", 1, "UNCERTAIN", "UP", "UP", "2026-10-22", "2026-10-23"),
    (63, "^KS11", "XKRX", "bok_all", 5, "UNCERTAIN", "UP", "UP", "2026-10-22", "2026-10-29"),
    (63, "^KQ11", "XKRX", "bok_all", 1, "NEUTRAL", "DOWN", "DOWN", "2026-10-22", "2026-10-23"),
    (63, "^KQ11", "XKRX", "bok_all", 5, "NEUTRAL", "DOWN", "DOWN", "2026-10-22", "2026-10-29"),
)


def actual_pilot_label_rows():
    keys = ("articleId", "symbol", "market", "source", "horizon", "prediction",
            "actualDirection", "relativeActualDirection", "entryDay", "exitDay")
    return [
        {**dict(zip(keys, values, strict=True)),
         "timing": "HISTORICAL_STORED_PUBLICATION_UNVERIFIED", "status": "SCORED"}
        for values in ACTUAL_PILOT_LABELS
    ]


def test_actual_instrument_pilot_metrics_include_all_twelve_rows():
    from tris_market_event_intelligence.economic_impact_cli import instrument_pilot_metrics
    from tris_market_event_intelligence.source_integrity_research_cli import pilot_metrics

    rows = actual_pilot_label_rows()
    assert sum(m["forecastPairs"] for m in pilot_metrics(rows).values()) == 0
    metrics = instrument_pilot_metrics(rows)
    overall = metrics["overall"]
    assert overall["forecastPairs"] == overall["scored"] == 12
    assert overall["decided"] == 10
    assert overall["abstained"] == 2
    assert overall["decisionCoverage"] == pytest.approx(10 / 12)
    for h in ("H1", "H5"):
        group = metrics["byHorizon"][h]
        assert group["scored"] == 6
        assert group["decided"] == 5
        assert group["abstained"] == 1
        assert group["absolute"]["correct"] == group["relative"]["correct"] == 1
        assert group["absolute"]["accuracy"] == group["relative"]["accuracy"] == 0.2
        assert group["absolute"]["hitRateIncludingAbstentions"] == pytest.approx(1 / 6)
        assert metrics["byTimingAndHorizon"][
            f"HISTORICAL_STORED_PUBLICATION_UNVERIFIED:{h}"
        ] == group
    neutral = metrics["byPrediction"]["NEUTRAL"]
    assert neutral["decided"] == 6
    assert neutral["absolute"]["correct"] == 1
    assert neutral["relative"]["correct"] == 0
    assert metrics["byPrediction"]["UNCERTAIN"]["absolute"]["accuracy"] is None
    assert metrics["byPrediction"]["DOWN"]["relative"]["correct"] == 2


def test_instrument_pilot_metrics_preserve_missing_price_and_abstention():
    from tris_market_event_intelligence.economic_impact_cli import instrument_pilot_metrics

    rows = actual_pilot_label_rows()[:1]
    rows.append({**rows[0], "horizon": 5, "status": "UNAVAILABLE_WINDOW",
                 "actualDirection": None, "relativeActualDirection": None,
                 "entryDay": None, "exitDay": None})
    metrics = instrument_pilot_metrics(rows)
    assert metrics["overall"]["forecastPairs"] == 2
    assert metrics["overall"]["scored"] == metrics["overall"]["decided"] == 1
    assert metrics["overall"]["unscored"] == 1
    assert metrics["byHorizon"]["H5"]["absolute"]["accuracy"] is None
    assert instrument_pilot_metrics([])["overall"]["absolute"]["accuracy"] is None


def test_instrument_pilot_audit_repairs_metrics_without_new_prices_or_forecasts(tmp_path, monkeypatch):
    from tris_market_event_intelligence import autonomous_continuous_learning_cli as engine
    from tris_market_event_intelligence import economic_impact_cli as cli
    from tris_market_event_intelligence import source_integrity_research_cli as integrity

    def forbidden(*args, **kwargs):
        pytest.fail("Audit must not read prices or run inference")

    monkeypatch.setattr(integrity, "score_pilot", forbidden)
    monkeypatch.setattr(cli, "LocalAIAdapter", forbidden)
    rows = actual_pilot_label_rows()
    selected, forecasts, economics = [], [], []
    for article_id in (100, 5, 63):
        subset = [r for r in rows if r["articleId"] == article_id and r["horizon"] == 1]
        options = [{"symbol": r["symbol"], "market": r["market"]} for r in subset]
        selected.append({
            "articleId": article_id, "source": subset[0]["source"], "timing": subset[0]["timing"],
            "packet": {"instruments": options},
        })
    plan = engine.seal(tmp_path / "plan.json", {"policy": cli.INSTRUMENT_PILOT, "selected": selected})
    for article in selected:
        article_id = article["articleId"]
        identity = {"articleId": article_id, "planSha256": plan["recordSha256"]}
        subset = [r for r in rows if r["articleId"] == article_id and r["horizon"] == 1]
        forecasts.append(engine.seal(tmp_path / "market" / f"{article_id}.json", {
            "identity": identity, "forecasts": [
                {"instrument": inst, "direction": row["prediction"]}
                for inst, row in zip(article["packet"]["instruments"], subset, strict=True)
            ],
        }))
        economics.append(engine.seal(tmp_path / "economic" / f"{article_id}.json", {
            "identity": identity, "candidates": [],
        }))
    market = engine.seal(tmp_path / "market-forecasts.json", {
        "planSha256": plan["recordSha256"], "records": forecasts, "evaluationPricesRead": False,
    })
    engine.seal(tmp_path / "economic-drafts.json", {
        "planSha256": plan["recordSha256"], "records": economics,
    })
    evaluation = {"rows": rows, "metrics": integrity.pilot_metrics(rows),
                  "pricesSha256": "a" * 64, "marketReturnsAnalyzed": True}
    engine.seal(tmp_path / "market-evaluation.json", {
        "policy": cli.INSTRUMENT_PILOT, "planSha256": plan["recordSha256"],
        "forecastSha256": market["recordSha256"], "evaluation": evaluation,
    })
    paths = [tmp_path / name for name in ("plan.json", "market-forecasts.json",
                                         "economic-drafts.json", "market-evaluation.json")]
    original = [p.read_bytes() for p in paths]
    cli.audit_instrument_pilot(tmp_path)
    cli.audit_instrument_pilot(tmp_path)
    assert [p.read_bytes() for p in paths] == original
    audit = engine.read(tmp_path / "market-metrics-audit-v2.json")
    assert audit["omittedRowsInLegacyMetrics"] == 12
    assert audit["newInferenceCalls"] == audit["newPriceReads"] == 0
    assert audit["metrics"]["overall"]["absolute"]["accuracy"] == 0.2
    with pytest.raises(ValueError, match="Incomplete evaluation row coverage"):
        cli.validate_instrument_evaluation_rows(plan, market, {**evaluation, "rows": rows[:-1]})
    with pytest.raises(ValueError, match="differs from sealed forecast"):
        cli.validate_instrument_evaluation_rows(plan, market, {
            **evaluation, "rows": [{**rows[0], "prediction": "UP"}, *rows[1:]],
        })
