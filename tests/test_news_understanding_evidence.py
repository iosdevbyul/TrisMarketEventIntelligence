"""Test from fictional source fields; no captured articles in fixtures."""

from __future__ import annotations

import json

import httpx
import pytest

from tris_market_event_intelligence.events import extract_policy_event
from tris_market_event_intelligence.gemma_original_article_batch_cli import AnswerError, ask_gemma
from tris_market_event_intelligence.news_understanding_evidence import form4_facts, source_facts

FORM = "/ownershipDocument/documentType: 4"
TX = "/ownershipDocument/nonDerivativeTable/nonDerivativeTransaction/"
HOLD = "/ownershipDocument/nonDerivativeTable/nonDerivativeHolding/"


def tx(code, side, kind="Common Stock Class C", qty="25"):
    fields = {
        "securityTitle/value": kind,
        "transactionCoding/transactionCode": code,
        "transactionAmounts/transactionAcquiredDisposedCode/value": side,
        "transactionAmounts/transactionShares/value": qty,
        "postTransactionAmounts/sharesOwnedFollowingTransaction/value": "250",
        "ownershipNature/directOrIndirectOwnership/value": "I",
    }
    return "\n".join(f"{TX}{key}: {value}" for key, value in fields.items())


@pytest.mark.parametrize(("code", "side", "expected"), [
    ("P", "A", "PURCHASE"), ("S", "D", "SALE"), ("A", "A", "GRANT_OR_AWARD"),
    ("F", "D", "DELIVERY_OR_WITHHOLDING"), ("S", "A", "UNKNOWN"),
    ("J", "A", "UNKNOWN"), ("P", "", "UNKNOWN"),
])
def test_transaction_code_cannot_be_guessed_from_side(code, side, expected):
    [result] = form4_facts(FORM + "\n" + tx(code, side), source="sec_filing_123")
    assert result["kind"] == expected
    assert result["ownership"] == "I"
    assert result["security"] == "Common Stock Class C"
    assert result["shares"] == "25"
    assert result["postTransactionShares"] == "250"


def test_multiple_transactions_do_not_inherit_related_holding_or_other_transaction():
    body = "\n".join([
        FORM, tx("S", "D"),
        HOLD + "securityTitle/value: Units",
        HOLD + "postTransactionAmounts/sharesOwnedFollowingTransaction/value: 99999",
        tx("A", "A", "RSU", "1.750"),
    ])
    actual = form4_facts(body, source="sec_filing_123")
    assert [(r["kind"], r["security"], r["shares"]) for r in actual] == [
        ("SALE", "Common Stock Class C", "25"), ("GRANT_OR_AWARD", "RSU", "1.750"),
    ]
    assert all("99999" not in r.values() for r in actual)
    assert not form4_facts(body, source="media")
    assert not form4_facts(body, source="sec_filing_123", truncated=True)


def test_same_transaction_field_conflict_yields_no_structured_facts():
    body = FORM + "\n" + tx("S", "D") + "\n" + TX + "transactionCoding/transactionCode: P"
    assert not form4_facts(body, source="sec_filing_123")


def test_existing_official_bp_extractor_preserves_input_and_separates_forecast():
    actual = extract_policy_event(
        "fed_monetary", "Federal Reserve raised policy rates by 25 bp.", None,
    )
    alt = extract_policy_event(
        "fed_monetary", "Federal Reserve raised policy rates by 0.25 percentage points.", None,
    )
    forecast = extract_policy_event(
        "fed_monetary", "Economists expect a policy rate increase of 25 bp.", None,
    )
    assert actual.status == alt.status == "VERIFIED"
    assert actual.change_basis_points == alt.change_basis_points == 25
    assert "25 bp" in actual.evidence and "0.25 percentage points" in alt.evidence
    assert forecast.status == "CANDIDATE" and forecast.change_basis_points is None


def test_prompt_has_source_bound_sec_facts_and_bp_attribution_guidance():
    requests = []

    def response(request):
        payload = json.loads(request.content)
        requests.append(payload)
        return httpx.Response(200, json={"message": {"content": json.dumps(
            {"summary": "A source-bound review", "limitations": "None", "impacts": []},
        )}})

    body = FORM + "\n" + tx("S", "D")
    with httpx.Client(transport=httpx.MockTransport(response)) as client:
        answer = ask_gemma(client, "gemma4:e2b", {
            "article": {"source": "sec_filing_123", "title": "Filing", "url": "https://www.sec.gov/"},
            "body": body, "bodyTruncated": False,
        })
        with pytest.raises(AnswerError, match="NO_USABLE_EVIDENCE"):
            ask_gemma(client, "gemma4:e2b", {
                "article": {"url": "https://view.asiae.co.kr/article/test"},
                "body": "함께 보면 좋은 기사 A B C 새로보기", "bodyTruncated": False,
            })
    assert len(requests) == 1
    messages = requests[0]["messages"]
    assert "25 bp is 0.25" in messages[0]["content"]
    assert "A forecast being announced" in messages[0]["content"]
    user = json.loads(messages[1]["content"])
    assert user["form4Facts"][0]["kind"] == "SALE"
    assert all(x["text"] in body for x in user["evidence"])
    assert answer["impacts"] == []



def test_large_form_keeps_all_rows_in_authoritative_summary_despite_model_omission():
    payloads = []
    header = [
        FORM.replace(": 4", ": 4/A "),
        "/ownershipDocument/issuer/issuerName: Example Widgets",
        "/ownershipDocument/reportingOwner/reportingOwnerId/rptOwnerName: Example Reporter",
    ]
    body = "\r\n".join([*header, *(
        tx(code, side, qty=str(n)) for n, (code, side) in enumerate(
            [("F", "D"), ("P", "A"), ("A", "A"), ("G", "D"), *(("S", "D") for _ in range(6))], 1,
        )
    )])

    def response(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": json.dumps(
            {"summary": "The company bought one share.", "limitations": "", "impacts": []},
        )}})

    with httpx.Client(transport=httpx.MockTransport(response)) as client:
        answer = ask_gemma(client, "gemma4:e2b", {
            "article": {"source": "sec_filing_123"}, "body": body, "bodyTruncated": False,
        })
    observed = answer["_newsUnderstanding"]
    facts = observed["sourceFacts"]
    assert observed["modelSummary"] == "The company bought one share."
    assert observed["summaryOrigin"] == "SOURCE_FACTS"
    assert facts["issuer"] == "Example Widgets"
    assert facts["reportingPerson"] == "Example Reporter"
    assert len(facts["transactions"]) == facts["transactionCount"] == 10
    assert "공시 거래 10건" in answer["summary"]
    assert "1. 행사가격 또는 세금 충당용 인도·원천징수" in answer["summary"]
    assert "4. 거래 유형 미확인" in answer["summary"]
    assert "10. 매도" in answer["summary"]
    assert len(json.loads(payloads[0]["messages"][1]["content"])["form4Facts"]) == 8


def test_empty_owner_multiple_owners_missing_quantities_and_truncation_stay_unknown():
    body = "\n".join([
        FORM, "/ownershipDocument/reportingOwner/reportingOwnerId/rptOwnerName:",
        "/ownershipDocument/reportingOwner/reportingOwnerId/rptOwnerName: Example",
        tx("F", "D", qty="not reported"),
    ])
    facts = source_facts(body, source="sec_filing_123", truncated=False)
    assert facts["reportingPerson"] is None
    assert "shares" not in facts["transactions"][0]
    assert facts["transactions"][0]["postTransactionShares"] == "250"
    assert source_facts(body, source="sec_filing_123", truncated=True)["kind"] == (
        "FORM4_REVIEW_REQUIRED"
    )


def test_survey_percentages_are_source_bound_and_not_inferred_to_share_a_population():
    original = (
        "이번 설문조사는 등록 유권자 800명을 대상으로 실시했다. 조사에서 서비스를 쓰는 "
        "응답자는 52.5%였다. 1년 전 조사(40.5%)보다 12%포인트 높다. "
        "개발을 늦추자는 응답자는 전체의 42%였다. 1년 전 조사(41%)보다 "
        "13%포인트 높다. 서비스를 쓰는 사람 중 7%는 매일 쓴다."
    )
    facts = source_facts(original, source="news", truncated=False)
    assert facts["kind"] == "SURVEY_EXCERPTS"
    measurements = facts["measurements"]
    assert [i["comparisonStatus"] for i in measurements if "comparisonStatus" in i] == [
        "MATCHING_NEIGHBOUR", "BASIS_UNRESOLVED",
    ]
    assert measurements[1]["basisStatement"]["text"].endswith("52.5%였다.")
    assert measurements[-1]["text"] == "서비스를 쓰는 사람 중 7%는 매일 쓴다."
    assert all(original[x["start"]:x["end"]] == x["text"]
               for x in measurements + facts["reportedSamples"])
    assert measurements[1]["numbers"][-1] == {"value": "12", "unit": "PERCENTAGE_POINT"}


def test_survey_data_in_truncated_tail_is_not_used_for_a_fact():
    original = "설문조사가 있었다. 응답자의 20%는 찬성했다. 50%는 반대 문장이 잘리"
    assert not source_facts(original, source="news", truncated=True)
    assert source_facts(original+"며 끝났다.", source="news", truncated=False)["kind"] == (
        "SURVEY_EXCERPTS"
    )


def test_event_qualifiers_pin_exact_source_without_inventing_a_policy_status():
    body = (
        "The agency cleared a trial plan in October. The team intends a new study in April. "
        "It has not yet enrolled participants."
    )
    facts = source_facts(body, source="news", truncated=False)
    assert facts["kind"] == "EVENT_EXCERPTS"
    assert len(facts["statements"]) == 3
    assert all(body[row["start"]:row["end"]] == row["text"] for row in facts["statements"])
    assert all("status" not in row for row in facts["statements"])



def test_wrong_survey_model_summary_does_not_replace_authoritative_population_text():
    text = (
        "이번 설문조사는 성인 900명을 대상으로 실시했다. 조사에서 응답자의 43%는 찬성했다. "
        "기술을 이미 쓰는 사람 중 반대는 9%였다."
    )
    hallucination = "기술을 쓰는 사람 중 43%가 반대했다."

    def response(_request):
        return httpx.Response(200, json={"message": {"content": json.dumps(
            {"summary": hallucination, "limitations": "", "impacts": []},
        )}})

    with httpx.Client(transport=httpx.MockTransport(response)) as client:
        result = ask_gemma(client, "gemma4:e2b", {
            "article": {"source": "news"}, "body": text, "bodyTruncated": False,
        })
    assert result["_newsUnderstanding"]["modelSummary"] == hallucination
    assert "응답자의 43%는 찬성했다" in result["summary"]
    assert "기술을 이미 쓰는 사람 중 반대는 9%" in result["summary"]
    assert hallucination not in result["summary"]
