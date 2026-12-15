"""Test from fictional source fields; no captured articles in fixtures."""

from __future__ import annotations

import json

import httpx
import pytest

from tris_market_event_intelligence.events import extract_policy_event
from tris_market_event_intelligence.gemma_original_article_batch_cli import AnswerError, ask_gemma
from tris_market_event_intelligence.news_understanding_evidence import form4_facts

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
