"""Test from fictional source fields; no captured articles in fixtures."""

from __future__ import annotations

import json

import httpx
import pytest

from tris_market_event_intelligence.events import extract_policy_event
from tris_market_event_intelligence.gemma_original_article_batch_cli import AnswerError, ask_gemma
from tris_market_event_intelligence.news_content_quality import (
    classify,
    without_related_article_rails,
)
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
        "BASIS_UNRESOLVED", "BASIS_UNRESOLVED",
    ]
    assert "basisStatement" not in measurements[1]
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


@pytest.mark.parametrize(("old_population", "old_metric", "direction", "expected"), [
    ("adult commuters", "favored lower ferry fares", "higher", "SOURCE_IDENTIFIED_BASIS"),
    ("student commuters", "favored lower ferry fares", "higher", "BASIS_UNRESOLVED"),
    ("adult commuters", "favored longer bike lanes", "higher", "BASIS_UNRESOLVED"),
    ("adult commuters", "favored lower ferry fares", "lower", "BASIS_UNRESOLVED"),
])
def test_survey_requires_explicit_same_question_and_population(old_population, old_metric,
                                                              direction, expected):
    book = (
        "A poll surveyed adult commuters. The survey repeated several questions. "
        "Among adult commuters, 58% favored lower ferry fares. "
        f"Last year, among {old_population}, 48% {old_metric}; "
        f"the current rate is 10 percentage points {direction}."
    )
    facts = source_facts(book, source="news", truncated=False)
    current, before = facts["measurements"]
    assert before["comparisonStatus"] == expected
    if expected == "SOURCE_IDENTIFIED_BASIS":
        assert before["basisStatement"]["text"] == current["text"]
        assert before["priorPeriodText"] == "Last year"
    else:
        assert "basisStatement" not in before
    assert book[before["start"]:before["end"]] == before["text"]


def test_krw_extracts_explicit_source_scale_compounds_and_decimals_only():
    body = (
        "재단은 계획을 확정했다. 전체 사업비는 2조 3,405억 6천2백만 900원이다. "
        "소액 사업에는 1억2천만원과 1.75억 원을 책정했다. 950원은 건별 수수료다. "
        "달러 2백만과 32%, 1,20억원, 6억원원, 3억 2억 원은 별개 표기다. "
        "과거 6.4%는 비교 값이다."
    )
    facts = source_facts(body, source="news", truncated=False)
    assert facts["kind"] == "KRW_EXCERPTS"
    amounts = [(span, value) for span in facts["statements"] for value in span["amounts"]]
    assert [(value["text"], value["amountWon"]) for _, value in amounts] == [
        ("2조 3,405억 6천2백만 900원", "2340562000900"), ("1억2천만원", "120000000"),
        ("1.75억 원", "175000000.00"), ("950원", "950"),
    ]
    for span, value in amounts:
        assert value["currency"] == "KRW"
        assert body[span["start"]:span["end"]] == span["text"]
        assert span["text"][value["start"]:value["end"]] == value["text"]


def test_unrelated_plain_amount_and_percent_do_not_trigger_krw_summary():
    body = "영화관 표는 9000원이고 관객의 60%가 좌석을 고를 수 있다. 다음달에는 재검토할 계획이다."
    facts = source_facts(body, source="news", truncated=False)
    assert facts.get("kind") != "KRW_EXCERPTS"


@pytest.mark.parametrize(("model_amount", "origin"), [
    ("₩23 billion", "SOURCE_FACTS"),
    ("57 billion won", "SOURCE_FACTS"),
    ("57 billion South Korean won", "SOURCE_FACTS"),
    ("310억 원", "SOURCE_FACTS"),
    ("KRW 3.1 billion", "MODEL"),
    ("5.7 billion won", "MODEL"),
    ("31억 원", "MODEL"),
    ("currency not stated", "MODEL"),
])
def test_unverified_krw_output_falls_back_to_exact_source_and_plan(model_amount, origin):
    text = (
        "새빛재단은 교육을 위한 기금 계획을 발표했다. "
        "기금 계획에는 나래사 31억 원과 지음사 57억원의 지원 계획이 포함됐다. "
        "이사회에서 승인할 예정이다."
    )
    draft = f"The plan reports {model_amount}."
    logged = []

    def response(request):
        logged.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": json.dumps(
            {"summary": draft, "limitations": "", "impacts": []},
        )}})

    with httpx.Client(transport=httpx.MockTransport(response)) as client:
        result = ask_gemma(client, "gemma4:e2b", {
            "article": {"source": "news"}, "body": text, "bodyTruncated": False,
        })
    assert result["_newsUnderstanding"]["modelSummary"] == draft
    assert result["_newsUnderstanding"]["summaryOrigin"] == origin
    if origin == "SOURCE_FACTS":
        assert model_amount not in result["summary"]
        assert "나래사 31억 원과 지음사 57억원" in result["summary"]
        assert "승인할 예정이다" in result["summary"]
    else:
        assert result["summary"] == draft
    payload = json.loads(logged[0]["messages"][1]["content"])
    assert all(x in text for x in payload["literalNumericStatements"])


def test_mock_application_excerpts_keep_subgroup_whole_pool_and_years_but_not_admissions():
    text = (
        "2025·2026학년도 모의 지원 데이터를 집계했다. "
        "의학 계열 모의 지원 건수는 2025학년도 225건에서 2026학년도 270건으로 20% 늘었다. "
        "전체 정시 모의지원은 같은 기간 2600건에서 2730건으로 5% 늘었다. "
        "현재 실제 선발 정원은 의학계열 30명이다. 옆 대학의 실제 지원 건수는 520건이었다."
    )
    hallucination = "전체 실제 등록이 225건에서 270건으로 20% 늘었다."

    def response(_request):
        return httpx.Response(200, json={"message": {"content": json.dumps(
            {"summary": hallucination, "limitations": "", "impacts": []},
        )}})

    with httpx.Client(transport=httpx.MockTransport(response)) as client:
        result = ask_gemma(client, "gemma4:e2b", {
            "article": {"source": "news"}, "body": text, "bodyTruncated": False,
        })
    facts = result["_newsUnderstanding"]["sourceFacts"]
    assert facts["kind"] == "MOCK_APPLICATION_EXCERPTS"
    assert result["_newsUnderstanding"]["modelSummary"] == hallucination
    assert result["_newsUnderstanding"]["summaryOrigin"] == "SOURCE_FACTS"
    assert "의학 계열 모의 지원 건수는 2025학년도 225건에서 2026학년도 270건으로 20%" in result["summary"]
    assert "전체 정시 모의지원은 같은 기간 2600건에서 2730건으로 5%" in result["summary"]
    assert "정원은" not in result["summary"] and "520건" not in result["summary"]
    assert all(text[x["start"]:x["end"]] == x["text"] for x in facts["statements"])


def test_generic_adjacent_application_rates_are_not_given_mock_scope():
    text = "지난해 모의지원에 80명이 참가했다. 실제 지원 인원은 150명으로 20% 줄어들었다."
    facts = source_facts(text, source="news", truncated=False)
    assert facts.get("kind") != "MOCK_APPLICATION_EXCERPTS"


def test_krw_ranges_and_truncated_trailing_money_do_not_become_verified_amounts():
    body = (
        "정정한 예산은 -18억 원이다. 목표 범위는 3 ~ 7억 원으로 발표했다. "
        "추가 금액 25억 원은 최종 선"
    )
    facts = source_facts(body, source="news", truncated=True)
    assert facts["kind"] == "KRW_EXCERPTS"
    amounts = [value for span in facts["statements"] for value in span["amounts"]]
    assert [(value["text"], value["amountWon"]) for value in amounts] == [
        ("-18억 원", "-1800000000"),
    ]


ZDNET_EXAMPLE = "https://zdnet.co.kr/view/?no=20251118120000"
SYNTHETIC_RAIL = (
    "관련기사 공방 매출 71% 증가 2025.10.18"
    " 체육관 이용료 29% 인상 2025.11.17"
    " 시립병원 환기 설비 교체 2025.10.22"
    " 오케스트라 신규 단원 모집 2025.09.12"
)


def test_inline_rail_is_excluded_from_model_and_grounded_summary_but_offsets_match_raw():
    original_before = "시설마다 관련기사 링크를 인용했다. 설문조사에서 응답자 84%는 주말을 택했다. "
    original_after = " 이 설문조사에서 응답자 16%는 평일을 택했다. 후속 연구는 아직 예정이다."
    raw = original_before + SYNTHETIC_RAIL + original_after
    clean = without_related_article_rails(raw, url=ZDNET_EXAMPLE)
    assert (clean[:len(original_before)], clean[-len(original_after):]) == (
        original_before, original_after,
    )
    assert len(clean) == len(raw)
    assert "71%" not in clean and "29%" not in clean
    assert without_related_article_rails(clean, url=ZDNET_EXAMPLE) == clean
    bodies = []

    def response(request):
        bodies.append(json.loads(json.loads(request.content)["messages"][1]["content"]))
        return httpx.Response(200, json={"message": {"content": json.dumps(
            {"summary": "주말과 평일 수치를 비교했다.", "limitations": "", "impacts": []},
        )}})

    with httpx.Client(transport=httpx.MockTransport(response)) as client:
        result = ask_gemma(client, "gemma4:e2b", {
            "article": {"source": "zdnet_kr", "url": ZDNET_EXAMPLE},
            "body": raw, "bodyTruncated": False,
        })
    assert len(bodies) == 1
    sent = bodies[0]
    all_evidence = "\n".join(x["text"] for x in sent["evidence"])
    assert "시설마다 관련기사 링크를 인용했다." in all_evidence
    assert "84%" in all_evidence and "16%" in all_evidence
    assert "후속 연구는 아직 예정이다." in all_evidence
    for rejected in ("공방 매출", "71%", "29%", "2025.10.18"):
        assert rejected not in all_evidence
        assert rejected not in str(sent["surveyEvidence"])
        assert rejected not in result["summary"]
    assert "84%" in result["summary"] and "16%" in result["summary"]
    facts = result["_newsUnderstanding"]["sourceFacts"]
    for item in facts["measurements"]:
        assert raw[item["start"]:item["end"]] == item["text"]


@pytest.mark.parametrize("text", [
    "이번 관련기사 정리에서는 본문에 인용된 원자료를 소개했다.",
    ("발표는 관련기사 축제 개막 2025.10.18 프로그램 공개 2025.10.22"
     " 공연 예고 2025.11.02 티켓 판매 2025.11.12 항목을 예로 들었다."),
    "기자는 말했다. 관련기사 한 건을 인용: 행사 일정 2025.11.17. 실제 등록률은 40%였다.",
    SYNTHETIC_RAIL.replace("2025.10.18", "2025.02.30"),
    SYNTHETIC_RAIL.rsplit(" ", 1)[0],
    ("기록에 따르면 다음 발표가 이어졌다. 관련기사 예산을 공개했다. 설명은 길었다. "
     "공방 매출 증가 2025.10.18 체육관 이용료 2025.11.17"
     " 시립병원 설비 2025.10.22 오케스트라 모집 2025.09.12"),
])
def test_ambiguous_prose_or_incomplete_widget_is_not_guessed(text):
    assert without_related_article_rails(text, url=ZDNET_EXAMPLE) == text


def test_confirmed_widget_only_skips_model_and_other_publisher_is_not_guessed():
    assert classify(SYNTHETIC_RAIL, url=ZDNET_EXAMPLE) == "RELATED_ARTICLES_ONLY"
    other = "https://example.org/view/?no=2"
    assert without_related_article_rails(SYNTHETIC_RAIL, url=other) == SYNTHETIC_RAIL

    def no_call(_request):
        pytest.fail("The widget-only input must not reach the model")

    with (
        httpx.Client(transport=httpx.MockTransport(no_call)) as client,
        pytest.raises(AnswerError, match="NO_USABLE_EVIDENCE"),
    ):
        ask_gemma(client, "gemma4:e2b", {
            "article": {"url": ZDNET_EXAMPLE}, "body": SYNTHETIC_RAIL, "bodyTruncated": False,
        })

def test_event_first_selects_and_only_renders_literal_cited_source_with_conditions():
    raw = (
        "한빛재단이 4월 18일에 지역 예술가 할인 사업 계획을 발표했다. "
        "첫 달 신청 조건은 없다. 두 번째 달부터 월 12회 이상 서비스를 이용해야 한다. "
        + SYNTHETIC_RAIL +
        " 이사회 승인 후에만 1억 2천만원을 집행할 계획이다. 승인 결과는 아직 발표하지 않았다."
    )
    sent = []

    def response(request):
        payload = json.loads(request.content)
        sent.append(payload)
        user = json.loads(payload["messages"][1]["content"])
        by_text = {item["text"]: item["id"] for item in user["evidence"]}
        packet = {
            "actorAction": [by_text["한빛재단이 4월 18일에 지역 예술가 할인 사업 계획을 발표했다."]],
            "eventStatus": [by_text["승인 결과는 아직 발표하지 않았다."]],
            "conditions": [by_text[t] for t in (
                "이사회 승인 후에만 1억 2천만원을 집행할 계획이다.",
                "첫 달 신청 조건은 없다.",
                "두 번째 달부터 월 12회 이상 서비스를 이용해야 한다.",
            )],
        }
        return httpx.Response(200, json={"message": {"content": json.dumps(packet)}})

    with httpx.Client(transport=httpx.MockTransport(response)) as client:
        answer = ask_gemma(client, "gemma4:e2b", {
            "article": {"title": "한빛재단의 발표", "url": ZDNET_EXAMPLE},
            "body": raw, "bodyTruncated": False,
        }, news_understanding_only=True)
    assert len(sent) == 1
    assert set(sent[0]["format"]["properties"]) == {"actorAction", "eventStatus", "conditions"}
    assert "71%" not in sent[0]["messages"][1]["content"]
    assert answer["impacts"] == []
    context = answer["_newsUnderstanding"]
    assert context["summaryOrigin"] == "VERIFIED_EVENT_EXCERPTS"
    assert "1억 2천만원" in answer["summary"] and "12회 이상" in answer["summary"]
    assert answer["summary"].splitlines()[0].startswith("한빛재단이")
    assert len(answer["summary"].splitlines()) == 5
    for group in context["eventPacket"].values():
        assert all(raw[x["start"]:x["end"]] == x["text"] for x in group)


def test_event_first_rejects_free_prose_and_uncited_ids_without_legacy_fallback():
    sent = []
    outputs = [
        {"summary": "Unsupported 80 billion won outcome."},
        {"actorAction": ["F999"], "eventStatus": [], "conditions": []},
    ]

    def response(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": json.dumps(outputs[len(sent) - 1])}})

    with (
        httpx.Client(transport=httpx.MockTransport(response)) as client,
        pytest.raises(AnswerError, match="EVENT_PACKET_EVIDENCE"),
    ):
        ask_gemma(client, "gemma4:e2b", {
            "article": {}, "body": "위원회가 다음 회의에서 심사를 진행할 예정이다.",
            "bodyTruncated": False,
        }, news_understanding_only=True)
    assert len(sent) == 2
    assert all("summary" not in payload["format"]["properties"] for payload in sent)


def test_event_first_keeps_unknowns_unknown_without_a_model_paraphrase():
    def response(_request):
        return httpx.Response(200, json={"message": {"content": json.dumps(
            {"actorAction": [], "eventStatus": [], "conditions": []},
        )}})

    with httpx.Client(transport=httpx.MockTransport(response)) as client:
        answer = ask_gemma(client, "gemma4:e2b", {
            "article": {"title": "미확인"}, "body": "숫자가 확인되지 않았다는 설명만 있었다. 문장이 잘려",
            "bodyTruncated": True,
        }, news_understanding_only=True)
    assert answer["_newsUnderstanding"]["summaryOrigin"] == "ABSTAINED"
    assert answer["_newsUnderstanding"]["sourceExcerptLimited"]
    assert "보류" in answer["summary"] and "문장이 잘려" not in answer["summary"]


def test_event_packet_requires_core_and_rejects_source_offset_mismatch():
    from tris_market_event_intelligence.news_understanding_evidence import verify_event_selection

    span = {"id": "F1", "start": 0, "end": 5, "text": "ABCDE"}
    with pytest.raises(ValueError, match="EVENT_PACKET_CORE_MISSING"):
        verify_event_selection(
            {"actorAction": [], "eventStatus": [], "conditions": ["F1"]}, [span], body="ABCDE",
        )
    with pytest.raises(ValueError, match="EVENT_PACKET_SOURCE_MISMATCH"):
        verify_event_selection(
            {"actorAction": ["F1"], "eventStatus": [], "conditions": []}, [span], body="ABCDF",
        )
