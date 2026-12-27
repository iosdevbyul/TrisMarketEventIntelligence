import json

from tris_market_event_intelligence.news_understanding_evidence import (
    build_request,
    guard_fact,
    review_response,
    source_passages,
)


def test_full_source_and_metadata_separation():
    body = "첫 문장이다.\n둘째 문장이다.\n" + "긴 원문 " * 2000
    passages = source_passages(body)
    request = build_request(title="2027년 1월 제목", body=body)
    payload = json.loads(request["messages"][1]["content"])
    assert payload["source_passages"] == passages
    assert len(passages["E3"]) > 6000
    assert all(value in body for value in passages.values())
    assert "2027년" not in " ".join(passages.values())


def test_dates_wrong_repeated_or_shifted_held():
    source = "25일 늦은 밤부터 26일 새벽까지 강한 비가 예상됐다."
    assert guard_fact("25일 밤부터 26일 새벽까지 비가 예상됐다.", "forecast", source) is None
    assert guard_fact("26일 밤부터 26일 새벽까지 비가 예상됐다.", "forecast", source) == (
        "DATE_NOT_SUPPORTED"
    )
    assert guard_fact("26일 밤부터 25일 새벽까지 비가 예상됐다.", "forecast", source) == (
        "DATE_ORDER_NOT_SUPPORTED"
    )
    assert guard_fact("26일 오후 9시에 특보가 발효됐다.", "reported", "25일 오후 9시에 특보가 발효됐다.") == (
        "DATE_NOT_SUPPORTED"
    )


def test_quantities_and_equivalent_basis_points():
    source = "금리 25bp 인상, 3,916건이 처리됐다."
    assert guard_fact("금리가 0.25%p 인상됐다.", "reported", source) is None
    assert guard_fact("금리가 0.01%포인트 인상됐다.", "reported", source) == "QUANTITY_NOT_SUPPORTED"
    assert guard_fact("3916건을 처리했다.", "reported", source) is None
    assert guard_fact("금리가 0.25% 올랐다.", "reported", source) == "QUANTITY_NOT_SUPPORTED"


def test_future_status_and_individual_hold():
    body = "기관은 25일 오후 9시부터 경보 발효를 예고했다. 26일 비가 예상됐다. 39편이 결항했다."
    response = {"facts": [
        {"statement": "26일 비가 내렸다.", "status": "reported", "evidence_id": "E2"},
        {"statement": "39편이 결항했다.", "status": "reported", "evidence_id": "E3"},
        {"statement": "99편이 결항했다.", "status": "reported", "evidence_id": "E3"},
        {"statement": "누락된 근거", "status": "reported", "evidence_id": "E99"},
    ]}
    result = review_response(json.dumps(response), body)
    assert [i["reason"] for i in result["held"]] == [
        "FUTURE_STATUS_REQUIRES_REVIEW", "QUANTITY_NOT_SUPPORTED",
        "EVIDENCE_ID_NOT_IN_SOURCE",
    ]
    assert result["retained"] == [
        {**response["facts"][1], "source_quote": "39편이 결항했다."},
    ]
    assert not result["semantic_accuracy_verified"]
    assert not result["market_prediction_performed"]



def test_explicit_status_reclassification_and_coverage():
    body = "내년 반등할 것이란 전망이 나왔다. 지원책 추진 방안을 논의했다고 밝혔다. 비가 내리겠다. 구체 정책은 발표하지 않았다."
    response = {"facts": [
        {"statement": "내년 반등할 것이란 전망이 나왔다.", "status": "reported", "evidence_id": "E1"},
        {"statement": "지원책 추진 방안을 논의했다고 밝혔다.", "status": "reported", "evidence_id": "E2"},
        {"statement": "비가 내리겠다.", "status": "forecast", "evidence_id": "E3"},
        {"statement": "비가 내렸다.", "status": "reported", "evidence_id": "E3"},
    ]}
    result = review_response(json.dumps(response), body)
    assert [x["status"] for x in result["retained"]] == ["forecast", "attributed", "forecast"]
    assert result["retained"][0]["model_status"] == "reported"
    assert result["held"][0]["reason"] == "FUTURE_STATUS_REQUIRES_REVIEW"
    assert result["unreviewed_source_ids"] == ["E4"]
