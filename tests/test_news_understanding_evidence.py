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


def test_omission_plan_targets_cited_date_and_negative_clause():
    from tris_market_event_intelligence.news_understanding_evidence import omission_plan

    body = "기관은 23일 후보를 추천했다. 구체적인 조치는 나오지 않았다. 기존 설명이다."
    first = review_response(json.dumps({"facts": [
        {"statement": "기관은 후보를 추천했다.", "status": "reported", "evidence_id": "E1"},
        {"statement": "기존 설명이다.", "status": "reported", "evidence_id": "E3"},
    ]}), body)
    plan = omission_plan(body, first)
    by_id = {x["evidence_id"]: x for x in plan["selected"]}
    assert by_id["E1"]["reasons"] == ["SOURCE_DATE_NOT_IN_STATEMENT"]
    assert by_id["E2"]["reasons"] == ["SOURCE_NEGATION_NOT_IN_STATEMENT", "UNCITED_SOURCE_PASSAGE"]
    assert "E3" not in by_id
    assert plan["risk_count"] == 2
    assert not plan["semantic_accuracy_verified"]


def test_followup_never_changes_original_or_accepts_outside_scope():
    from tris_market_event_intelligence.news_understanding_evidence import (
        build_omission_request,
        review_omission_response,
    )

    body = "기관은 23일 후보를 추천했다. 조치는 나오지 않았다. 기존 설명이다."
    first = review_response(json.dumps({"facts": [
        {"statement": "기관은 후보를 추천했다.", "status": "reported", "evidence_id": "E1"},
        {"statement": "기존 설명이다.", "status": "reported", "evidence_id": "E3"},
    ]}), body)
    request = build_omission_request(body, first)
    assert request is not None
    assert set(request["format"]["properties"]["facts"]["items"]["properties"]["evidence_id"]["enum"]) == {
        "E1", "E2",
    }
    result = review_omission_response(json.dumps({"facts": [
        {"statement": "기관은 23일 후보를 추천했다.", "status": "reported", "evidence_id": "E1"},
        {"statement": "기관은 후보를 추천했다.", "status": "reported", "evidence_id": "E1"},
        {"statement": "기관은 24일 후보를 추천했다.", "status": "reported", "evidence_id": "E1"},
        {"statement": "별도 설명이다.", "status": "reported", "evidence_id": "E3"},
    ]}), body, first)
    assert result["original_review"] == first
    assert len(result["proposed_additions"]) == 1
    assert {x["reason"] for x in result["held_followup"]} == {
        "DATE_NOT_SUPPORTED", "EXACT_DUPLICATE_STATEMENT", "EVIDENCE_OUTSIDE_FOLLOWUP",
    }
    assert not result["semantic_accuracy_verified"]


def test_oversized_followup_defers_full_source_and_no_gaps_returns_none():
    from tris_market_event_intelligence.news_understanding_evidence import (
        build_omission_request,
        omission_plan,
    )

    body = "23일 " + "원문 " * 3000
    first = review_response('{"facts":[]}', body)
    plan = omission_plan(body, first)
    assert plan["selected"] == []
    assert plan["deferred_source_ids"] == ["E1"]
    assert build_omission_request(body, first) is None
    body = "기관은 23일 후보를 추천했다."
    first = review_response(json.dumps({"facts": [
        {"statement": body, "status": "reported", "evidence_id": "E1"},
    ]}), body)
    assert build_omission_request(body, first) is None

def test_date_mentions_are_source_exact_not_inferred_event_dates():
    from tris_market_event_intelligence.news_understanding_evidence import omission_plan

    body = "5일 기관에 따르면 전날 회담했다."
    first = review_response(json.dumps({"facts": [
        {"statement": "전날 회담했다.", "status": "reported", "evidence_id": "E1"},
    ]}), body)
    risk = omission_plan(body, first)["selected"][0]
    assert risk["missing_date_mentions"] == ["5일"]
    assert risk["source"] == body
    assert "4일" not in json.dumps(risk, ensure_ascii=False)


def test_ongoing_action_not_merely_planned_and_mixed_clause_held():
    body = "기관은 안정 대책을 지속 추진하고 있다."
    response = json.dumps({"facts": [
        {"statement": body, "status": "planned", "evidence_id": "E1"},
    ]})
    result = review_response(response, body)
    assert result["retained"][0]["status"] == "reported"
    assert result["retained"][0]["model_status"] == "planned"
    mixed = "기관은 안정 대책을 지속 추진하고 있다면서 지원을 확대할 계획이라고 밝혔다."
    assert guard_fact(body, "reported", mixed) == "FUTURE_STATUS_REQUIRES_REVIEW"
