from tris_market_event_intelligence.economic_reference_builder import candidate


def test_rate_hike_is_conditional_draft() -> None:
    ref = candidate({
        "source": "fed_monetary", "articleId": 1, "bodySha256": "a" * 64,
        "body": "The Committee decided to raise the target range for the federal funds rate.",
    })
    assert ref is not None
    assert ref.status == "DRAFT"
    assert ref.assessment.direction == "NEGATIVE"
    assert ref.assessment.magnitude is None


def test_rate_cut() -> None:
    ref = candidate({
        "source": "fed_monetary", "articleId": 2, "bodySha256": "b" * 64,
        "body": "The Committee decided to lower the target range for the federal funds rate.",
    })
    assert ref is not None
    assert ref.assessment.direction == "POSITIVE"


def test_schedule_is_not_rate_action() -> None:
    assert candidate({
        "source": "fed_monetary", "articleId": 3, "bodySha256": "c" * 64,
        "body": "The Committee will meet next month.",
    }) is None


def test_unofficial_source_excluded() -> None:
    assert candidate({
        "source": "news", "articleId": 4, "bodySha256": "d" * 64,
        "body": "The Committee decided to raise the target range for the federal funds rate.",
    }) is None
