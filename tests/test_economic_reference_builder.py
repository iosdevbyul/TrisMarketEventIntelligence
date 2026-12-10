import pytest

from tris_market_event_intelligence.economic_reference_builder import (
    ReviewDecision,
    apply_reviews,
    candidate,
    policy_change_bps,
    source_audit,
)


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


def test_explicit_basis_points() -> None:
    assert policy_change_bps("by 25 basis points") == 25
    assert policy_change_bps("by 12.5 basis points") == 12.5
    assert policy_change_bps("by 1/2 percentage point") == 50
    assert policy_change_bps("to 5 percent") is None


def test_review_requires_explicit_decision() -> None:
    draft = candidate({
        "source": "fed_monetary", "articleId": 1, "bodySha256": "a" * 64,
        "body": "The Committee decided to raise the target range for the federal funds rate.",
    })
    assert draft is not None
    assert apply_reviews([draft], [])[0].status == "DRAFT"
    decision = ReviewDecision(
        article_id=1, body_sha256="a" * 64, reviewer="external reviewer",
        rationale="Conditional borrowing cost channel checked.",
        assessment=draft.assessment,
    )
    assert apply_reviews([draft], [decision])[0].status == "VERIFIED"
    assert draft.status == "DRAFT"
    with pytest.raises(ValueError):
        apply_reviews([draft], [decision, decision])
    with pytest.raises(ValueError):
        apply_reviews([draft], [decision.model_copy(update={"reviewer": ""})])


def test_source_audit_reveals_real_coverage_without_new_labels() -> None:
    rows = [
        {
            "source": "fed_monetary", "articleId": 1, "bodySha256": "a" * 64,
            "title": "Decision", "publishedAt": "2025-01-01",
            "body": "The Committee decided to raise the target range for the federal funds rate.",
        },
        {
            "source": "fed_monetary", "articleId": 2, "bodySha256": "b" * 64,
            "title": "Meeting notice", "publishedAt": "2025-02-01",
            "body": "The Committee will meet next month.",
        },
        {
            "source": "news", "articleId": 3, "bodySha256": "c" * 64,
            "title": "Company event", "publishedAt": "2025-03-01",
            "body": "A company announced its results.",
        },
    ]
    audit = source_audit(rows)
    assert audit["articles_examined"] == 3
    assert audit["source_counts"] == {"fed_monetary": 2, "news": 1}
    assert audit["fed_action_candidates"] == 1
    assert [row["candidate"] for row in audit["fed_articles"]] == [True, False]
