import pytest

from tris_market_event_intelligence.economic_reference_builder import (
    ReviewDecision,
    apply_reviews,
    candidate,
    choose_candidates,
    event_family,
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
            "title": "Federal Reserve issues FOMC statement", "publishedAt": "2025-01-01",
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


def test_official_fomc_hold_is_review_only_not_neutral_ground_truth() -> None:
    ref = candidate({
        "source": "fed_monetary", "title": "Federal Reserve issues FOMC statement",
        "articleId": 12, "bodySha256": "f" * 64,
        "body": "The Committee decided to maintain the target range for the federal funds rate.",
    })
    assert ref is not None
    assert ref.status == "DRAFT"
    assert ref.assessment.has_impact is None
    assert ref.assessment.direction is None
    assert ref.assessment.magnitude is None


def test_fomc_minutes_do_not_relabel_past_policy_as_new_event() -> None:
    assert candidate({
        "source": "fed_monetary",
        "title": "Minutes of the Federal Open Market Committee, July 28-29, 2026",
        "articleId": 8, "bodySha256": "a" * 64,
        "body": "The Committee decided to lower the target range for the federal funds rate.",
    }) is None


def test_official_bok_hike_direct_borrowing_channel() -> None:
    ref = candidate({
        "source": "bok_all", "title": "통화정책방향",
        "articleId": 40, "bodySha256": "b" * 64,
        "body": "한국은행 금융통화위원회는 기준금리를 2.50%에서 2.75%로 인상하기로 결정하였다.",
    })
    assert ref is not None
    assert ref.status == "DRAFT"
    assert ref.assessment.has_impact is True
    assert ref.assessment.direction == "NEGATIVE"
    assert ref.assessment.magnitude is None


def test_bok_policy_rate_unchanged_does_not_force_market_neutrality() -> None:
    ref = candidate({
        "source": "bok_all", "title": "통화정책방향",
        "articleId": 41, "bodySha256": "c" * 64,
        "body": "한국은행 금융통화위원회는 기준금리를 현 수준에서 유지하기로 하였다.",
    })
    assert ref is not None
    assert ref.assessment.has_impact is None
    assert ref.assessment.direction is None


def test_bok_statistics_are_review_only_without_fabricated_direction() -> None:
    ref = candidate({
        "source": "bok_statistics", "title": "2026년 10월 생산자물가지수",
        "articleId": 42, "bodySha256": "d" * 64,
        "body": "2026년 10월 생산자물가지수 잠정 통계가 발표되었다.",
    })
    assert ref is not None
    assert ref.assessment.has_impact is None
    assert ref.assessment.magnitude is None
    assert ref.assessment.direction is None


def test_press_recap_and_corrections_not_canonical_reference_sources() -> None:
    for source in ("hankyung_all", "bok_corrections", "bok_statistics"):
        article = {
            "source": source, "title": "통화정책방향",
            "articleId": 43, "bodySha256": "e" * 64,
            "body": "기준금리를 2.50%에서 2.75%로 인상하기로 결정하였다.",
        }
        assert event_family(article) is None
        assert candidate(article) is None


def test_bok_conflicting_rate_actions_are_not_labeled() -> None:
    ref = candidate({
        "source": "bok_all", "title": "통화정책방향",
        "articleId": 44, "bodySha256": "a" * 64,
        "body": (
            "금융통화위원회는 기준금리를 2.50%에서 2.75%로 인상하기로 결정하였다. "
            "이전 회의에서 기준금리를 3.00%에서 2.75%로 인하하였다."
        ),
    })
    assert ref is None


def test_official_family_reporting_preserves_unresolved_counts() -> None:
    rows = [
        {
            "source": "bok_all", "title": "통화정책방향",
            "articleId": 55, "bodySha256": "a" * 64,
            "publishedAt": "2026-01-01",
            "body": "기준금리를 2.50%에서 2.75%로 인상하기로 결정하였다.",
        },
        {
            "source": "bok_statistics", "title": "생산자물가지수",
            "articleId": 56, "bodySha256": "b" * 64,
            "publishedAt": "2026-02-01",
            "body": "생산자물가지수 통계를 발표하였다.",
        },
    ]
    report = source_audit(rows)
    assert report["event_family_candidates"] == {"bok_policy": 1, "bok_statistics": 1}
    assert report["directional_drafts"] == 1
    assert report["review_only_unresolved_drafts"] == 1


def test_balanced_cohort_samples_each_official_release_family() -> None:
    def make(article_id: int):
        return candidate({
            "source": "fed_monetary", "articleId": article_id,
            "bodySha256": str(article_id).zfill(64),
            "body": "The Committee decided to raise the target range for the federal funds rate.",
        })

    candidates = [
        ("fed_policy", make(1)), ("fed_policy", make(2)),
        ("fed_policy", make(3)), ("bok_policy", make(4)),
        ("bok_statistics", make(5)),
    ]
    assert [family for family, _ in choose_candidates(
        candidates, limit=3, balanced=True,
    )] == ["bok_policy", "bok_statistics", "fed_policy"]
    assert [family for family, _ in choose_candidates(
        candidates, limit=3, balanced=False,
    )] == ["fed_policy", "fed_policy", "fed_policy"]
