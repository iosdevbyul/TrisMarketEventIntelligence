import hashlib

import pytest

from tris_market_event_intelligence.news_content_quality import (
    classify,
    without_related_article_rails,
)
from tris_market_event_intelligence.source_article_content import extract_html


@pytest.mark.parametrize("body", [
    "긴급속보: 젠슨 황 CEO 복귀",
    "Fed cuts rates 50 bps.",
    "금리 동결",
])
def test_short_factual_text_is_not_rejected_by_length(body):
    assert classify(body) == "TEXT_CANDIDATE"


@pytest.mark.parametrize("body", [
    "", "   ", "Only a title", "Please sign in to continue",
    "Watch the video", "광고", "자세히 보기",
])
def test_content_without_information_is_not_admitted(body):
    assert classify(body) != "TEXT_CANDIDATE"


def test_media_shell_is_not_a_verified_transcript():
    assert classify(
        "How Nvidia is reacting to its CEO's return",
        url="https://www.bbc.co.uk/news/videos/example",
    ) == "MEDIA_REVIEW_REQUIRED"


def test_digest_and_partial_content_are_checked():
    body = "Fed cuts rates."
    digest = hashlib.sha256(body.encode()).hexdigest()
    assert classify(body, digest=digest) == "TEXT_CANDIDATE"
    assert classify(body, digest="bad") == "DIGEST_MISMATCH"
    assert classify(body, sparse="[1]") == "PARTIAL_CONTENT"


@pytest.mark.parametrize("path", ["/sounds/play/episode", "/iplayer/live/bbcnews",
                                  "/news/videos/clip", "/news/av/clip"])
def test_audio_video_excluded_from_text_admission(path):
    assert classify("Publisher programme description.", url="https://www.bbc.co.uk" + path) != "TEXT_CANDIDATE"


@pytest.mark.parametrize(("body", "expected"), [
    ("함께 보면 좋은 기사 국제 우주 뉴스 기상 전망 새로보기", "RELATED_ARTICLES_ONLY"),
    ("금리 동결. 함께 보면 좋은 기사 국제 우주 뉴스 새로보기", "TEXT_CANDIDATE"),
    ("함께 보면 좋은 기사 서비스가 중단됐다.", "TEXT_CANDIDATE"),
    ("금리 동결.", "TEXT_CANDIDATE"),
    (("함께 보면 좋은 기사 이전 뉴스 새로보기 금리 동결. "
     "함께 보면 좋은 기사 다음 뉴스 새로보기"), "TEXT_CANDIDATE"),
])
def test_recommendation_rail_is_not_a_verified_article(body, expected):
    assert classify(body, url="https://view.asiae.co.kr/article/example") == expected


def test_asiaeconomy_uses_semantic_body_not_recommendations_before_or_after():
    recommendation = (
        '<article class="article-aside__section"><h3>함께 보면 좋은 기사</h3>'
        '<p>주제와 무관한 뉴스가 길게 배열된 목록</p><button>새로보기</button></article>'
    )
    html = recommendation + '<div itemprop="articleBody"><p>금리 동결.</p></div>' + recommendation
    url = "https://view.asiae.co.kr/article/example"
    body, _ = extract_html(html.encode(), url, source="asiaeconomy_all")
    assert body == "금리 동결."
    missing, _ = extract_html(recommendation.encode(), url, source="asiaeconomy_all")
    assert missing == ""


_HANKYUNG_URL = "https://www.hankyung.com/article/202701018182"
_HANKYUNG_FOOTER = (
    "ADVERTISEMENT 관련 뉴스 "
    "1 다른 분야 행사 주최측은 40명이라고 설명... 2027.01.02 07:00 "
    "2 별개 조사의 결과는 19%로 집계됐어... 2027.01.01 18:10 "
    "3 관련 없는 규정 시행 날짜도 공개... 2026.12.31 15:20 ADVERTISEMENT"
)


def test_hankyung_bounded_footer_is_masked_without_moving_body_offsets():
    prose = "원문 첫 문단. 핵심 회의는 12명 참석으로 끝났다. "
    body = prose + _HANKYUNG_FOOTER + "  "
    assert without_related_article_rails(body, url=_HANKYUNG_URL) == (
        prose + "\n" * len(_HANKYUNG_FOOTER) + "  "
    )
    assert classify(body, url=_HANKYUNG_URL) == "TEXT_CANDIDATE"
    assert classify(_HANKYUNG_FOOTER, url=_HANKYUNG_URL) == "RELATED_ARTICLES_ONLY"


@pytest.mark.parametrize("body", [
    "편집자는 관련 뉴스 1건을 확인했다. 2027.01.02 07:00 열린 회의에 참석했다.",
    _HANKYUNG_FOOTER.replace(" 3 관련", " 2 관련"),
    _HANKYUNG_FOOTER.replace("2027.01.02", "2027.02.30"),
    _HANKYUNG_FOOTER + " 그 뒤 발표한 별도의 조사에서 31%가 확인됐다.",
    _HANKYUNG_FOOTER.removesuffix(" ADVERTISEMENT"),
])
def test_hankyung_ambiguous_footer_or_real_prose_is_untouched(body):
    assert without_related_article_rails(body, url=_HANKYUNG_URL) == body


@pytest.mark.parametrize("url", [
    "https://other.example/article/202701018182",
    "https://www.hankyung.com/markets/202701018182",
])
def test_hankyung_footer_not_applied_to_other_sources_or_paths(url):
    assert without_related_article_rails(_HANKYUNG_FOOTER, url=url) == _HANKYUNG_FOOTER
