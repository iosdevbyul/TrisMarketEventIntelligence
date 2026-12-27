import hashlib

import pytest

from tris_market_event_intelligence.news_content_quality import classify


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


def test_etnews_exact_nested_body_beats_outer_article():
    from tris_market_event_intelligence.source_article_content import extract_html

    raw = ("<main><article><h1>제목</h1><div>발행일 : 2026-12-24 13:42 "
           "전자신문을 선호 매체로 추가 공유하기</div>"
           "<div id='articleBody'><p>24일 발표했다.</p>"
           "<figure><figcaption>23일 협약식 현장</figcaption></figure>"
           "<p>아직 시행하지 않았다.</p></div><div>추천 기사</div></article></main>").encode()
    body, _ = extract_html(raw, "https://www.etnews.com/202612240001", source="etnews_economy")
    assert body == "24일 발표했다. 23일 협약식 현장 아직 시행하지 않았다."


@pytest.mark.parametrize(("source", "url", "markup"), [
    ("hankyung_all", "https://www.hankyung.com/article/1", "<div class='article-body'>"),
    ("yna_economy", "https://www.yna.co.kr/view/1", "<div class='story-news article'>"),
    ("asiaeconomy_all", "https://view.asiae.co.kr/article/1", "<div itemprop='articleBody'>"),
    ("mk_all", "https://www.mk.co.kr/news/1", "<div itemprop='articleBody'>"),
    ("sedaily_all", "https://www.sedaily.com/NewsView/1", "<div id='article-body'>"),
    ("techcrunch_all", "https://techcrunch.com/article/1", "<div class='entry-content'>"),
    ("cnbc_top", "https://www.cnbc.com/article/1", "<div class='ArticleBody-articleBody'>"),
    ("cnbc_top", "https://www.cnbc.com/article/1",
     "<div class='ArticleBody-styles-makeit-articleBody--AEqcE'>"),
])
def test_publisher_inner_body_short_fact(source, url, markup):
    from tris_market_event_intelligence.source_article_content import extract_html

    raw = f"<article class='outer'>Other news{markup}<p>금리 동결</p></div>Share</article>".encode()
    assert extract_html(raw, url, source=source)[0] == "금리 동결"


def test_asiaeconomy_related_widget_removes_only_bounded_region():
    from tris_market_event_intelligence.source_article_content import extract_html

    raw = ("<article class='outer'><div itemprop='articleBody'><p>첫째 사실.</p>"
           "<div class='mainnews_add'>꼭 봐야 할 주요 뉴스 <a>유명인 뉴스</a></div>"
           "<p>둘째 사실.</p><div class='article_head'>중요한 부제</div>"
           "<figcaption>23일 촬영</figcaption></div></article>").encode()
    assert extract_html(raw, "https://view.asiae.co.kr/article/1",
                        source="asiaeconomy_all")[0] == "첫째 사실. 둘째 사실. 중요한 부제 23일 촬영"


@pytest.mark.parametrize("markup", [
    "<main>Page menu and latest stories</main>",
    "<article class='outer'><div>Layout shell</div></article>",
    "<article><div id='articleBody'>First</div><div id='articleBody'>Second</div></article>",
    "<article><div id='articleBody'></div><p>Unrelated stories</p></article>",
])
def test_unverified_publisher_raw_preserved_and_not_complete(tmp_path, markup):
    import httpx

    from tris_market_event_intelligence.collector import NewsStore, parse_rss
    from tris_market_event_intelligence.source_article_content import collect_full_text

    store = NewsStore(tmp_path / "news.sqlite3")
    store.initialize()
    source = "etnews_economy"
    feed = (b"<rss><channel><item><title>News</title>"
            b"<link>https://www.etnews.com/202612240001</link></item></channel></rss>")
    observed = "2026-12-27T00:00:00+00:00"
    store.save(source, "https://rss.etnews.com/02.xml", feed,
               parse_rss(source, feed, observed), observed, None, None)
    raw = markup.encode()
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(
        200, content=raw, headers={"Content-Type": "text/html"},
    ))) as client:
        result = collect_full_text(store.path, client=client, media_only=True)
    assert result["complete"] == 0
    assert result["review_required"] == 1
    with store.connect() as db:
        status, body, captured, digest = db.execute(
            "select status, body, raw_payload, raw_sha256 from article_full_text"
        ).fetchone()
    assert status == "REVIEW_REQUIRED" and body is None
    assert captured == raw and digest == hashlib.sha256(raw).hexdigest()


def test_cached_publisher_body_is_rederived_from_verified_raw(tmp_path):
    import httpx

    from tris_market_event_intelligence.collector import Article, NewsStore
    from tris_market_event_intelligence.source_article_content import collect_full_text

    store = NewsStore(tmp_path / "news.sqlite3")
    store.initialize()
    source = "etnews_economy"
    url = "https://www.etnews.com/202612240001"
    seen = "2026-12-27T00:00:00+00:00"
    def article(key):
        return Article(source=source, external_id=key, url=url, title="News",
                       summary=None, published_at=None, detected_at=seen)
    store.save(source, "https://rss.etnews.com/02.xml", b"<rss/>",
               [article("old")], seen, None, None)
    raw = b'<article><div>Share menu</div><div id="articleBody">Actual body.</div></article>'
    dirty = "Share menu Actual body."
    from tris_market_event_intelligence.source_article_content import initialize
    initialize(store)
    with store.connect() as db:
        db.execute("""INSERT INTO article_full_text
          (article_id,status,observed_at,content_url,body_sha256,raw_sha256,raw_payload,body,format)
          VALUES(1,'COMPLETE',?,?,?,?,?,?,'HTML')""",
                   (seen, url, hashlib.sha256(dirty.encode()).hexdigest(),
                    hashlib.sha256(raw).hexdigest(), raw, dirty))
    # Historical duplicates may predate the current exact-URL deduplication.
    with store.connect() as db:
        db.execute("""INSERT INTO articles
          (source, external_id, url, title, summary, published_at, detected_at, capture_id)
          SELECT source, 'new', url, title, summary, published_at, detected_at, capture_id
          FROM articles WHERE id=1""")
    with httpx.Client(transport=httpx.MockTransport(lambda _: (_ for _ in ()).throw(
        AssertionError("Existing original should not be downloaded again"),
    ))) as client:
        result = collect_full_text(store.path, client=client, media_only=True)
    assert result["reused"] == 1 and result["complete"] == 1
    with store.connect() as db:
        rows = db.execute("SELECT article_id, body, raw_payload FROM article_full_text ORDER BY article_id").fetchall()
    assert rows == [(1, dirty, raw), (2, "Actual body.", raw)]


def test_bbc_verified_article_wrapper_keeps_body_caption_and_quote_attribution():
    from tris_market_event_intelligence.source_article_content import extract_html

    raw = (b'<article class="ssrcss-test-ArticleWrapper">'
           b'<header data-testid="headline">Title</header>'
           b'<div data-testid="metadata">Published yesterday</div>'
           b'<div data-testid="rich-text"><p>Important report.</p></div>'
           b'<figure><figcaption>Earlier event caption.</figcaption></figure>'
           b'<blockquote>Quoted person said this.<footer>Speaker Name</footer></blockquote>'
           b'<ul><li class="ssrcss-x-LinkItem">Related news</li></ul>'
           b'<div data-testid="topic-list">Related topics</div>'
           b'<h2 class="ssrcss-89o2pv-Heading">More on this story</h2>'
           b'<div data-testid="promo">Recommendation</div></article>')
    assert extract_html(raw, "https://www.bbc.com/news/a", source="bbc_world")[0] == (
        "Important report. Earlier event caption. Quoted person said this. Speaker Name"
    )


def test_zdnet_related_list_removal_keeps_following_paragraph_and_body_mention():
    from tris_market_event_intelligence.source_article_content import extract_html

    raw = ("<div id='articleBody'><div id='content-123'>"
           "<p>관련기사라는 표현도 본문일 수 있다.</p><!-- 관련기사 -->"
           "<h2><span>관련기사</span></h2>"
           "<div class='news_box connect'><a>다른 기사 1</a><a>다른 기사 2</a></div>"
           "<!-- // 관련기사 --><p>중요한 후속 발언과 수치 12%.</p></div></div>").encode()
    assert extract_html(raw, "https://zdnet.co.kr/view/?no=123", source="zdnet_kr")[0] == (
        "관련기사라는 표현도 본문일 수 있다. 중요한 후속 발언과 수치 12%."
    )
