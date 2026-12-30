"""Exercise the collection and Intelligence CLI handoff without network or inference."""
from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from datetime import datetime
from functools import partial

import httpx
import pytest

from tris_market_event_intelligence import (
    automatic_news_pipeline,
    collector,
    source_article_content,
    unified_collection_cli,
)
from tris_market_event_intelligence.gemma_original_article_batch_cli import (
    _verified_article_inputs,
    verified_articles,
)
from tris_market_event_intelligence.news_collection_module import collection_lock
from tris_market_event_intelligence.news_source_provider import PUBLISHERS
from tris_market_event_intelligence.operations import run_cycle
from tris_market_event_intelligence.source_catalog import DEFAULT_FEEDS

ARTICLE = "https://www.bbc.com/news/articles/repair"
SHELL = "https://www.bbc.com/news/articles/shell"
BODY = "Example Works opened a second repair shop on Monday."
ORIGINAL = f"<html><article><p>{BODY}</p></article></html>".encode()
SHELL_ORIGINAL = b"<html><main><p>Please subscribe to continue reading.</p></main></html>"
OBSERVED = "2026-09-08T13:15:00+00:00"
RSS = f"""<rss><channel>
<item><title>Example Works opens a shop</title><link>{ARTICLE}</link>
<guid>original</guid><pubDate>Tue, 08 Sep 2026 13:13:00 GMT</pubDate></item>
<item><title>Duplicate URL</title><link>{ARTICLE}</link><guid>different-guid</guid></item>
<item><title>Subscription</title><link>{SHELL}</link><guid>shell</guid></item>
</channel></rss>""".encode()


class MemoryAdapter:
    def fetch(self, client, url, headers):
        return httpx.Response(
            200, request=httpx.Request("GET", url),
            content=RSS if url == PUBLISHERS["bbc_business"].feed else b"<rss/>",
        )

    def fetch_article(self, client, url, limit, *, source=None):
        return {ARTICLE: ORIGINAL, SHELL: SHELL_ORIGINAL}[url], "text/html", url


class FileAdapter:
    def __init__(self, directory):
        self.directory = directory

    def fetch(self, client, url, headers):
        fixture = "discovery.xml" if url == PUBLISHERS["bbc_business"].feed else "empty.xml"
        return httpx.Response(200, request=httpx.Request("GET", url),
                              content=(self.directory / fixture).read_bytes())

    def fetch_article(self, client, url, limit, *, source=None):
        return (self.directory / (url.rsplit("/", 1)[-1] + ".html")).read_bytes(), "text/html", url


def test_two_adapters_produce_same_packet_and_consumer_output(tmp_path, monkeypatch, capsys):
    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromisoformat(OBSERVED)

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected network, inference or legacy acquisition")

    def model_fixture(client, model, request):
        requests.append(request)
        return {"supportedFact": request["body"]}

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", forbidden)
    monkeypatch.setattr(collector, "utc_now", lambda: OBSERVED)
    monkeypatch.setattr(source_article_content, "datetime", FixedClock)
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    for name, data in {
        "discovery.xml": RSS, "empty.xml": b"<rss/>",
        "repair.html": ORIGINAL, "shell.html": SHELL_ORIGINAL,
    }.items():
        (fixtures / name).write_bytes(data)
    news_job = unified_collection_cli.news_job
    packets, requests, outputs = [], [], []
    for index, adapter in enumerate((MemoryAdapter(), FileAdapter(fixtures))):
        db_path = tmp_path / f"news-{index}.sqlite3"
        db_path.touch()
        monkeypatch.setattr(unified_collection_cli, "news_job", partial(news_job, adapter=adapter))
        monkeypatch.setattr(automatic_news_pipeline, "ask_gemma", forbidden)
        monkeypatch.setattr(sys, "argv", [
            "unified_collection_cli", "--news-db", str(db_path),
            "--macro-db", str(tmp_path / "unused.sqlite3"),
            "--output-dir", str(tmp_path / f"report-{index}"), "--job", "news",
        ])
        unified_collection_cli.main()
        report = json.loads(capsys.readouterr().out)
        assert report["analysisPerformed"] is False and report["modelCalls"] == 0
        assert report["discovery"]["bbc_business"]["inserted"] == 2
        assert sum(batch["complete"] for batch in report["captures"]) == 1
        with sqlite3.connect(db_path) as db:
            assert not db.execute(
                "SELECT name FROM sqlite_master WHERE name IN "
                "('automatic_news_analyses','economic_events','article_event_claims')"
            ).fetchall()
            stored = db.execute(
                "SELECT status,body,raw_payload FROM article_full_text ORDER BY article_id"
            ).fetchall()
            assert stored == [
                ("COMPLETE", BODY, ORIGINAL), ("INCOMPLETE", None, SHELL_ORIGINAL),
            ]
        articles, coverage = _verified_article_inputs(db_path, None)
        assert coverage["selected"] == 1
        packets.append(articles[0])
        assert articles[0].observed_at == OBSERVED
        assert articles[0].provenance.availability == "RAW_VERIFIED"
        assert articles[0].provenance.external_id == "original"
        assert verified_articles(db_path, None)[0] == [
            {**articles[0].model_article(), "body": BODY},
        ]
        monkeypatch.setattr(automatic_news_pipeline, "run_cycle", forbidden)
        monkeypatch.setattr(automatic_news_pipeline, "ask_gemma", model_fixture)
        monkeypatch.setattr(sys, "argv", [
            "automatic_news_pipeline", "--db", str(db_path), "--analysis-only",
        ])
        with collection_lock(db_path) as locked:
            assert locked
            automatic_news_pipeline.main()
            report = json.loads(capsys.readouterr().out)
            assert report["completed"] == 1 and report["collection"] is None
            automatic_news_pipeline.main()
            assert json.loads(capsys.readouterr().out)["completed"] == 0
        with sqlite3.connect(db_path) as db:
            outputs.append(db.execute(
                "SELECT article_id, body_sha256, analysis_json FROM automatic_news_analyses"
            ).fetchone())
    assert packets[0] == packets[1]
    assert len(requests) == 2 and requests[0] == requests[1]
    assert outputs[0] == outputs[1]
    assert not (tmp_path / "unused.sqlite3").exists()


def test_news_and_legacy_collection_share_nonblocking_lock(tmp_path):
    path = tmp_path / "news.sqlite3"
    with collection_lock(path) as locked:
        assert locked
        assert unified_collection_cli.news_job(path, 1)["status"] == "ALREADY_RUNNING"
        assert run_cycle(path, selected_sources=("bbc_business",))["status"] == "already_running"
    assert not path.exists()


def test_collection_cli_can_preserve_official_rss_scope_without_sec(
    tmp_path, monkeypatch, capsys,
):
    official_url = "https://www.federalreserve.gov/notice/example"
    official_rss = RSS.replace(ARTICLE.encode(), official_url.encode()).replace(
        SHELL.encode(), b"https://www.federalreserve.gov/notice/unavailable",
    )

    class OfficialAdapter(MemoryAdapter):
        def fetch(self, client, url, headers):
            if url == DEFAULT_FEEDS["fed_monetary"]:
                return httpx.Response(200, request=httpx.Request("GET", url), content=official_rss)
            return httpx.Response(200, request=httpx.Request("GET", url), content=b"<rss/>")

        def fetch_article(self, client, url, limit, *, source=None):
            if url != official_url:
                raise OSError("Fixture capture unavailable")
            assert source == "fed_monetary"
            return ORIGINAL, "text/html", url

    def forbidden(*args, **kwargs):
        pytest.fail("No network or legacy fallback for adapter capture")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", forbidden)
    monkeypatch.setattr(unified_collection_cli, "news_job", partial(
        unified_collection_cli.news_job, adapter=OfficialAdapter(),
    ))
    path = tmp_path / "news.sqlite3"
    store = collector.NewsStore(path)
    store.initialize()
    sec = collector.Article(
        "sec_filing_789019", "filing", "https://www.sec.gov/not-captured", "Filing",
        None, None, OBSERVED,
    )
    store.save(sec.source, "https://data.sec.gov", b"fixture", [sec], OBSERVED, None, None)
    monkeypatch.setattr(sys, "argv", [
        "unified_collection_cli", "--news-db", str(path),
        "--macro-db", str(tmp_path / "unused.sqlite3"), "--output-dir", str(tmp_path / "reports"),
        "--job", "news", "--include-official-news",
    ])
    unified_collection_cli.main()
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "PARTIAL"
    assert report["discovery"]["fed_monetary"]["inserted"] == 2
    assert report["discovery"]["bok_all"]["status"] == "ok"
    with sqlite3.connect(path) as db:
        rows = db.execute(
            "SELECT a.source, f.status, f.retry_after FROM articles a "
            "LEFT JOIN article_full_text f ON a.id=f.article_id ORDER BY a.id"
        ).fetchall()
    assert rows[:2] == [("sec_filing_789019", None, None), ("fed_monetary", "COMPLETE", None)]
    assert rows[2][:2] == ("fed_monetary", "INCOMPLETE") and rows[2][2] is not None


@pytest.mark.parametrize(("status", "expected", "retryable"), [
    (404, "HTTP_NOT_FOUND_404", False), (410, "HTTP_GONE_410", False),
    (401, "ACCESS_RESTRICTED_HTTP_401", False),
    (403, "ACCESS_RESTRICTED_HTTP_403", False),
    (451, "ACCESS_RESTRICTED_HTTP_451", False),
    (429, "HTTP_STATUS_429", True), (503, "HTTP_STATUS_503", True),
])
def test_publisher_http_failures_keep_exact_reason_and_retry_boundary(
    tmp_path, status, expected, retryable,
):
    store = collector.NewsStore(tmp_path / "transport.sqlite3")
    store.initialize()
    source = "edaily_all"
    failed = "https://www.edaily.co.kr/News/Read?newsId=missing"
    good = "https://www.edaily.co.kr/News/Read?newsId=real"
    for url in (failed, good):
        article = collector.Article(
            source=source, external_id=url, url=url, title="Example",
            summary="Discovery only", published_at=None, detected_at=OBSERVED,
        )
        store.save(source, PUBLISHERS[source].feed, b"<rss/>", [article],
                   OBSERVED, None, None)
    seen = []

    def transport(request):
        seen.append(str(request.url))
        if str(request.url) == failed:
            return httpx.Response(status)
        return httpx.Response(200, headers={"content-type": "text/html"},
                              text=f"<div itemprop=articleBody><p>{BODY}</p></div>")

    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        first = source_article_content.collect_full_text(store.path, client=client, media_only=True)
        assert first["incomplete"] == 1 and first["complete"] == 1
        with store.connect() as db:
            row = db.execute(
                "SELECT f.status, f.error_code, f.retry_after, f.body, f.raw_payload "
                "FROM article_full_text f JOIN articles a ON a.id=f.article_id WHERE a.url=?",
                (failed,),
            ).fetchone()
            assert row[:2] == ("INCOMPLETE", expected)
            assert bool(row[2]) == retryable and row[3:] == (None, None)
            db.execute("UPDATE article_full_text SET retry_after=? WHERE error_code=?",
                       (OBSERVED, expected))
        second = source_article_content.collect_full_text(store.path, client=client, media_only=True)
        assert second["attempted"] == int(retryable)
        assert seen.count(failed) == 1 + int(retryable)
        assert seen.count(good) == 1


def test_hourly_capture_cap_dedup_and_restart(tmp_path):
    from tris_market_event_intelligence.news_collection_module import (
        collect_hourly_news,
        hourly_candidates,
    )

    store = collector.NewsStore(tmp_path / "news.sqlite3")
    store.initialize()
    source_article_content.initialize(store)
    now = datetime.fromisoformat("2026-09-08T14:15:00+00:00")
    with store.connect() as db:
        capture_id = db.execute(
            "INSERT INTO captures(source,feed_url,fetched_at,sha256,payload) VALUES(?,?,?,?,?)",
            ("bbc_business", PUBLISHERS["bbc_business"].feed, OBSERVED, "fixture", b"<rss/>"),
        ).lastrowid
        def insert(i, date, title=None, url=None, source="bbc_business"):
            return db.execute(
                """INSERT INTO articles(source,external_id,url,title,published_at,detected_at,capture_id)
                   VALUES(?,?,?,?,?,?,?)""",
                (source, str(i), url or f"https://www.bbc.com/news/articles/{i}",
                 title or f"Business article {i}", date, date, capture_id),
            ).lastrowid

        known = insert(100, "2026-09-08T12:00:00+00:00", "Saved headline")
        db.execute("INSERT INTO article_full_text(article_id,status,observed_at) VALUES(?,?,?)",
                   (known, "COMPLETE", OBSERVED))
        insert(101, "2026-09-08T13:59:00+00:00", "Saved headline")
        insert(102, "2026-09-08T14:00:00+00:00")
        insert(103, "2026-09-08T12:59:00+00:00")
        insert(104, "2026-09-08T13:59:00+00:00", source="bbc_world")
        for i in range(13):
            insert(i, f"2026-09-08T13:{i+10:02d}:00+00:00")
        insert(105, "2026-09-08T13:58:00+00:00",
               url="https://www.bbc.com/news/articles/12?utm_source=example")
        insert(106, "2026-09-08T13:57:00+00:00", "Business article 11")

    calls = []

    def capture(path, **kwargs):
        calls.append(kwargs)
        return {"status": "COMPLETE", "attempted": len(kwargs["repair_ids"]),
                "complete": len(kwargs["repair_ids"]), "incomplete": 0}

    ids = hourly_candidates(store, now)
    assert len(ids) == 10 and len(set(ids)) == 10
    first = collect_hourly_news(store, tmp_path / "claims", now=now,
                                fulltext_collector=capture)
    repeat = collect_hourly_news(store, tmp_path / "claims", now=now,
                                 fulltext_collector=capture)
    assert first["attempted"] == first["selected"] == 10
    assert repeat["status"] == "ALREADY_CLAIMED"
    assert len(calls) == 1 and calls[0]["repair_ids"] == ids
    assert calls[0]["media_only"] is True
    assert calls[0]["limit"] == 10
    assert calls[0]["targeted_report"] is True


def test_hourly_capture_fewer_and_failure_no_retry(tmp_path):
    from tris_market_event_intelligence.news_collection_module import collect_hourly_news

    store = collector.NewsStore(tmp_path / "news.sqlite3")
    store.initialize()
    now = datetime.fromisoformat("2026-09-08T14:15:00+00:00")
    calls = []

    def failed(*args, **kwargs):
        calls.append(kwargs)
        raise OSError("synthetic transport error")

    empty = collect_hourly_news(store, tmp_path / "empty", now=now, fulltext_collector=failed)
    assert empty["status"] == "NO_NEW_ARTICLES" and not calls
    with store.connect() as db:
        capture_id = db.execute(
            "INSERT INTO captures(source,feed_url,fetched_at,sha256,payload) VALUES(?,?,?,?,?)",
            ("bbc_business", PUBLISHERS["bbc_business"].feed, OBSERVED, "fixture", b"<rss/>"),
        ).lastrowid
        db.execute("""INSERT INTO articles(source,external_id,url,title,published_at,detected_at,capture_id)
                      VALUES(?,?,?,?,?,?,?)""",
                   ("bbc_business", "one", ARTICLE, "Business article",
                    "2026-09-08T13:13:00+00:00", OBSERVED, capture_id))
    x = collect_hourly_news(store, tmp_path / "failed", now=now, fulltext_collector=failed)
    y = collect_hourly_news(store, tmp_path / "failed", now=now, fulltext_collector=failed)
    assert x["selected"] == 1 and x["status"] == "PARTIAL"
    assert y["status"] == "ALREADY_CLAIMED" and len(calls) == 1


def test_hourly_real_pipeline_fixture_preserves_original(tmp_path):
    from tris_market_event_intelligence.news_collection_module import collect_hourly_news
    store = collector.NewsStore(tmp_path / "news.sqlite3")
    store.initialize()
    with store.connect() as db:
        capture_id = db.execute(
            "INSERT INTO captures(source,feed_url,fetched_at,sha256,payload) VALUES(?,?,?,?,?)",
            ("bbc_business", PUBLISHERS["bbc_business"].feed, OBSERVED, "fixture", b"<rss/>"),
        ).lastrowid
        db.execute("""INSERT INTO articles(source,external_id,url,title,published_at,detected_at,capture_id)
                      VALUES(?,?,?,?,?,?,?)""",
                   ("bbc_business", "one", ARTICLE, "Business article",
                    "2026-09-08T13:13:00+00:00", OBSERVED, capture_id))
    report = collect_hourly_news(
        store, tmp_path / "claims", now=datetime.fromisoformat("2026-09-08T14:15:00+00:00"),
        adapter=MemoryAdapter(),
    )
    assert report["attempted"] == report["complete"] == 1
    with store.connect() as db:
        row = db.execute("SELECT status,body,raw_payload FROM article_full_text").fetchone()
    assert row == ("COMPLETE", BODY, ORIGINAL)


def test_hourly_optional_failure_preserves_regular_lane(tmp_path, monkeypatch):
    from tris_market_event_intelligence import news_collection_module

    store = collector.NewsStore(tmp_path / "news.sqlite3")
    store.initialize()
    calls = []

    def failed(*args, **kwargs):
        raise OSError("fixture claim directory inaccessible")

    def regular(*args, **kwargs):
        calls.append(kwargs)
        return {"attempted": 0, "complete": 0, "incomplete": 0}

    monkeypatch.setattr(news_collection_module, "collect_hourly_news", failed)
    _, captures = news_collection_module.collect_news(
        store, feeds={"bbc_business": PUBLISHERS["bbc_business"].feed},
        batches=1, adapter=MemoryAdapter(), fulltext_collector=regular,
        hourly_claim_dir=tmp_path / "claims",
    )
    assert len(captures) == 2 and captures[0]["status"] == "PARTIAL"
    assert len(calls) == 1 and "repair_ids" not in calls[0]


def test_hourly_targeted_work_does_not_scan_unrelated_backlog(tmp_path, monkeypatch):
    from tris_market_event_intelligence.news_collection_module import collect_hourly_news

    store = collector.NewsStore(tmp_path / "news.sqlite3")
    store.initialize()
    source_article_content.initialize(store)
    with store.connect() as db:
        cap = db.execute(
            "INSERT INTO captures(source,feed_url,fetched_at,sha256,payload) VALUES(?,?,?,?,?)",
            ("bbc_business", PUBLISHERS["bbc_business"].feed, OBSERVED, "fixture", b"<rss/>"),
        ).lastrowid
        def add(key, url, published):
            return db.execute(
                "INSERT INTO articles(source,external_id,url,title,published_at,detected_at,capture_id)"
                " VALUES(?,?,?,?,?,?,?)",
                ("bbc_business", key, url, key, published, OBSERVED, cap),
            ).lastrowid

        add("current article", ARTICLE, "2026-09-08T13:13:00+00:00")
        for i in range(50):
            add(f"old {i}", f"https://www.bbc.com/news/articles/old-{i}",
                "2026-09-08T11:00:00+00:00")
    statements = []
    original_connect = collector.NewsStore.connect

    def traced(self):
        db = original_connect(self)
        db.set_trace_callback(statements.append)
        return db

    monkeypatch.setattr(collector.NewsStore, "connect", traced)
    result = collect_hourly_news(store, tmp_path / "claims",
                                 now=datetime.fromisoformat("2026-09-08T14:15:00+00:00"),
                                 adapter=MemoryAdapter())
    assert result["status"] == "COMPLETE"
    assert result["attempted"] == result["complete"] == 1
    assert result["pending_or_unverified"] == result["missing_or_failed"] == 0
    queries = [q for q in statements if "SELECT COUNT(*) FROM articles" in q]
    assert len(queries) == 2 and all("a.id IN (" in q for q in queries)
    assert not any("ORDER BY a.id DESC LIMIT" in q or "ORDER BY f.retry_after" in q
                   for q in statements)
    with store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM articles").fetchone()[0] == 51
        assert db.execute("SELECT COUNT(*) FROM article_full_text").fetchone()[0] == 1


def test_metadata_index_preparation_is_explicit_atomic_and_idempotent(tmp_path):
    module = source_article_content
    store = collector.NewsStore(tmp_path / "legacy.sqlite3")
    module.initialize(store)
    names = tuple(module._METADATA_INDEXES)
    with store.connect() as db:
        assert all(module._index_definition(db, name) == module._METADATA_INDEXES[name]
                   for name in names)
        for name in names:
            db.execute(f"DROP INDEX {name}")
        original = db.execute("SELECT * FROM article_full_text").fetchall()
    # Normal initialization of a pre-existing table must not migrate it.
    module.initialize(store)
    with store.connect() as db:
        assert all(module._index_definition(db, name) is None for name in names)
        db.execute(f"CREATE INDEX {names[1]} ON article_full_text(status)")
        wrong = module._index_definition(db, names[1])
        with pytest.raises(ValueError, match="Unexpected definition"):
            module.prepare_metadata_indexes(db)
        assert module._index_definition(db, names[0]) is None
        assert module._index_definition(db, names[1]) == wrong
        db.execute(f"DROP INDEX {names[1]}")
        module.prepare_metadata_indexes(db)
        module.prepare_metadata_indexes(db)
        assert all(module._index_definition(db, name) == module._METADATA_INDEXES[name]
                   for name in names)
        assert db.execute("SELECT * FROM article_full_text").fetchall() == original
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)


@pytest.mark.parametrize("mode", ("indexed", "missing", "wrong"))
def test_metadata_index_collection_preserves_retry_and_review(tmp_path, monkeypatch, mode):
    module = source_article_content
    store = collector.NewsStore(tmp_path / "retry.sqlite3")
    module.initialize(store)
    urls = [f"https://www.bbc.com/news/articles/{i}" for i in range(6)]
    for i, url in enumerate(urls):
        article = collector.Article(
            source="bbc_business", external_id=str(i), url=url, title=f"Fixture {i}",
            summary=None, published_at=None, detected_at=OBSERVED,
        )
        store.save(article.source, PUBLISHERS[article.source].feed, b"<rss/>", [article],
                   OBSERVED, None, None)
    with store.connect() as db:
        if mode != "indexed":
            for name in module._METADATA_INDEXES:
                db.execute(f"DROP INDEX {name}")
                if mode == "wrong":
                    db.execute(f"CREATE INDEX {name} ON article_full_text(status)")
        ids = [r[0] for r in db.execute("SELECT id FROM articles ORDER BY id")]
        rows = [
            (ids[0], "INCOMPLETE", "2000-01-01", None),
            (ids[1], "INCOMPLETE", "2999-01-01", None),
            (ids[2], "INCOMPLETE", "2000-01-01", "ACCESS_RESTRICTED_HTTP_403"),
            (ids[3], "REVIEW_REQUIRED", None, None),
            (ids[4], "NON_ARTICLE", None, None),
        ]
        db.executemany(
            "INSERT INTO article_full_text(article_id,status,observed_at,retry_after,error_code) "
            "VALUES(?,?,'2000-01-01',?,?)", rows,
        )
    seen, statements = [], []
    original_connect = collector.NewsStore.connect

    def traced(self):
        db = original_connect(self)
        db.set_trace_callback(statements.append)
        return db

    monkeypatch.setattr(collector.NewsStore, "connect", traced)

    def fetch(client, url, limit, *, source=None):
        seen.append(url)
        return ORIGINAL, "text/html", url

    result = module.collect_full_text(store.path, news_only=True, limit=4, fetch_original=fetch)
    assert seen == [urls[5], urls[0]]
    assert result["attempted"] == result["complete"] == 2
    assert result["pending_or_unverified"] == 3
    assert result["review_pending"] == 1
    assert result["missing_or_failed"] == 2
    hinted = [q for q in statements if "INDEXED BY article_full_text_" in q]
    assert bool(hinted) == (mode == "indexed")
    assert not any("CREATE INDEX article_full_text_" in q for q in statements)



def test_repeated_collection_cycles_close_all_store_connections(tmp_path, monkeypatch, capsys):
    original_connect = collector.NewsStore.connect
    retained = []

    def tracked_connect(store):
        connection = original_connect(store)
        retained.append(connection)
        return connection

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected network or model call")

    monkeypatch.setattr(collector.NewsStore, "connect", tracked_connect)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", forbidden)
    monkeypatch.setattr(automatic_news_pipeline, "ask_gemma", forbidden)
    monkeypatch.setattr(collector, "utc_now", lambda: OBSERVED)
    news_job = unified_collection_cli.news_job
    monkeypatch.setattr(unified_collection_cli, "news_job", partial(news_job, adapter=MemoryAdapter()))
    path = tmp_path / "lifetime.sqlite3"
    path.touch()
    for _ in range(10):
        monkeypatch.setattr(sys, "argv", [
            "unified_collection_cli", "--news-db", str(path),
            "--macro-db", str(tmp_path / "unused.sqlite3"),
            "--output-dir", str(tmp_path / "reports"), "--job", "news",
        ])
        unified_collection_cli.main()
        report = json.loads(capsys.readouterr().out)
        assert report["modelCalls"] == 0 and report["analysisPerformed"] is False
        assert retained
        # Keep references alive: no garbage collection can disguise leakage.
        for connection in retained:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                connection.execute("SELECT 1")
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT COUNT(*) FROM articles").fetchone() == (2,)
        assert db.execute(
            "SELECT COUNT(*) FROM article_full_text WHERE status='COMPLETE'"
        ).fetchone() == (1,)
        assert db.execute(
            "SELECT body, raw_payload FROM article_full_text WHERE status='COMPLETE'"
        ).fetchone() == (BODY, ORIGINAL)
