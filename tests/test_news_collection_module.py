"""Exercise the collection and Intelligence CLI handoff without network or inference."""
from __future__ import annotations

import json
import sqlite3
import sys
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
