"""Read-only evidence separates raw story duplicates from event versions."""
from __future__ import annotations

import errno
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tris_market_event_intelligence.news_pipeline_evidence import inspect_news_pipeline

OBSERVED = datetime(2026, 11, 14, 15, 54, tzinfo=UTC)
NOW = datetime(2026, 11, 15, 0, 0, tzinfo=UTC)


def test_audit_existing_duplicate_provenance_without_modification(tmp_path: Path) -> None:
    path = tmp_path / "news.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript(
            """CREATE TABLE articles (
              id INTEGER PRIMARY KEY, source TEXT, url TEXT, title TEXT,
              detected_at TEXT
            );
            CREATE TABLE economic_events (
              id INTEGER PRIMARY KEY, article_id INTEGER,
              source TEXT, source_url TEXT
            );
            CREATE TABLE fetch_attempts (
              id INTEGER PRIMARY KEY, source TEXT, status TEXT,
              inserted INTEGER, completed_at TEXT
            );"""
        )
        for row in [
            (1, "bbc_business", "https://example.org/story?utm_source=rss",
             "Microsoft reports outage", "2026-11-13T20:11:59+00:00"),
            (2, "bbc_business", "https://example.org/story?utm_source=rss",
             "Microsoft reports outage", "2026-11-13T20:12:00+00:00"),
            (3, "bbc_world", "https://example.org/story?utm_source=other",
             "Microsoft reports outage", "2026-11-15T01:00:00+09:00"),
            (4, "bbc_world", "https://example.org/new",
             "New market results", "2026-11-14T18:00:00+00:00"),
        ]:
            db.execute("INSERT INTO articles VALUES (?,?,?,?,?)", row)
        for row in [
            (1, 1, "bbc_business", "https://example.org/story?utm_source=rss"),
            (2, 2, "bbc_business", "https://example.org/story?utm_source=rss"),
            (3, 3, "bbc_world", "https://example.org/story?utm_source=other"),
            (4, 4, "bbc_world", "https://example.org/new"),
            (5, 1, "bbc_business", "https://example.org/story?utm_source=rss"),
        ]:
            db.execute("INSERT INTO economic_events VALUES (?,?,?,?)", row)
        db.execute(
            "INSERT INTO fetch_attempts VALUES (1,'bbc_world','ok',1,?)",
            ("2026-11-14T19:00:00+00:00",),
        )
    before = path.read_bytes()
    report = inspect_news_pipeline(path, snapshot_observed_at=OBSERVED, as_of=NOW)
    assert report["status"] == "OBSERVED_READ_ONLY"
    assert report["same_source_exact_url_duplicate_articles"] == 1
    assert report["canonical_url_multirecord_groups"] == 1
    assert report["multiple_events_per_article"] == 1
    assert report["articles_first_seen_after_snapshot"] == 2
    assert report["latest_fetch_attempts"]["bbc_world"]["status"] == "ok"
    assert report["news_collection_active_verified"] is False
    assert report["database_modified"] is False
    assert path.read_bytes() == before


def test_legacy_schema_reports_unknown_instead_of_zero_duplicates(tmp_path: Path) -> None:
    db = tmp_path / "small.db"
    with sqlite3.connect(db) as connection:
        connection.executescript(
            "CREATE TABLE articles (id INTEGER PRIMARY KEY, title TEXT);"
            "CREATE TABLE economic_events (id INTEGER PRIMARY KEY, article_id INTEGER);"
        )
    result = inspect_news_pipeline(db, snapshot_observed_at=OBSERVED, as_of=NOW)
    assert result["status"] == "UNAVAILABLE_SCHEMA"
    assert "same_source_exact_url_duplicate_articles" not in result
    assert result["database_modified"] is False


def _large_fixture(path: Path, articles: int, events: int) -> None:
    with sqlite3.connect(path) as db:
        db.executescript(
            """CREATE TABLE articles(id INTEGER PRIMARY KEY, source TEXT, url TEXT,
               title TEXT, detected_at TEXT);
               CREATE TABLE economic_events(id INTEGER PRIMARY KEY, article_id INTEGER,
               source TEXT, source_url TEXT);
               CREATE TABLE fetch_attempts(id INTEGER PRIMARY KEY, source TEXT, status TEXT,
               inserted INTEGER, completed_at TEXT);"""
        )
        # 35 canonical duplicates span the first and last IDs, including a
        # same-source exact group and distinct malformed URLs.
        def rows():
            for i in range(1, articles + 1):
                if i == articles or i <= 34:
                    url = "https://example.org/story?utm_source=rss"
                elif 35 <= i <= 36:
                    url = "not a URL"
                else:
                    url = f"https://example.org/{i}"
                yield i, "source", url, "title", NOW.isoformat()

        db.executemany("INSERT INTO articles VALUES (?,?,?,?,?)", rows())
        db.executemany(
            "INSERT INTO economic_events VALUES (?,?,?,?)",
            ((i, articles, "source", "https://example.org/story")
             for i in range(1, events + 1)),
        )
        db.execute("INSERT INTO fetch_attempts VALUES (1,'source','old',1,?)", (NOW.isoformat(),))
        db.execute("INSERT INTO fetch_attempts VALUES (2,'source','ok',2,?)", (NOW.isoformat(),))


@pytest.mark.parametrize(("articles", "events"), [(50_000, 0), (50_001, 0),
                                                   (83_581, 5_485), (40, 50_000), (40, 50_001)])
def test_full_audit_above_previous_article_and_event_limits(
    tmp_path: Path, articles: int, events: int,
) -> None:
    path = tmp_path / "news.sqlite3"
    _large_fixture(path, articles, events)
    before = path.read_bytes()
    result = inspect_news_pipeline(path, snapshot_observed_at=OBSERVED, as_of=NOW)
    assert result["status"] == "OBSERVED_READ_ONLY"
    assert result["articles_total"] == articles
    assert result["events_total"] == events
    assert result["articles_first_seen_after_snapshot"] == articles
    assert result["same_source_exact_url_duplicate_articles"] == 35
    assert result["canonical_url_multirecord_groups"] == 1
    assert result["same_source_duplicate_samples"] == [
        {"original_article_id": 1, "duplicate_article_id": i, "source": "source",
         "url": "https://example.org/story?utm_source=rss"} for i in range(2, 22)
    ]
    assert result["canonical_group_event_samples"] == [
        {"article_ids": list(range(1, 31)), "event_ids": list(range(1, min(events, 30) + 1))}
    ]
    assert result["multiple_events_per_article"] == max(0, events - 1)
    assert result["latest_fetch_attempts"]["source"]["status"] == "ok"
    assert result["database_modified"] is False
    assert path.read_bytes() == before


def test_scratch_storage_exhaustion_is_explicit_not_a_fake_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "news.sqlite3"
    _large_fixture(path, 40, 5)
    before = path.read_bytes()

    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "fixture storage full")

    monkeypatch.setattr(
        "tris_market_event_intelligence.news_pipeline_evidence.tempfile.TemporaryDirectory",
        full,
    )
    result = inspect_news_pipeline(path, snapshot_observed_at=OBSERVED, as_of=NOW)
    assert result["status"] == "UNAVAILABLE_SCRATCH_RESOURCE"
    assert result["articles_total"] == 40
    assert "canonical_url_multirecord_groups" not in result
    assert result["database_modified"] is False
    assert path.read_bytes() == before


def test_exact_duplicate_keys_do_not_inherit_nocase_collation(tmp_path: Path) -> None:
    path = tmp_path / "case.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript(
            """CREATE TABLE articles(id INTEGER PRIMARY KEY, source TEXT COLLATE NOCASE,
               url TEXT COLLATE NOCASE, title TEXT, detected_at TEXT);
               CREATE TABLE economic_events(id INTEGER PRIMARY KEY, article_id INTEGER,
               source TEXT, source_url TEXT);"""
        )
        db.executemany(
            "INSERT INTO articles VALUES (?,?,?,?,?)",
            [(1, "source", "https://example.org/a", "title", NOW.isoformat()),
             (2, "SOURCE", "https://example.org/a", "title", NOW.isoformat()),
             (3, "source", "https://example.org/a", "title", NOW.isoformat())],
        )
    result = inspect_news_pipeline(path, snapshot_observed_at=OBSERVED, as_of=NOW)
    assert result["same_source_exact_url_duplicate_articles"] == 1
    assert result["same_source_duplicate_samples"][0]["duplicate_article_id"] == 3
