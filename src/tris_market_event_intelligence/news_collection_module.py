"""Replaceable news acquisition using the existing RSS and full-text stores.

An adapter supplies discovery responses and original article bytes. Source
parsing, SQLite identity, normalization and retry policy belong to this module's
shared collection path. Adapters must not write to the database.
"""
from __future__ import annotations

import fcntl
import json
import os
import sqlite3
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol

import httpx

from tris_market_event_intelligence.collector import NewsStore, OfficialNewsCollector
from tris_market_event_intelligence.news_source_provider import (
    PUBLISHERS,
    NewsSourceProvider,
    accepts,
    canonical_url,
)
from tris_market_event_intelligence.source_article_content import collect_full_text


class NewsAcquisitionAdapter(NewsSourceProvider, Protocol):
    """Supply RSS responses and bounded originals with their final URLs.

    A missing original can raise OSError, httpx.HTTPError or ContentError;
    the standard full-text queue records the outcome and continues.
    """

    def fetch_article(
        self, client: httpx.Client, url: str, limit: int, *, source: str | None = None,
    ) -> tuple[bytes, str, str]: ...


@contextmanager
def collection_lock(path: Path) -> Iterator[bool]:
    """Share the legacy cycle lock with the standalone news job."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path.with_name(path.name + ".cycle.lock"), os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(fd, "w") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True



# Existing registered economic/industry-oriented feeds only. New publishers
# remain a separate source-admission decision; this never crawls a portal.
HOURLY_SOURCES = frozenset({
    "bbc_business", "bbc_technology", "hankyung_all", "mk_all",
    "yna_economy", "cnbc_top", "asiaeconomy_all", "sedaily_all",
    "edaily_all", "etnews_economy", "zdnet_kr", "techcrunch_all",
    "marketwatch_top",
})
HOURLY_LIMIT = 10
KST = timezone(timedelta(hours=9))


def _title_identity(title: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKC", title).casefold() if c.isalnum()
    )


def hourly_window(now: datetime) -> tuple[datetime, datetime]:
    if now.tzinfo is None:
        raise ValueError("Hourly collection requires an aware timestamp")
    end = now.astimezone(KST).replace(minute=0, second=0, microsecond=0)
    return end - timedelta(hours=1), end


def hourly_candidates(store: NewsStore, now: datetime) -> tuple[int, ...]:
    """Latest unique, never-attempted articles in the preceding completed hour.

    Exact canonical URLs and normalized titles are deduplicated. This is not
    an assertion that different headlines about one event are duplicates.
    """
    start, end = hourly_window(now)
    sources = tuple(sorted(HOURLY_SOURCES.intersection(PUBLISHERS)))
    placeholders = ",".join("?" for _ in sources)
    with store.transaction() as db:
        # Fresh installations may not have article_full_text until capture.
        has_text = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='article_full_text'"
        ).fetchone()
        join = ("LEFT JOIN article_full_text f ON f.article_id=a.id" if has_text else "")
        untouched = "AND f.article_id IS NULL" if has_text else ""
        candidates = db.execute(
            f"""SELECT a.id,a.url,a.title,a.source FROM articles a {join}
                WHERE a.source IN ({placeholders}) AND a.published_at>=?
                AND a.published_at<? {untouched}
                ORDER BY a.published_at DESC,a.id DESC""",
            (*sources, start.astimezone(UTC).isoformat(), end.astimezone(UTC).isoformat()),
        ).fetchall()
        known_urls, known_titles = set(), set()
        if has_text and candidates:
            for url, title in db.execute(
                "SELECT a.url,a.title FROM articles a JOIN article_full_text f ON f.article_id=a.id"
            ):
                known_urls.add(canonical_url(url))
                known_titles.add(_title_identity(title))
    selected = []
    for article_id, url, title, source in candidates:
        if not accepts(source, url):
            continue
        url_key, title_key = canonical_url(url), _title_identity(title)
        if not title_key or url_key in known_urls or title_key in known_titles:
            continue
        known_urls.add(url_key)
        known_titles.add(title_key)
        selected.append(article_id)
        if len(selected) == HOURLY_LIMIT:
            break
    return tuple(selected)


def collect_hourly_news(
    store: NewsStore, claim_dir: Path, *, now: datetime | None = None,
    client: httpx.Client | None = None, adapter: NewsAcquisitionAdapter | None = None,
    fulltext_collector=collect_full_text,
) -> dict:
    """One durable claim per completed KST hour, at most ten body attempts.

    Called under collection_lock. Even an interrupted claim must not be
    automatically replayed; the regular collection remains separate.
    """
    now = now or datetime.now(UTC)
    start, end = hourly_window(now)
    claim_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    claim = claim_dir / (start.strftime("%Y%m%dT%H") + ".json")
    result = {
        "kind": "hourly_top10", "window_start": start.isoformat(),
        "window_end": end.isoformat(), "attempted": 0, "complete": 0,
        "incomplete": 0, "selected": 0,
    }
    if claim.exists():
        return {**result, "status": "ALREADY_CLAIMED"}
    selected = hourly_candidates(store, now)
    result["selected"] = len(selected)
    try:
        fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return {**result, "status": "ALREADY_CLAIMED"}
    with os.fdopen(fd, "w") as f:
        json.dump({"window_start": result["window_start"], "article_ids": selected}, f)
        f.flush()
        os.fsync(f.fileno())
    if not selected:
        return {**result, "status": "NO_NEW_ARTICLES"}
    options = {"fetch_original": adapter.fetch_article} if adapter is not None else {}
    try:
        capture = fulltext_collector(
            store.path, limit=len(selected), repair_ids=selected,
            media_only=True, client=client, targeted_report=True, **options,
        )
    except (OSError, ValueError, sqlite3.Error, httpx.HTTPError) as exc:
        return {**result, "status": "PARTIAL", "outcome_unknown": len(selected),
                "error": type(exc).__name__}
    return {**result, **capture, "kind": "hourly_top10"}

def collect_news(
    store: NewsStore, *, feeds: dict[str, str], batches: int,
    media_only: bool = False, news_only: bool = False, client: httpx.Client | None = None,
    adapter: NewsAcquisitionAdapter | None = None,
    rss_factory=OfficialNewsCollector, fulltext_collector=collect_full_text,
    hourly_claim_dir: Path | None = None,
) -> tuple[dict, list[dict]]:
    """Discover and capture under the caller's collection lock.

    The adapter owns original requests for its news scope. Legacy broad
    full-text passes keep the existing SEC handling when using native collection.
    """
    if adapter is not None and not media_only:
        news_only = True
    rss_options = {"provider": adapter} if adapter is not None else {}
    discovery = rss_factory(store, client=client, feeds=feeds, **rss_options).collect_once()
    capture_options = {}
    if media_only:
        capture_options["media_only"] = True
    if news_only:
        capture_options["news_only"] = True
    if adapter is not None:
        capture_options["fetch_original"] = adapter.fetch_article
    captures = []
    if hourly_claim_dir is not None:
        try:
            captures.append(collect_hourly_news(
                store, hourly_claim_dir, client=client, adapter=adapter,
                fulltext_collector=fulltext_collector,
            ))
        except (OSError, ValueError, sqlite3.Error, httpx.HTTPError) as exc:
            # Optional supplemental work must not prevent the regular lane.
            captures.append({"kind": "hourly_top10", "status": "PARTIAL",
                             "attempted": 0, "complete": 0, "incomplete": 0,
                             "error": type(exc).__name__})
    for _ in range(batches):
        capture = fulltext_collector(store.path, client=client, **capture_options)
        captures.append(capture)
        if not capture["attempted"]:
            break
    return discovery, captures
