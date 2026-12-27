"""Replaceable news acquisition using the existing RSS and full-text stores.

An adapter supplies discovery responses and original article bytes. Source
parsing, SQLite identity, normalization and retry policy belong to this module's
shared collection path. Adapters must not write to the database.
"""
from __future__ import annotations

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

import httpx

from tris_market_event_intelligence.collector import NewsStore, OfficialNewsCollector
from tris_market_event_intelligence.news_source_provider import NewsSourceProvider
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


def collect_news(
    store: NewsStore, *, feeds: dict[str, str], batches: int,
    media_only: bool = False, news_only: bool = False, client: httpx.Client | None = None,
    adapter: NewsAcquisitionAdapter | None = None,
    rss_factory=OfficialNewsCollector, fulltext_collector=collect_full_text,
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
    for _ in range(batches):
        capture = fulltext_collector(store.path, client=client, **capture_options)
        captures.append(capture)
        if not capture["attempted"]:
            break
    return discovery, captures
