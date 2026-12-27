"""Versioned, immutable SQLite-to-Intelligence contract for original articles."""
from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime

from tris_market_event_intelligence.news_content_quality import classify
from tris_market_event_intelligence.news_source_provider import PUBLISHERS, accepts
from tris_market_event_intelligence.source_article_content import (
    ContentError,
    publisher_html_capture,
)

SCHEMA_VERSION = "verified_article_v1"


class ArticleInputError(ValueError):
    """A single stored article is unsuitable for input."""


def _has_clock(value: str | None) -> bool:
    try:
        return datetime.fromisoformat(value).utcoffset() is not None
    except (TypeError, ValueError, OverflowError):
        return False


def verify_body(
    *, body: str, digest: str, url: str, title: str, sparse: str | None,
    source: str | None, content_url: str | None, content_format: str | None,
    raw_payload: bytes | None, raw_digest: str | None,
) -> None:
    """Check the exact stored prompt text and any available original."""
    if not isinstance(body, str) or not isinstance(digest, str):
        raise ArticleInputError("BODY_HASH_MISSING")
    try:
        quality = classify(body, url=url, title=title, digest=digest, sparse=sparse)
        if quality != "TEXT_CANDIDATE":
            raise ArticleInputError(quality)
        if content_url and classify(body, url=content_url) != "TEXT_CANDIDATE":
            raise ArticleInputError("CONTENT_URL_REVIEW_REQUIRED")
    except ArticleInputError:
        raise
    except (ValueError, TypeError, AttributeError) as exc:
        raise ArticleInputError("INVALID_BODY_METADATA") from exc
    if raw_payload is None and raw_digest is None:
        if content_url:
            raise ArticleInputError("ORIGINAL_MISSING")
        return  # Legacy complete rows have body evidence only.
    if (not isinstance(raw_payload, bytes) or not raw_payload
            or hashlib.sha256(raw_payload).hexdigest() != raw_digest):
        raise ArticleInputError("RAW_HASH_MISMATCH")
    if source in PUBLISHERS and content_format == "HTML":
        if not content_url or not accepts(source, url) or not accepts(source, content_url):
            raise ArticleInputError("PUBLISHER_URL_UNVERIFIED")
        try:
            replay = publisher_html_capture(raw_payload, content_url, source)
        except ContentError as exc:
            raise ArticleInputError("PUBLISHER_BODY_UNVERIFIED") from exc
        if replay["body_sha256"] != digest:
            raise ArticleInputError("PUBLISHER_BODY_MISMATCH")


@dataclass(frozen=True, slots=True)
class ArticleProvenance:
    external_id: str | None
    discovery_capture_id: int | None
    content_url: str | None
    content_format: str | None
    availability: str


@dataclass(frozen=True, slots=True)
class ArticleInput:
    article_id: int
    source: str
    url: str
    title: str
    published_at: str | None
    detected_at: str | None
    observed_at: str | None
    body: str
    body_sha256: str
    raw_sha256: str | None
    status: str
    provenance: ArticleProvenance
    schema_version: str = field(default=SCHEMA_VERSION, init=False)

    @classmethod
    def from_row(cls, row: sqlite3.Row, *, raw_payload: bytes | None = None) -> ArticleInput:
        if row["capture_status"] != "COMPLETE":
            raise ArticleInputError("CAPTURE_NOT_COMPLETE")
        if (type(row["id"]) is not int or row["id"] < 1 or
                any(not isinstance(row[key], str) or not row[key].strip()
                    for key in ("source", "url", "title"))):
            raise ArticleInputError("ARTICLE_IDENTITY_MISSING")
        if any(row[key] is not None and not isinstance(row[key], str)
               for key in ("published_at", "detected_at", "body_observed_at")):
            raise ArticleInputError("INVALID_ARTICLE_CLOCK")
        verify_body(
            body=row["body"], digest=row["body_sha256"], url=row["url"], title=row["title"],
            sparse=row["sparse_pages"], source=row["source"], content_url=row["content_url"],
            content_format=row["content_format"],
            raw_payload=raw_payload if raw_payload is not None else row["raw_payload"],
            raw_digest=row["raw_sha256"],
        )
        availability = "LEGACY_BODY_ONLY"
        if row["raw_sha256"] is not None:
            availability = "RAW_VERIFIED_LEGACY_PROVENANCE"
            if (row["external_id"] and row["capture_id"] and row["content_url"]
                    and row["content_format"] and _has_clock(row["detected_at"])
                    and _has_clock(row["body_observed_at"])):
                availability = "RAW_VERIFIED"
        return cls(
            article_id=row["id"], source=row["source"], url=row["url"], title=row["title"],
            published_at=row["published_at"], detected_at=row["detected_at"],
            observed_at=row["body_observed_at"], body=row["body"], body_sha256=row["body_sha256"],
            raw_sha256=row["raw_sha256"], status=row["capture_status"],
            provenance=ArticleProvenance(
                row["external_id"], row["capture_id"], row["content_url"],
                row["content_format"], availability,
            ),
        )

    def model_article(self) -> dict:
        """Keep the existing model metadata and hashed body projection stable."""
        return {
            "articleId": self.article_id, "source": self.source,
            "title": self.title, "url": self.url, "publishedAt": self.published_at,
            "detectedAt": self.detected_at, "bodySha256": self.body_sha256,
        }


def _optional_sql(db: sqlite3.Connection, table: str, alias: str, fields: dict) -> str:
    columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
    return ", ".join(
        f"{alias + '.' + name if name in columns else 'NULL'} AS {output}"
        for name, output in fields.items()
    )


def body_provenance_sql(db: sqlite3.Connection, *, include_raw: bool = True) -> str:
    fields = {
        "observed_at": "body_observed_at", "raw_sha256": "raw_sha256", "content_url": "content_url",
        "format": "content_format", "sparse_pages": "sparse_pages",
        "error_code": "content_error",
    }
    if include_raw:
        fields["raw_payload"] = "raw_payload"
    projection = _optional_sql(db, "article_full_text", "f", fields)
    return projection if include_raw else projection + ", NULL AS raw_payload"


def article_input_sql(db: sqlite3.Connection, *, include_raw: bool = True) -> str:
    """Projection with compatible NULLs for unavailable historical provenance."""
    discovery = _optional_sql(db, "articles", "a", {
        "external_id": "external_id", "capture_id": "capture_id",
    })
    return (
        "a.id, a.source, a.title, a.url, a.published_at, a.detected_at, "
        f"f.status AS capture_status, f.body, f.body_sha256, {discovery}, "
        f"{body_provenance_sql(db, include_raw=include_raw)}"
    )
