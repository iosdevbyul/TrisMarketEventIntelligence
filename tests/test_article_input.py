"""Admission at the existing SQLite boundary, with no migrations."""
from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import FrozenInstanceError

import pytest

from tris_market_event_intelligence.article_input import SCHEMA_VERSION
from tris_market_event_intelligence.gemma_original_article_batch_cli import (
    _verified_article_inputs,
    verified_articles,
)

BODY = "Example Works reopened its shop."
PAGE = f"<html><article><p>{BODY}</p></article></html>".encode()
URL = "https://www.bbc.com/news/articles/example"


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def test_verified_inputs_reject_bad_evidence_individually(tmp_path):
    path = tmp_path / "news.sqlite3"
    clock = "2026-09-08T13:13:00+00:00"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE articles (
                id INTEGER PRIMARY KEY, source TEXT, url TEXT, title TEXT, published_at TEXT,
                detected_at TEXT, external_id TEXT, capture_id INTEGER
            );
            CREATE TABLE article_full_text (
                article_id INTEGER PRIMARY KEY, status TEXT, body TEXT, body_sha256 TEXT,
                observed_at TEXT, raw_sha256 TEXT, raw_payload BLOB, content_url TEXT,
                format TEXT, sparse_pages TEXT
            );
        """)
        variants = {
            1: ("COMPLETE", BODY, sha(BODY.encode()), PAGE, sha(PAGE), URL, "[]"),
            2: ("COMPLETE", BODY, "invalid", PAGE, sha(PAGE), URL, "[]"),
            3: ("COMPLETE", BODY, sha(BODY.encode()), PAGE, "invalid", URL, "[]"),
            4: ("REVIEW_REQUIRED", BODY, sha(BODY.encode()), PAGE, sha(PAGE), URL, "[]"),
            5: ("COMPLETE", BODY, sha(BODY.encode()), PAGE, sha(PAGE), URL, "[1]"),
            6: ("COMPLETE", BODY + " Extra.", sha((BODY + " Extra.").encode()),
                PAGE, sha(PAGE), URL, "[]"),
            7: ("COMPLETE", BODY, sha(BODY.encode()), None, None, URL, "[]"),
            8: ("COMPLETE", BODY, sha(BODY.encode()), PAGE, sha(PAGE),
                "https://[malformed", "[]"),
            9: ("COMPLETE", BODY, sha(BODY.encode()), PAGE, sha(PAGE), URL, "[]"),
        }
        for article_id, (status, body, body_sha, raw, raw_sha, url, sparse) in variants.items():
            db.execute("INSERT INTO articles VALUES (?,?,?,?,?,?,?,?)", (
                article_id, "bbc_business", URL, "Reopening", None, clock, str(article_id), 1,
            ))
            db.execute("INSERT INTO article_full_text VALUES (?,?,?,?,?,?,?,?,'HTML',?)", (
                article_id, status, body, body_sha, clock, raw_sha, raw, url, sparse,
            ))
    packets, coverage = _verified_article_inputs(path, None)
    assert [packet.article_id for packet in packets] == [1, 9]
    assert coverage == {"completeRows": 8, "validCompleteRows": 2,
                        "invalidRowsExcluded": 6, "selected": 2}
    assert packets[0].schema_version == SCHEMA_VERSION
    assert packets[0].published_at is None
    assert packets[0].detected_at == clock and packets[0].observed_at == clock
    assert packets[0].raw_sha256 == sha(PAGE)
    assert packets[0].body_sha256 == sha(BODY.encode())
    assert packets[0].provenance.discovery_capture_id == 1
    assert packets[0].provenance.content_url == URL
    with pytest.raises(FrozenInstanceError):
        packets[0].body = "Changed"
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM article_full_text").fetchone()[0] == 9


def test_legacy_body_verified_without_fabricating_provenance(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE articles (id INTEGER, source TEXT, title TEXT, url TEXT,
                                   published_at TEXT, detected_at TEXT);
            CREATE TABLE article_full_text (article_id INTEGER, status TEXT,
                                            body TEXT, body_sha256 TEXT);
        """)
        db.execute("INSERT INTO articles VALUES (1,'bbc_business','Reopening',?,NULL,NULL)", (URL,))
        db.execute("INSERT INTO article_full_text VALUES (1,'COMPLETE',?,?)",
                   (BODY, sha(BODY.encode())))
    packets, _ = _verified_article_inputs(path, None)
    assert len(packets) == 1
    packet = packets[0]
    assert packet.body == BODY and packet.provenance.availability == "LEGACY_BODY_ONLY"
    assert packet.raw_sha256 is packet.observed_at is packet.detected_at is None
    assert packet.provenance.content_url is packet.provenance.external_id is None
    assert verified_articles(path, None)[0] == [{**packet.model_article(), "body": BODY}]
