"""End-to-end bounded one-shot local pipeline, no real network/model calls."""
from __future__ import annotations

import fcntl
import hashlib
import json
import sqlite3
import sys
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from tris_market_event_intelligence.collector import NewsStore
from tris_market_event_intelligence.event_store import V3_PRODUCTION_VERSION, EventProcessor
from tris_market_event_intelligence.impact import ImpactResult
from tris_market_event_intelligence.integrated_pipeline import run_integrated_pass
from tris_market_event_intelligence.integrated_pipeline_cli import main
from tris_market_event_intelligence.news_collection_module import collection_lock
from tris_market_event_intelligence.operations import run_cycle
from tris_market_event_intelligence.source_article_content import initialize


def news_rss(*, age_seconds: int = 10) -> bytes:
    published = format_datetime(
        datetime.now(UTC) - timedelta(seconds=age_seconds),
        usegmt=True,
    )
    return (
        "<rss><channel><item><title>Federal funds rate</title>"
        "<link>https://www.federalreserve.gov/notice/1</link><guid>notice-1</guid>"
        "<description>The Committee raised the interest rate by 25 basis points.</description>"
        f"<pubDate>{published}</pubDate></item></channel></rss>"
    ).encode()


class EmptyLocalModel:
    model_id = "fake-local-gemma-contract"
    def __init__(self) -> None:
        self.calls = 0
    def analyze(self, event: object) -> ImpactResult:
        self.calls += 1
        return ImpactResult(impacts=[])


def fake_client(*, age_seconds: int = 10) -> httpx.Client:
    body = news_rss(age_seconds=age_seconds)
    return httpx.Client(transport=httpx.MockTransport(
        lambda _: httpx.Response(200, content=body),
    ))


def test_collect_extract_and_local_model_in_one_pass_then_idempotent(
    tmp_path: Path,
) -> None:
    path = tmp_path / "news.sqlite3"
    status = tmp_path / "reports" / "pass.json"
    model = EmptyLocalModel()
    with fake_client() as client:
        first = run_integrated_pass(
            path, selected_sources=("fed_monetary",),
            status_path=status, client=client, model=model,
            enable_local_analysis=True,
        )
    assert first["status"] == "healthy"
    assert first["collection"]["new_articles"] == 1
    assert first["event_extraction"]["events"] >= 1
    assert first["analysis"]["processed"] == 1
    assert len(first["analysis"]["selected_event_ids"]) == 1
    assert first["analysis"]["failed"] == first["analysis"]["deferred"] == 0
    assert first["model_invoked"] is True
    assert model.calls == 1
    assert json.loads(status.read_text())["analysis"]["processed"] == 1
    with fake_client() as client:
        second = run_integrated_pass(
            path, selected_sources=("fed_monetary",),
            client=client, model=model, enable_local_analysis=True,
        )
    assert second["collection"]["new_articles"] == 0
    assert second["analysis"]["selected_event_ids"] == []
    assert model.calls == 1


def test_default_pipeline_extracts_but_does_not_use_ai(tmp_path: Path) -> None:
    path = tmp_path / "news.sqlite3"
    with fake_client() as client:
        result = run_integrated_pass(
            path, selected_sources=("fed_monetary",), client=client,
        )
    assert result["status"] == "healthy"
    assert result["event_extraction"]["events"] >= 1
    assert result["analysis"]["enabled"] is False
    assert result["model_invoked"] is False
    assert result["market_coverage_verified"] is False


def test_old_publisher_date_defers_model_but_keeps_event_pending(tmp_path: Path) -> None:
    path = tmp_path / "news.sqlite3"
    model = EmptyLocalModel()
    with fake_client(age_seconds=3600) as client:
        result = run_integrated_pass(
            path, selected_sources=("fed_monetary",),
            client=client, model=model, enable_local_analysis=True,
            live_freshness_seconds=300,
        )
    assert result["analysis"]["deferred"] == 1
    assert result["analysis"]["processed"] == 0
    assert model.calls == 0
    assert result["model_invoked"] is False
    assert result["status"] == "degraded"
    import sqlite3
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM impact_runs").fetchone()[0] == 0


def test_failed_collect_skips_extraction_and_model(tmp_path: Path) -> None:
    path = tmp_path / "news.sqlite3"
    model = EmptyLocalModel()
    with httpx.Client(transport=httpx.MockTransport(
        lambda _: httpx.Response(503),
    )) as client:
        result = run_integrated_pass(
            path, selected_sources=("fed_monetary",),
            client=client, model=model, enable_local_analysis=True,
        )
    assert result["status"] == "blocked"
    assert result["analysis"]["selected_event_ids"] == []
    assert result["event_extraction"]["processed"] == 0
    assert model.calls == 0


def test_integrated_lock_denies_overlapping_pass_without_external_calls(
    tmp_path: Path,
) -> None:
    path = tmp_path / "news.sqlite3"
    lockpath = path.with_name(path.name + ".pipeline.lock")
    lockpath.touch()
    with lockpath.open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with httpx.Client(transport=httpx.MockTransport(
            lambda _: pytest.fail("No network if locked"),
        )) as client:
            result = run_integrated_pass(
                path, selected_sources=("fed_monetary",), client=client,
            )
        assert result["status"] == "already_running"
        assert result["model_invoked"] is False


def test_pipeline_rejects_implicit_model_and_invalid_limits(tmp_path: Path) -> None:
    path = tmp_path / "news.sqlite3"
    with pytest.raises(ValueError, match="local model required"):
        run_integrated_pass(path, enable_local_analysis=True)
    with pytest.raises(ValueError, match="without explicit"):
        run_integrated_pass(path, model=EmptyLocalModel())
    with pytest.raises(ValueError, match="1..1000"):
        run_integrated_pass(path, max_event_extraction=5000)


def test_cli_dry_run_never_writes_files_or_contacts_ollama(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    db = tmp_path / "untouched.sqlite3"
    status = tmp_path / "unwritten.json"
    with (
        patch.object(sys, "argv", [
            "market-event-integrated", "--db", str(db), "--status", str(status),
            "--sources", "fed_monetary", "--dry-run", "--enable-local-analysis",
        ]),
        patch("tris_market_event_intelligence.integrated_pipeline_cli.httpx.get",
              side_effect=AssertionError("No Ollama on dry run")),
    ):
        main()
    result = json.loads(capsys.readouterr().out)
    assert result["network_requests"] == 0
    assert result["filesystem_writes"] == 0
    assert result["model_invoked"] is False
    assert not db.exists() and not status.exists()


def test_cli_refuses_unknown_sources_before_network_and_model(tmp_path: Path) -> None:
    with patch.object(sys, "argv", [
        "market-event-integrated", "--sources", "fake",
        "--db", str(tmp_path / "db.sqlite3"), "--enable-local-analysis",
    ]), pytest.raises(SystemExit):
        main()
    assert list(tmp_path.iterdir()) == []


def test_cli_analysis_only_handles_precollected_news_while_collector_locked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "news.sqlite3"
    status = tmp_path / "integrated.json"
    with fake_client() as client:
        run_cycle(path, selected_sources=("fed_monetary",), client=client)
    with (
        collection_lock(path) as locked,
        patch.object(sys, "argv", [
            "market-event-integrated", "--db", str(path), "--status", str(status),
            "--sources", "fed_monetary", "--analysis-only",
        ]),
        patch("tris_market_event_intelligence.integrated_pipeline.run_cycle",
              side_effect=AssertionError("No collection in analysis-only mode")),
        patch.object(httpx.HTTPTransport, "handle_request",
                     side_effect=AssertionError("No network in extraction-only pass")),
    ):
        assert locked
        main()
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(status.read_text())
    assert report["status"] == "healthy"
    assert report["collection"] is None and report["collection_mode"] == "analysis_only"
    assert report["event_extraction"]["events"] >= 1
    assert not report["model_invoked"]


def test_integrated_analysis_only_gates_precollected_model_input(tmp_path: Path) -> None:
    path = tmp_path / "news.sqlite3"
    with fake_client() as client:
        run_cycle(path, selected_sources=("fed_monetary",), client=client)
    initialize(NewsStore(path))
    body = "The Committee raised the interest rate by 25 basis points."
    with sqlite3.connect(path) as db:
        db.execute("""
            INSERT INTO article_full_text (article_id,status,observed_at,body,body_sha256)
            VALUES (1,'COMPLETE',?,?,'invalid')
        """, (datetime.now(UTC).isoformat(), body))
    model = EmptyLocalModel()
    options = {
        "selected_sources": ("fed_monetary",), "collect": False,
        "enable_local_analysis": True, "model": model,
    }
    with patch("tris_market_event_intelligence.integrated_pipeline.run_cycle",
               side_effect=AssertionError("No collection in analysis-only mode")):
        invalid = run_integrated_pass(path, **options)
        assert not invalid["model_invoked"]
        with sqlite3.connect(path) as db:
            db.execute("UPDATE article_full_text SET body_sha256=? WHERE article_id=1",
                       (hashlib.sha256(body.encode()).hexdigest(),))
        valid = run_integrated_pass(path, **options)
        repeated = run_integrated_pass(path, **options)
    assert valid["model_invoked"] and model.calls == 1
    assert repeated["analysis"]["selected_event_ids"] == []


@pytest.mark.parametrize("total", [20, 50000, 50001, 83547])
def test_v3_bounded_representatives_preserve_history_and_replay(
    tmp_path: Path, total: int,
) -> None:
    path = tmp_path / "large-news.sqlite3"
    processor = EventProcessor(path)
    processor.initialize()
    initialize(processor.store)
    now = datetime.now(UTC)
    historical = (now - timedelta(days=2)).isoformat()
    current = now.isoformat()
    floor = total - 7
    sha = hashlib.sha256(b"fixture").hexdigest()
    candidates = [
        ("https://example.org/old?utm_source=new", "  SAME TITLE  ", "duplicate old"),
        ("https://example.org/first", "Fresh title", "fresh first"),
        ("https://example.org/first/?utm_medium=feed", "FRESH TITLE", "duplicate fresh"),
        ("invalid", "Invalid URL", "invalid one"),
        ("invalid", "Invalid URL", "invalid two"),
        ("https://example.org/media", "Media", "duplicate media"),
        ("https://example.org/picture", "Picture", "non-article fresh"),
    ]
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO captures VALUES (1,?,?,?,?,?)",
                   ("fixture", "https://example.org/feed", historical, sha, b"fixture"))
        db.executemany(
            "INSERT INTO articles VALUES (?,?,?,?,?,?,?,?,1)",
            ((i, "fixture", str(i),
              "https://example.org/old" if i == 1 else
              "https://example.org/media" if i == 2 else f"https://example.org/{i}",
              "Same title" if i == 1 else "Media" if i == 2 else f"Archive {i}",
              "historical", historical, historical) for i in range(1, floor + 1)),
        )
        db.execute("INSERT INTO extraction_runs VALUES (1,'multi-v2',?)", (historical,))
        db.execute("INSERT INTO article_full_text (article_id,status,observed_at) "
                   "VALUES (2,'NON_ARTICLE',?)", (historical,))
        db.executemany(
            "INSERT INTO articles VALUES (?,?,?,?,?,?,?,?,1)",
            ((floor + i, "fixture", str(floor + i), url, title, summary, current, current)
             for i, (url, title, summary) in enumerate(candidates, start=1)),
        )
        db.execute("INSERT INTO article_full_text (article_id,status,observed_at) "
                   "VALUES (?,'NON_ARTICLE',?)", (floor + 7, current))
    options = {
        "extractor_version": V3_PRODUCTION_VERSION,
        "after_article_id": floor,
        "received_since": now - timedelta(seconds=1),
    }
    # The duplicate after a checkpoint or prior batch must never be reclassified.
    with patch("tris_market_event_intelligence.event_store.preview_news_event_v3",
               return_value=None) as extract:
        assert processor.process_pending(batch_size=2, **options).processed == 2
        assert processor.process_pending(batch_size=2, **options).processed == 2
        assert processor.process_pending(batch_size=2, **options).processed == 2
        assert processor.process_pending(batch_size=2, **options).processed == 1
        assert processor.process_pending(batch_size=2, **options).processed == 0
        assert [call.args[2] for call in extract.call_args_list] == [
            "fresh first", "invalid one", "invalid two",
        ]
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM articles").fetchone()[0] == total
        assert db.execute("SELECT article_id FROM extraction_runs WHERE extractor_version=? "
                          "ORDER BY article_id", (V3_PRODUCTION_VERSION,)).fetchall() == [
            (i,) for i in range(floor + 1, total + 1)
        ]
        assert db.execute("SELECT COUNT(*) FROM economic_events").fetchone()[0] == 0
