"""Automatic news-to-Gemma pipeline offline regression tests."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from unittest.mock import patch

import pytest

from tris_market_event_intelligence.automatic_news_pipeline import main, process
from tris_market_event_intelligence.dashboard_server import snapshot
from tris_market_event_intelligence.local_ai_adapter import LocalInferenceFailure


def test_news_analysis_persisted_and_idempotent(tmp_path):
    path = tmp_path / "news.sqlite3"
    body = "The central bank changed its policy guidance and discussed inflation."
    digest = hashlib.sha256(body.encode()).hexdigest()
    with sqlite3.connect(path) as db:
        db.executescript("""
        CREATE TABLE articles (
          id INTEGER PRIMARY KEY, source TEXT, url TEXT, title TEXT, summary TEXT,
          published_at TEXT, detected_at TEXT
        );
        CREATE TABLE article_full_text (
          article_id INTEGER PRIMARY KEY, status TEXT, body TEXT, body_sha256 TEXT,
          sparse_pages TEXT
        );
        """)
        db.execute("INSERT INTO articles VALUES (1,?,?,?,?,?,?)", (
            "fed_monetary", "https://example.org/1", "New guidance", "summary",
            "2026-11-20T10:00:00+00:00", "2026-11-20T10:01:00+00:00",
        ))
        db.execute("INSERT INTO article_full_text VALUES (1,'COMPLETE',?,?,?)",
                   (body, digest, "[]"))
    result = {
        "summary": "Guidance change", "limitations": "Conditional impact",
        "impacts": [{
            "target": "Technology", "direction": "DOWN", "reason": "Higher discount rates",
            "evidence_id": "E1", "evidence_quote": body,
        }],
    }
    with patch(
        "tris_market_event_intelligence.automatic_news_pipeline.ask_gemma",
        return_value=result,
    ) as ask:
        first = process(path, collect=False, limit=3)
        second = process(path, collect=False, limit=3)
    assert first["completed"] == 1
    assert second["completed"] == 0
    assert ask.call_count == 1
    report = snapshot(path)
    assert report["articles"][0]["automaticStatus"] == "COMPLETED"
    assert report["automaticAnalysisCounts"] == {"COMPLETED": 1, "FAILED": 0}
    assert report["automaticFailureCodes"] == {}
    saved = json.loads(report["articles"][0]["automaticAnalysis"])
    assert {key: saved[key] for key in result} == result
    assert saved["_repeatability"]["status"] == "SINGLE_RUN_UNVERIFIED"
    assert saved["_repeatability"]["semanticCorrectnessVerified"] is False
    with sqlite3.connect(path) as db:
        assert db.execute(
            "SELECT attempts FROM automatic_news_analyses"
        ).fetchone()[0] == 1


def test_missing_fulltext_does_not_invoke_model(tmp_path):
    path = tmp_path / "news.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript("""
        CREATE TABLE articles (
          id INTEGER PRIMARY KEY, source TEXT, url TEXT, title TEXT, summary TEXT,
          published_at TEXT, detected_at TEXT
        );
        INSERT INTO articles VALUES
          (1,'fed','https://example.org','Headline',NULL,NULL,'2026-11-20');
        """)
    with patch(
        "tris_market_event_intelligence.automatic_news_pipeline.ask_gemma"
    ) as ask:
        report = process(path, collect=False)
    assert report["completed"] == 0
    ask.assert_not_called()


def test_error_is_saved_and_not_immediately_retried(tmp_path):
    path = tmp_path / "news.sqlite3"
    body = "A sufficiently long source sentence of new public information."
    digest = hashlib.sha256(body.encode()).hexdigest()
    with sqlite3.connect(path) as db:
        db.executescript("""
        CREATE TABLE articles (
          id INTEGER PRIMARY KEY, source TEXT, url TEXT, title TEXT, summary TEXT,
          published_at TEXT, detected_at TEXT
        );
        CREATE TABLE article_full_text (
          article_id INTEGER PRIMARY KEY, status TEXT, body TEXT, body_sha256 TEXT,
          sparse_pages TEXT
        );
        INSERT INTO articles VALUES
          (1,'fed','https://example.org','Headline',NULL,NULL,'2026-11-20');
        """)
        db.execute("INSERT INTO article_full_text VALUES (1,'COMPLETE',?,?,?)",
                   (body, digest, "[]"))
    with patch(
        "tris_market_event_intelligence.automatic_news_pipeline.ask_gemma",
        side_effect=ValueError("invalid model response"),
    ) as ask:
        first = process(path, collect=False)
        second = process(path, collect=False)
    assert first["failed"] == 1
    assert second["failed"] == 0
    assert ask.call_count == 1
    assert snapshot(path)["articles"][0]["automaticStatus"] == "FAILED"


def test_degraded_collector_is_not_reported_as_healthy(tmp_path):
    path = tmp_path / "news.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE articles (id INTEGER PRIMARY KEY)")
    with patch(
        "tris_market_event_intelligence.automatic_news_pipeline.run_cycle",
        return_value={"status": "degraded", "successful_sources": 7, "total_sources": 8},
    ):
        result = process(path, collect=True)
    assert result["status"] == "DEGRADED_COLLECTION"
    assert result["collectionHealthy"] is False
    assert result["collectionStatus"] == "degraded"
    assert result["completed"] == 0
    assert result["failed"] == 0


def test_cli_collection_is_opt_in_and_skip_collection_remains_an_alias(tmp_path, capsys):
    path = tmp_path / "news.sqlite3"
    path.touch()
    with patch(
        "tris_market_event_intelligence.automatic_news_pipeline.run_cycle",
        return_value={"status": "healthy"},
    ) as run:
        for flags in ([], ["--skip-collection"], ["--analysis-only"], ["--collect"]):
            with patch.object(sys, "argv", ["automatic_news_pipeline", "--db", str(path), *flags]):
                main()
            report = json.loads(capsys.readouterr().out)
            assert report["status"] == "COMPLETED"
            assert report["collectionStatus"] == ("healthy" if flags == ["--collect"] else None)
        run.assert_called_once()
        with (
            patch.object(sys, "argv", ["automatic_news_pipeline", "--analysis-only", "--collect"]),
            pytest.raises(SystemExit),
        ):
            main()


def test_newest_news_not_starved_by_existing_historical_backlog(tmp_path):
    path = tmp_path / "news.sqlite3"
    body = "The central bank described a significant updated policy decision."
    digest = hashlib.sha256(body.encode()).hexdigest()
    with sqlite3.connect(path) as db:
        db.executescript("""
        CREATE TABLE articles (
          id INTEGER PRIMARY KEY, source TEXT, url TEXT, title TEXT, summary TEXT,
          published_at TEXT, detected_at TEXT
        );
        CREATE TABLE article_full_text (
          article_id INTEGER PRIMARY KEY, status TEXT, body TEXT, body_sha256 TEXT,
          sparse_pages TEXT
        );
        """)
        for article_id in range(1, 13):
            db.execute(
                "INSERT INTO articles VALUES (?,?,?,?,?,?,?)",
                (article_id, "fed_all", f"https://example.org/{article_id}",
                 f"Policy {article_id}", None, "2026-11-20T00:00:00+00:00",
                 "2026-11-20T00:01:00+00:00"),
            )
            db.execute(
                "INSERT INTO article_full_text VALUES (?,'COMPLETE',?,?,?)",
                (article_id, body, digest, "[]"),
            )
    answer = {"summary": "Policy news", "limitations": "Uncertain impact", "impacts": []}
    with patch(
        "tris_market_event_intelligence.automatic_news_pipeline.ask_gemma",
        return_value=answer,
    ):
        report = process(path, collect=False, limit=3)
    assert report["completed"] == 3
    selected = [row["articleId"] for row in report["results"]]
    assert 12 in selected
    assert 1 in selected
    assert len(set(selected)) == 3


def test_sec_only_analyses_include_partial_scope_and_exclude_news(tmp_path):
    path = tmp_path / "news.sqlite3"
    body = "The issuer announced a material contract."
    digest = hashlib.sha256(body.encode()).hexdigest()
    with sqlite3.connect(path) as db:
        db.executescript("""
        CREATE TABLE articles (
          id INTEGER PRIMARY KEY, source TEXT, url TEXT, title TEXT, summary TEXT,
          published_at TEXT, detected_at TEXT
        );
        CREATE TABLE article_full_text (
          article_id INTEGER PRIMARY KEY, status TEXT, body TEXT, body_sha256 TEXT,
          sparse_pages TEXT, format TEXT, error_code TEXT
        );
        """)
        for article_id, source, fmt, error in (
            (1, "bbc_business", "HTML", None),
            (2, "sec_8k_789019", "SEC_BUNDLE_PARTIAL", "SEC_EXHIBIT_EMPTY_CONTENT"),
            (3, "sec_8k_1045810", "SEC_BUNDLE", None),
            (4, "sec_8k_2488", "HTML", None),
        ):
            db.execute("INSERT INTO articles VALUES (?,?,?,?,?,?,?)", (
                article_id, source, "https://example.org/filing", "Disclosure", None,
                "2026-11-20T10:00:00+00:00", "2026-11-20T10:01:00+00:00",
            ))
            db.execute("INSERT INTO article_full_text VALUES (?,'COMPLETE',?,?,?,?,?)",
                       (article_id, body, digest, "[]", fmt, error))
    def answer(_client, _model, request):
        assert request["article"]["source"].startswith("sec_8k_")
        return {"summary": "Material contract", "limitations": "Limited", "impacts": []}
    with patch(
        "tris_market_event_intelligence.automatic_news_pipeline.ask_gemma",
        side_effect=answer,
    ) as ask:
        first = process(path, collect=False, sec_only=True, limit=24)
        second = process(path, collect=False, sec_only=True, limit=24)
    assert first["completed"] == 2
    assert second["completed"] == 0
    assert ask.call_count == 2
    assert not first["forecastPrecommitmentsEnabled"]
    with sqlite3.connect(path) as db:
        raw = db.execute(
            "SELECT analysis_json FROM automatic_news_analyses WHERE article_id=2"
        ).fetchone()[0]
    scope = json.loads(raw)["_sourceScope"]
    assert scope["scope"] == "PRIMARY_WITH_PARTIAL_EXHIBITS"
    assert scope["missingEvidence"] == "SEC_EXHIBIT_EMPTY_CONTENT"
    assert scope["historicalResearchOnly"]


def test_infrastructure_failure_is_not_recorded_as_market_analysis(tmp_path):
    path = tmp_path / "news.sqlite3"
    body = "A sufficiently long source sentence of new public information."
    digest = hashlib.sha256(body.encode()).hexdigest()
    with sqlite3.connect(path) as db:
        db.executescript("""
        CREATE TABLE articles (
          id INTEGER PRIMARY KEY, source TEXT, url TEXT, title TEXT, summary TEXT,
          published_at TEXT, detected_at TEXT
        );
        CREATE TABLE article_full_text (
          article_id INTEGER PRIMARY KEY, status TEXT, body TEXT, body_sha256 TEXT,
          sparse_pages TEXT
        );
        INSERT INTO articles VALUES
          (1,'fed','https://example.org','Headline',NULL,NULL,'2026-11-20');
        """)
        db.execute("INSERT INTO article_full_text VALUES (1,'COMPLETE',?,?,?)",
                   (body, digest, "[]"))
    with patch(
        "tris_market_event_intelligence.automatic_news_pipeline.ask_gemma",
        side_effect=LocalInferenceFailure("LOCAL_AI_COORDINATOR_UNAVAILABLE", uncertain=True),
    ) as ask, pytest.raises(LocalInferenceFailure, match="COORDINATOR_UNAVAILABLE"):
        process(path, collect=False)
    assert ask.call_count == 1
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM automatic_news_analyses").fetchone()[0] == 0



def _comprehension_fixture(tmp_path):
    path = tmp_path / "news.sqlite3"
    body = "기사의 원문입니다. 25명의 직원과 30억원의 비용을 회사가 발표했다."
    digest = hashlib.sha256(body.encode()).hexdigest()
    now = "2026-11-20T10:00:00+00:00"
    with sqlite3.connect(path) as db:
        db.executescript("""
        CREATE TABLE articles (id INTEGER PRIMARY KEY, source TEXT, url TEXT, title TEXT,
           published_at TEXT, detected_at TEXT, external_id TEXT, capture_id INTEGER);
        CREATE TABLE article_full_text (article_id INTEGER PRIMARY KEY, status TEXT, body TEXT,
           body_sha256 TEXT, observed_at TEXT, raw_sha256 TEXT, content_url TEXT, format TEXT,
           sparse_pages TEXT, raw_payload BLOB, error_code TEXT);
        """)
        db.execute("INSERT INTO articles VALUES (1,?,?,?,?,?,?,?)",
                   ("example", "https://example.org/article", "Metadata not for model", now, now, "x", 12))
        db.execute("INSERT INTO article_full_text VALUES (1,'COMPLETE',?,?,?,?,?,?,?,?,?)",
                   (body, digest, now, digest, "https://example.org/article", "TEXT", "[]", body.encode(), None))
    return path, body


def _comprehension_plan(path):
    from tris_market_event_intelligence import gemma_original_article_batch_cli as batch
    item = batch.comprehension_inputs(path, (1,))[0]
    req = batch.comprehension_payload(item)
    return batch, req, {"1": {"request_sha": batch.comprehension_request_sha(req), "prompt_tokens": 520}}


def test_original_only_comprehension_exact_body_and_receipt(tmp_path):
    path, body = _comprehension_fixture(tmp_path)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    batch, request, plan = _comprehension_plan(path)
    assert request["messages"][1] == {"role": "user", "content": body}
    assert len(request["messages"]) == 2 and request["think"] is False and "format" not in request
    assert "Metadata not for model" not in json.dumps(request)
    assert not {"article", "evidence", "bodyTruncated"} & set(request)
    output = tmp_path / "private"
    response = {"model": "gemma4:e2b", "done_reason": "stop", "prompt_eval_count": 520,
                "eval_count": 27, "message": {"content": "검토 전 기사 이해 결과"}}
    with patch.object(batch, "local_chat", return_value=response) as ask:
        result = batch.analyze_comprehension(path, output, article_ids=(1,), preflight=plan)
        again = batch.analyze_comprehension(path, output, article_ids=(1,), preflight=plan)
    ask.assert_called_once_with(None, request)
    assert result["completed"] == 1 and result["semanticCorrectnessVerified"] is False
    assert again["alreadyRecorded"] == 1 and again["completed"] == 0
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    report = json.loads(next(x for x in output.glob("*.json") if not x.name.endswith(".claim.json")).read_text())
    assert report["understanding"] == response["message"]["content"]
    assert report["status"] == "COMPLETED_UNREVIEWED" and report["bodyTruncated"] is False
    assert body not in json.dumps(report, ensure_ascii=False)


@pytest.mark.parametrize("change", ["missing", "duplicate", "bad_hash", "capacity", "preflight_sha"])
def test_comprehension_rejects_unverified_before_model(tmp_path, change):
    path, _ = _comprehension_fixture(tmp_path)
    batch, _, plan = _comprehension_plan(path)
    ids = (1,)
    if change == "missing":
        ids = (2,)
    elif change == "duplicate":
        ids = (1, 1)
    elif change == "bad_hash":
        with sqlite3.connect(path) as db:
            db.execute("UPDATE article_full_text SET body_sha256='bad'")
    elif change == "capacity":
        plan["1"]["prompt_tokens"] = 8192
    else:
        plan["1"]["request_sha"] = "f" * 64
    with patch.object(batch, "local_chat") as ask, pytest.raises(ValueError):
        batch.analyze_comprehension(path, tmp_path / "result", article_ids=ids, preflight=plan)
    ask.assert_not_called()


@pytest.mark.parametrize("change", ["length", "empty", "token_mismatch", "uncertain"])
def test_comprehension_never_retries_or_counts_failed_result(tmp_path, change):
    path, _ = _comprehension_fixture(tmp_path)
    batch, _, plan = _comprehension_plan(path)
    response = {"model": "gemma4:e2b", "done_reason": "stop", "prompt_eval_count": 520,
                "eval_count": 27, "message": {"content": "내용"}}
    if change == "length":
        response["done_reason"] = "length"
    elif change == "empty":
        response["message"]["content"] = ""
    elif change == "token_mismatch":
        response["prompt_eval_count"] = 521
    else:
        response = LocalInferenceFailure("LOCAL_AI_IPC_FAILURE", uncertain=True)
    output = tmp_path / "private"
    with patch.object(batch, "local_chat", side_effect=[response]) as ask:
        result = batch.analyze_comprehension(path, output, article_ids=(1,), preflight=plan)
        again = batch.analyze_comprehension(path, output, article_ids=(1,), preflight=plan)
    assert ask.call_count == 1 and result["failed"] == 1 and again["failed"] == 1
    assert result["completed"] == again["completed"] == 0
    assert result["semanticCorrectnessVerified"] is False


def test_comprehension_interrupted_claim_blocks_reexecution(tmp_path):
    path, _ = _comprehension_fixture(tmp_path)
    batch, _, plan = _comprehension_plan(path)
    output = tmp_path / "private"
    output.mkdir(mode=0o700)
    article = batch.comprehension_inputs(path, (1,))[0]
    claim = output / f"1-{article.body_sha256}-{plan['1']['request_sha']}.claim.json"
    claim.write_text("{}")
    with patch.object(batch, "local_chat") as ask:
        result = batch.analyze_comprehension(path, output, article_ids=(1,), preflight=plan)
    ask.assert_not_called()
    assert result["results"][0]["status"] == "PENDING_RECONCILIATION"
