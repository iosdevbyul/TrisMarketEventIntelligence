"""One bounded news -> extraction -> optional local Gemma operational pass.

No automatic model calls: the owner must explicitly opt in. Reuses the
existing RSS cycle, extraction/impact processors, and source freshness
gate. This does not enable launchd or authenticate market news.
"""
from __future__ import annotations

import fcntl
import os
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

from tris_market_event_intelligence.article_input import (
    ArticleInput,
    ArticleInputError,
    article_input_sql,
)
from tris_market_event_intelligence.collector import utc_now
from tris_market_event_intelligence.event_store import (
    V3_PRODUCTION_VERSION,
    EventProcessor,
)
from tris_market_event_intelligence.exchange_sessions import SessionCalendar
from tris_market_event_intelligence.impact import (
    PROMPT_VERSION,
    SUPPORTED_CATEGORIES,
    ImpactProvider,
)
from tris_market_event_intelligence.impact_store import ImpactProcessor
from tris_market_event_intelligence.listing_news_validation import (
    _verified_bundle,
    validate_existing_listing_news,
)
from tris_market_event_intelligence.local_ai_adapter import LocalInferenceFailure
from tris_market_event_intelligence.operations import (
    OPERATIONAL_SOURCES,
    _write_status,
    process_collected_news,
    run_cycle,
)
from tris_market_event_intelligence.session_operations import market_session_plan
from tris_market_event_intelligence.source_health import audit_source_health

MAX_EVENT_EXTRACTION = 1000
MAX_LOCAL_ANALYSES = 3


def _articles_before(path: Path) -> int:
    if not path.is_file():
        return 0
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='articles'"
        ).fetchone():
            return 0
        return int(db.execute("SELECT COALESCE(MAX(id),0) FROM articles").fetchone()[0])


def _fresh_event_ids(
    path: Path, first_article_id: int, sources: tuple[str, ...],
    *, verified_body: bool = False, stored_since: datetime | None = None,
    model_id: str | None = None,
) -> tuple[int, ...]:
    """Select events from this run or from recently stored article inputs."""
    placeholders = ",".join("?" for _ in sources)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        columns, article_join, recency = "", "", ""
        if verified_body:
            if not db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='article_full_text'"
            ).fetchone():
                return ()
            columns = ", " + article_input_sql(db)
            article_join = (
                "JOIN articles a ON a.id=e.article_id "
                "JOIN article_full_text f ON f.article_id=a.id AND f.status='COMPLETE'"
            )
        args = [first_article_id, *sources]
        if stored_since is not None:
            recency = """
                AND julianday(e.detected_at) >= julianday(?)
                AND NOT EXISTS (
                  SELECT 1 FROM impact_runs r
                  WHERE r.event_id=e.id AND r.model_id=? AND r.prompt_version=?
                )
            """
            args.extend((stored_since.isoformat(), model_id, PROMPT_VERSION))
        limit = "" if verified_body else f"LIMIT {MAX_LOCAL_ANALYSES}"
        rows = db.execute(
            f"""SELECT e.id AS event_id, e.classification {columns} FROM economic_events e
                JOIN event_metadata m ON m.event_id=e.id
                {article_join}
                WHERE e.article_id > ?
                  AND e.source IN ({placeholders})
                  AND (
                    (e.status='VERIFIED' AND e.classification='MONETARY_POLICY')
                    OR (
                      e.status IN ('CANDIDATE','UNVERIFIED')
                      AND e.classification != 'MONETARY_POLICY'
                      AND m.claim_kind='REPORTED'
                    )
                  )
                {recency}
                ORDER BY e.id ASC {limit}""", args,
        )
        selected = []
        for row in rows:
            if verified_body:
                if row["classification"] not in SUPPORTED_CATEGORIES:
                    continue
                try:
                    ArticleInput.from_row(row)
                except ArticleInputError:
                    continue
            selected.append(row["event_id"])
            if len(selected) == MAX_LOCAL_ANALYSES:
                break
        return tuple(selected)


def run_integrated_pass(
    db_path: Path,
    *,
    selected_sources: tuple[str, ...] = OPERATIONAL_SOURCES,
    status_path: Path | None = None,
    client: httpx.Client | None = None,
    model: ImpactProvider | None = None,
    enable_local_analysis: bool = False,
    enable_fulltext: bool = False,
    collect: bool = True,
    live_freshness_seconds: int = 900,
    source_success_seconds: int = 900,
    max_event_extraction: int = MAX_EVENT_EXTRACTION,
    session_calendar: SessionCalendar | None = None,
    target_markets: tuple[str, ...] = ("XKRX", "XNYS", "XNAS"),
    listing_bundle: Path | None = None,
    review_output_root: Path | None = None,
    enable_v3_for_new_articles: bool = False,
    enable_v3_cutover_catchup: bool = False,
) -> dict[str, object]:
    """Finite pass with separate pipeline lock; defaults to *zero* LLM calls.

    The normal collector retains its original lock and status contract.
    A pipeline lock spans collection, extraction and bounded local inference
    so a second integrated invocation cannot duplicate model work.
    """
    if not selected_sources or len(set(selected_sources)) != len(selected_sources):
        raise ValueError("Distinct RSS sources are required")
    if enable_local_analysis and model is None:
        raise ValueError("Explicit local model required when analysis is enabled")
    if model is not None and not enable_local_analysis:
        raise ValueError("Do not supply a model without explicit analysis opt-in")
    if not 1 <= live_freshness_seconds <= 86400:
        raise ValueError("Freshness budget must be 1..86400 seconds")
    if not 1 <= source_success_seconds <= 86400:
        raise ValueError("Source poll age must be 1..86400 seconds")
    if not 1 <= max_event_extraction <= MAX_EVENT_EXTRACTION:
        raise ValueError("Extraction batch must be 1..1000")
    if (listing_bundle is None) != (review_output_root is None):
        raise ValueError("Ticker review requires both listing bundle and output folder")
    if listing_bundle is not None and (enable_local_analysis or model is not None):
        raise ValueError("Ticker review pass must not invoke a local model")
    if enable_v3_cutover_catchup and enable_v3_for_new_articles:
        raise ValueError("Select only one v3 extraction operating mode")
    if enable_v3_for_new_articles and not collect:
        raise ValueError("Fresh v3 requires same-pass collection")
    if enable_v3_for_new_articles and (
        listing_bundle is None or review_output_root is None
        or model is not None or enable_local_analysis
    ):
        raise ValueError("Fresh v3 requires pinned listings and no local model")
    if enable_v3_cutover_catchup and (
        listing_bundle is None or review_output_root is None
        or model is not None or enable_local_analysis
    ):
        raise ValueError("v3 cutover requires pinned listings and no local model")
    first_seen = None
    if listing_bundle is not None:
        # Validate the pinned source and write destination before network or DB
        # work. Never enable lookahead by silently changing source observation.
        _, _, first_seen, _ = _verified_bundle(listing_bundle)
        assert review_output_root is not None
        if (review_output_root.is_symlink() or not review_output_root.is_dir()
                or not review_output_root.is_absolute()):
            raise ValueError("Existing absolute non-symlink private review folder required")
    if session_calendar is not None:
        plan = market_session_plan(
            session_calendar, now=datetime.now(UTC),
            markets=target_markets, sources=selected_sources,
        )
        if plan["decision"] != "RUN":
            return {
                "schema_version": "integrated_news_pass_v1",
                "status": (
                    "session_skipped" if plan["decision"] == "SKIP" else "blocked"
                ),
                "session_plan": plan,
                "collection": None, "event_extraction": None,
                "source_health": None, "model_invoked": False,
                "network_requests": 0, "mac_runtime_verified": False,
                "market_coverage_verified": False,
                "prediction_model_trained": False,
            }
    db_path.parent.mkdir(parents=True, exist_ok=True)
    pipeline_lock = db_path.with_name(db_path.name + ".pipeline.lock")
    fd = os.open(pipeline_lock, os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(fd, "w") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {
                "schema_version": "integrated_news_pass_v1", "status": "already_running",
                "network_requests_verified": False, "model_invoked": False,
                "mac_runtime_verified": False,
            }
        began = utc_now()
        before = _articles_before(db_path)
        cutover_at: datetime | None = None
        cutover_floor: int | None = None
        cutover_created = False
        input_missing = not collect and not db_path.is_file()
        if enable_v3_cutover_catchup and not input_missing:
            # Called only after the verified bundle, destination and lock
            # checks. This durable marker is never reset on later invocations.
            cutover_at, cutover_floor, cutover_created = (
                EventProcessor(db_path).activate_v3_rollout()
            )
        collector = run_cycle(
            db_path, selected_sources=selected_sources, client=client,
            enable_fulltext=enable_fulltext,
        ) if collect else None
        collection_status = collector["status"] if collector is not None else None
        report: dict[str, object] = {
            "schema_version": "integrated_news_pass_v1",
            "session_plan": plan if session_calendar is not None else None,
            "started_at": began,
            "status": collection_status or "healthy",
            "collection": collector,
            "collection_mode": "collect" if collect else "analysis_only",
            "event_extraction": {"processed": 0, "events": 0, "verified": 0},
            "event_extractor_version": (
                V3_PRODUCTION_VERSION if (
                    enable_v3_for_new_articles or enable_v3_cutover_catchup
                ) else "multi-v2"
            ),
            "v3_fresh_only": enable_v3_for_new_articles,
            "v3_existing_article_floor": before if enable_v3_for_new_articles else None,
            "v3_cutover_catchup": enable_v3_cutover_catchup,
            "v3_cutover_activated_at": (
                cutover_at.isoformat() if cutover_at is not None else None
            ),
            "v3_cutover_article_floor": cutover_floor,
            "v3_cutover_created": cutover_created,
            "source_health": None,
            "analysis": {
                "enabled": enable_local_analysis,
                "selected_event_ids": [],
                "processed": 0, "impacts": 0, "failed": 0, "deferred": 0,
            },
            "model_invoked": False,
            "mac_runtime_verified": False,
            "market_coverage_verified": False,
            "prediction_model_trained": False,
            "ticker_review": {
                "enabled": listing_bundle is not None,
                "status": "NOT_REQUESTED" if listing_bundle is None else "PENDING",
                "candidates": 0,
                "automatic_approvals": 0,
            },
        }
        failure_stage = "collector_outcome"
        try:
            if input_missing:
                report["status"] = "blocked"
                report["error_code"] = "SOURCE_DB_UNAVAILABLE"
            elif collection_status in {"failed", "already_running"}:
                report["status"] = "blocked"
            else:
                if not collect:
                    failure_stage = "claim_processing"
                    claims, indexed = process_collected_news(db_path)
                    report["claim_processing"] = {"new_claims": claims, "indexed_articles": indexed}
                failure_stage = "event_extraction"
                processor = EventProcessor(db_path)
                # Intentional bounded pass; never silently drain unlimited backlog.
                extraction = processor.process_pending(
                    batch_size=max_event_extraction,
                    received_since=cutover_at if enable_v3_cutover_catchup
                    else first_seen,
                    extractor_version=(
                        V3_PRODUCTION_VERSION if (
                            enable_v3_for_new_articles or enable_v3_cutover_catchup
                        ) else "multi-v2"
                    ),
                    after_article_id=cutover_floor if enable_v3_cutover_catchup
                    else before if enable_v3_for_new_articles else None,
                )
                report["event_extraction"] = asdict(extraction)
                failure_stage = "source_health"
                report["source_health"] = audit_source_health(
                    db_path, expected_sources=selected_sources,
                    now=datetime.now(UTC),
                    max_success_age_seconds=source_success_seconds,
                )
                if listing_bundle is not None:
                    failure_stage = "ticker_review"
                    assert review_output_root is not None
                    # All writer calls use the same .pipeline.lock. The
                    # validation is independently read-only and create-only.
                    folder = review_output_root / (
                        f"integrated-{datetime.now(UTC):%Y%m%dT%H%M%S}-"
                        f"{os.getpid()}-{time.time_ns()}"
                    )
                    review = validate_existing_listing_news(
                        listing_bundle, db_path, folder,
                        as_of=datetime.now(UTC), post_snapshot_only=True,
                    )
                    report["ticker_review"] = {
                        "enabled": True,
                        "status": "REVIEW_REQUIRED" if review["candidate_count"]
                                  else "NO_CANDIDATES",
                        "summary_path": str(folder / "summary.json"),
                        "source_observed_at": first_seen.isoformat(),
                        "events_inspected": review["events_inspected"],
                        "candidates": review["candidate_count"],
                        "alias_hints": review["diagnostic_alias_mentions"],
                        "has_more_events": review["has_more_events"],
                        "news_stage_transitions": review["news_stage_transitions"],
                        "news_classification_evidence": review["news_classification_evidence"],
                        "v3_cutover_audit": review["v3_cutover_audit"],
                        "v3_event_integrity": review["v3_event_integrity"],
                        "article_issuer_coverage": review["article_issuer_coverage"],
                        "automatic_approvals": 0,
                        "human_review_required": True,
                        "historical_listing_verified": False,
                    }
                if enable_local_analysis:
                    failure_stage = "local_analysis"
                    impact_processor = ImpactProcessor(db_path, model)
                    if not collect:
                        impact_processor.initialize()
                    event_ids = _fresh_event_ids(
                        db_path, before if collect else 0, selected_sources,
                        verified_body=enable_fulltext or not collect,
                        stored_since=None if collect else (
                            datetime.now(UTC) - timedelta(seconds=live_freshness_seconds)
                        ),
                        model_id=model.model_id,
                    )
                    report["analysis"]["selected_event_ids"] = list(event_ids)
                    if event_ids:
                        impact = impact_processor.process_pending(
                            batch_size=len(event_ids), event_ids=event_ids,
                            live_freshness_seconds=live_freshness_seconds,
                            source_success_seconds=source_success_seconds,
                        )
                        report["analysis"].update(asdict(impact))
                        report["model_invoked"] = impact.processed + impact.failed > 0
                if collection_status == "degraded" or (
                    report["source_health"]["status"] != "OK"
                ):
                    report["status"] = "degraded"
                if report["analysis"]["failed"]:
                    report["status"] = "degraded"
                if report["analysis"]["deferred"]:
                    report["status"] = "degraded"
                if report["analysis"].get("already_running"):
                    report["status"] = "blocked"
        except LocalInferenceFailure as exc:
            report["status"] = "blocked"
            report["error_code"] = exc.code
            report["error_stage"] = failure_stage
            report["inferenceOutcomeUncertain"] = exc.uncertain
            report["automaticRetryAllowed"] = False
        except (OSError, ValueError, TypeError, sqlite3.Error) as exc:
            report["status"] = "failed"
            # Static stage names and exception classes only; never expose
            # exception messages (which may contain private URLs/paths).
            report["error_code"] = type(exc).__name__
            report["error_stage"] = failure_stage
        report["finished_at"] = utc_now()
        if status_path is not None:
            _write_status(status_path, report)
        return report
