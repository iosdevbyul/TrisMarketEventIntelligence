"""Read-only source/article/event pipeline and duplicate-provenance audit.

Distinct article/event IDs are preserved; this never alters the operational DB.
"""
from __future__ import annotations

import errno
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from tris_market_event_intelligence.story_index import canonical_url

MAX_SAMPLES = 20


def inspect_news_pipeline(
    db_path: Path, *, snapshot_observed_at: datetime, as_of: datetime,
) -> dict[str, object]:
    if not db_path.is_file() or db_path.is_symlink():
        raise ValueError("Existing non-symlink news DB required")
    if snapshot_observed_at.utcoffset() is None or as_of.utcoffset() is None:
        raise ValueError("Timezone-aware pipeline observation required")
    observed = snapshot_observed_at.astimezone(UTC)
    now = as_of.astimezone(UTC)
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro",
                                 uri=True, timeout=5)) as db:
        db.execute("PRAGMA query_only=ON")
        names = {row[0] for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        required = {"articles", "economic_events"}
        if not required.issubset(names):
            raise ValueError("Operational article/event tables not present")
        article_columns = {row[1] for row in db.execute("PRAGMA table_info(articles)")}
        event_columns = {row[1] for row in db.execute(
            "PRAGMA table_info(economic_events)"
        )}
        # Older research fixtures have a deliberately minimal schema and
        # cannot support operational provenance. Do not misreport 0 duplicates.
        if not {"id", "source", "url", "title", "detected_at"}.issubset(
            article_columns
        ) or not {"id", "article_id", "source", "source_url"}.issubset(
            event_columns
        ):
            return {
                "schema_version": "news_pipeline_evidence_v1",
                "status": "UNAVAILABLE_SCHEMA",
                "database_modified": False,
                "historical_duplicates_modified": False,
                "note": "Required operational article/event columns are absent",
            }
        # One read snapshot preserves consistency even when collection is active.
        db.execute("BEGIN")
        article_count = db.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
        event_count = db.execute("SELECT COUNT(*) FROM economic_events").fetchone()[0]
        first_seen_after = 0
        recent_articles_by_source: Counter[str] = Counter()
        # Store only grouping keys and IDs in an isolated, disposable on-disk
        # database. The live source remains query-only; no row-count cutoff or
        # unbounded Python article/event lists are needed.
        try:
            with tempfile.TemporaryDirectory(prefix="news-pipeline-audit-") as directory:
                scratch_path = Path(directory) / "groups.sqlite3"
                with closing(sqlite3.connect(scratch_path)) as scratch:
                    scratch.execute("PRAGMA cache_size=-2048")
                    scratch.execute("PRAGMA temp_store=FILE")
                    scratch.execute(
                        "CREATE TABLE article_group (article_id INTEGER PRIMARY KEY, "
                        "canonical_key TEXT NOT NULL)"
                    )
                    scratch.execute(
                        "CREATE TABLE event_group (event_id INTEGER PRIMARY KEY, article_id INTEGER)"
                    )

                    def canonical_rows():
                        nonlocal first_seen_after
                        for article_id, source, url, detected in db.execute(
                            "SELECT id, source, url, detected_at FROM articles ORDER BY id"
                        ):
                            receipt = datetime.fromisoformat(detected)
                            if receipt.utcoffset() is None:
                                raise ValueError("Article receipt timestamp missing timezone")
                            if observed <= receipt.astimezone(UTC) <= now:
                                first_seen_after += 1
                                recent_articles_by_source[source] += 1
                            try:
                                key = canonical_url(url)
                            except ValueError:
                                key = "unparseable-article-" + str(article_id)
                            yield article_id, key

                    with scratch:
                        scratch.executemany(
                            "INSERT INTO article_group VALUES (?,?)", canonical_rows()
                        )
                        scratch.executemany(
                            "INSERT INTO event_group VALUES (?,?)",
                            db.execute("SELECT id, article_id FROM economic_events ORDER BY id"),
                        )
                        scratch.execute(
                            "CREATE INDEX article_group_key ON article_group(canonical_key, article_id)"
                        )
                        scratch.execute(
                            "CREATE INDEX event_group_article ON event_group(article_id, event_id)"
                        )
                    repeated = db.execute(
                        "SELECT COALESCE(SUM(n - 1), 0) FROM "
                        "(SELECT COUNT(*) AS n FROM articles GROUP BY source COLLATE BINARY, url COLLATE BINARY HAVING n > 1)"
                    ).fetchone()[0]
                    same_source_duplicates = [
                        {"original_article_id": first_id, "duplicate_article_id": article_id,
                         "source": source, "url": url}
                        for article_id, source, url, first_id in db.execute(
                            """SELECT id, source, url, first_id FROM
                               (SELECT id, source, url,
                                       MIN(id) OVER (PARTITION BY source COLLATE BINARY,
                                                        url COLLATE BINARY) AS first_id
                                FROM articles)
                               WHERE id != first_id ORDER BY id LIMIT ?""", (MAX_SAMPLES,)
                        )
                    ]
                    canonical_group_count = scratch.execute(
                        "SELECT COUNT(*) FROM (SELECT 1 FROM article_group "
                        "GROUP BY canonical_key HAVING COUNT(*)>1)"
                    ).fetchone()[0]
                    group_samples = []
                    for (key,) in scratch.execute(
                        """SELECT canonical_key FROM article_group GROUP BY canonical_key
                           HAVING COUNT(*) > 1 ORDER BY COUNT(*) DESC, MIN(article_id) LIMIT ?""",
                        (MAX_SAMPLES,),
                    ):
                        group_samples.append({
                            "article_ids": [r[0] for r in scratch.execute(
                                "SELECT article_id FROM article_group WHERE canonical_key=? "
                                "ORDER BY article_id LIMIT 30", (key,)
                            )],
                            # Event evidence includes the entire group, not just its
                            # first 30 article IDs.
                            "event_ids": [r[0] for r in scratch.execute(
                                """SELECT e.event_id FROM article_group a
                                   JOIN event_group e USING (article_id)
                                   WHERE a.canonical_key=? ORDER BY e.event_id LIMIT 30""", (key,)
                            )],
                        })
                    event_duplicates = scratch.execute(
                        "SELECT COALESCE(SUM(n - 1), 0) FROM "
                        "(SELECT COUNT(*) AS n FROM event_group GROUP BY article_id HAVING n > 1)"
                    ).fetchone()[0]
        except (OSError, sqlite3.OperationalError) as exc:
            # Only genuine storage exhaustion degrades the optional audit.
            # Schema, invalid timestamps, locks, and other failures still raise.
            if not (
                (isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT))
                or (isinstance(exc, sqlite3.OperationalError)
                    and getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_FULL)
            ):
                raise
            return {
                "schema_version": "news_pipeline_evidence_v1",
                "status": "UNAVAILABLE_SCRATCH_RESOURCE",
                "articles_total": article_count,
                "events_total": event_count,
                "database_modified": False,
                "historical_duplicates_modified": False,
                "note": "Audit scratch storage exhausted; duplicate counts are unavailable.",
            }
        latest_attempt: dict[str, dict[str, object]] = {}
        if "fetch_attempts" in names:
            for source, status, inserted, completed_at in db.execute(
                "SELECT source, status, inserted, completed_at FROM fetch_attempts ORDER BY id"
            ):
                latest_attempt[source] = {
                    "status": status, "inserted": inserted, "completed_at": completed_at,
                }
    return {
        "schema_version": "news_pipeline_evidence_v1",
        "status": "OBSERVED_READ_ONLY",
        "snapshot_observed_at": observed.isoformat(),
        "evaluation_cutoff": now.isoformat(),
        "articles_total": article_count,
        "events_total": event_count,
        "articles_first_seen_after_snapshot": first_seen_after,
        "articles_first_seen_after_snapshot_by_source": dict(sorted(
            recent_articles_by_source.items()
        )),
        "same_source_exact_url_duplicate_articles": repeated,
        "same_source_duplicate_samples": same_source_duplicates,
        "canonical_url_multirecord_groups": canonical_group_count,
        "canonical_group_event_samples": group_samples,
        "multiple_events_per_article": event_duplicates,
        "latest_fetch_attempts": dict(sorted(latest_attempt.items())),
        "fetch_attempts_available": "fetch_attempts" in names,
        "news_collection_active_verified": False,
        "new_event_after_snapshot_not_equivalent_to_new_article": True,
        "historical_duplicates_modified": False,
        "database_modified": False,
        "note": (
            "Existing event IDs may repeat the same story via different RSS GUIDs, "
            "sources, or extractor versions. URL groups are diagnostic, not proof "
            "that separate publications should be merged. No runtime status or "
            "missing news coverage is inferred from historical attempts."
        ),
    }
