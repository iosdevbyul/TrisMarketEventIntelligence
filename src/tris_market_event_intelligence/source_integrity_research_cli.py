"""P1-2a: read-only source census and exact-version market evidence audit."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from tris_market_event_intelligence import autonomous_continuous_learning_cli as engine
from tris_market_event_intelligence import target_relevance_research_cli as relevance
from tris_market_event_intelligence.news_content_quality import classify

POLICY = "source-integrity-census-v1"
# Indicators, not ground-truth labels. In particular related links may be legitimate.
MARKERS = {
    "RELATED_CONTENT": re.compile(
        r"함께\s*보면\s*좋은\s*기사|관련\s*기사|관련\s*뉴스|추천\s*기사|"
        r"\brelated (?:articles|stories|news)\b|\byou may also like\b", re.IGNORECASE),
    "ADVERTISEMENT": re.compile(r"\bADVERTISEMENT\b|광고\s*닫기|광고\s*건너뛰기", re.IGNORECASE),
    "SUBSCRIPTION_UI": re.compile(
        r"기사\s*스크랩|로그인하고\s*이용해\s*보세요|\+\s*구독|"
        r"\bsubscribe to (?:read|continue)\b|\bsign in to (?:read|continue)\b", re.IGNORECASE),
    "PUBLISHER_FOOTER": re.compile(
        r"무단\s*전재\s*[-·–]?\s*재배포|무단\s*전재\s*및\s*재배포|"
        r"\ball rights reserved\b", re.IGNORECASE),
}
VERSION_TABLES = ("media_body_versions", "sec_body_versions")
COLUMNS = """body,body_sha256,raw_sha256,raw_payload,format,observed_at"""


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def indicators(body: str) -> dict:
    result = {}
    for key, pattern in MARKERS.items():
        matches = list(pattern.finditer(body))
        if matches:
            result[key] = {"count": len(matches), "firstOffset": matches[0].start(),
                           "firstMatch": matches[0].group()}
    return result


def check_body(body: object, expected: object) -> str:
    if not isinstance(body, str) or not body.strip():
        return "MISSING_BODY"
    if not isinstance(expected, str) or not expected:
        return "MISSING_BODY_HASH"
    return "VERIFIED_BODY" if sha(body.encode()) == expected else "BODY_HASH_MISMATCH"


def check_raw(raw: object, expected: object) -> str:
    if not isinstance(raw, bytes) or not raw:
        return "MISSING_RAW"
    if not isinstance(expected, str) or not expected:
        return "MISSING_RAW_HASH"
    return "VERIFIED_RAW" if sha(raw) == expected else "RAW_HASH_MISMATCH"


def body_record(values: tuple) -> dict:
    body, body_hash, raw_hash, raw, kind, observed_at = values
    status = check_body(body, body_hash)
    return {
        "bodySha256": body_hash, "rawSha256": raw_hash, "format": kind or "UNKNOWN",
        "observedAt": observed_at, "bodyIntegrity": status, "rawIntegrity": check_raw(raw, raw_hash),
        "bodyCharacters": len(body) if isinstance(body, str) else 0,
        "rawBytes": len(raw) if isinstance(raw, bytes) else 0,
        "markers": indicators(body) if status == "VERIFIED_BODY" else {},
    }


def marker_status(record: dict) -> str:
    if record["bodyIntegrity"] != "VERIFIED_BODY":
        return "NOT_SCREENABLE"
    return "MARKER_FLAGGED" if record["markers"] else "NO_MARKER_NOT_VERIFIED"


def tables(db: sqlite3.Connection) -> set[str]:
    return {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def census(db: sqlite3.Connection, available: set[str]) -> dict:
    if not {"articles", "article_full_text"} <= available:
        raise ValueError("Required original source tables absent")
    analyses = set()
    if "automatic_news_analyses" in available:
        analyses = set(db.execute(
            "SELECT DISTINCT article_id,body_sha256 FROM automatic_news_analyses "
            "WHERE status='COMPLETED'"
        ))
    counts = Counter()
    by_source = defaultdict(Counter)
    by_format = defaultdict(Counter)
    markers = Counter()
    records = []
    for row in db.execute(
        """SELECT a.id,a.source,a.title,a.url,f.status,f.sparse_pages,
                  f.body,f.body_sha256,f.raw_sha256,f.raw_payload,f.format,f.observed_at
           FROM articles a LEFT JOIN article_full_text f ON a.id=f.article_id
           ORDER BY a.id"""
    ):
        article, source, title, url, capture, sparse, *values = row
        record = body_record(tuple(values))
        screening = marker_status(record)
        quality = classify(values[0], url=url, title=title, digest=values[1], sparse=sparse)
        completed = (article, record["bodySha256"]) in analyses
        info = {"articleId": article, "source": source, "captureStatus": capture or "NO_CAPTURE",
                "title": title, **record, "markerStatus": screening, "admissionQuality": quality,
                "completedAutomaticAnalysis": completed}
        records.append(info)
        keys = ["articles", "capture:" + info["captureStatus"], record["bodyIntegrity"],
                record["rawIntegrity"], screening, "quality:" + quality]
        if completed:
            keys.append("completedAutomaticAnalysis")
            if screening == "MARKER_FLAGGED":
                keys.append("flaggedCompletedAutomaticAnalysis")
        if record["format"] == "HTML" and record["rawIntegrity"] == "VERIFIED_RAW":
            keys.append("verifiedOriginalHTML")
            if screening == "MARKER_FLAGGED":
                keys.append("flaggedWithVerifiedOriginalHTML")
        for key in keys:
            counts[key] += 1
            by_source[source][key] += 1
            by_format[record["format"]][key] += 1
        markers.update(record["markers"].keys())
    archived = {}
    for name in VERSION_TABLES:
        if name in available:
            # Names come exclusively from the static allowlist above.
            archived[name] = db.execute("SELECT COUNT(*) FROM " + name).fetchone()[0]
    current_completed = sum(r["completedAutomaticAnalysis"] for r in records)
    screenable = counts["VERIFIED_BODY"]
    return {
        "counts": dict(counts), "bySource": dict(by_source), "byFormat": dict(by_format),
        "markerArticleCounts": dict(markers), "screenableBodies": screenable,
        "markerFlaggedRateAmongVerifiedBodies": (
            counts["MARKER_FLAGGED"] / screenable if screenable else None),
        "archiveVersionRowCounts": archived,
        "automaticAnalysisInventoryAvailable": "automatic_news_analyses" in available,
        "completedAutomaticAnalysisDistinctVersions": len(analyses),
        "completedAutomaticAnalysisVersionsNotCurrent": len(analyses) - current_completed,
        "records": records,
    }


def exact_version(db: sqlite3.Connection, available: set[str], article: int, body_hash: str) -> dict:
    """Find the exact body version, never substitute a newer current body."""
    locations = []
    current = db.execute(
        "SELECT " + COLUMNS + " FROM article_full_text WHERE article_id=? AND body_sha256=?",
        (article, body_hash),
    ).fetchall()
    for row in current:
        locations.append({"location": "CURRENT", **body_record(row)})
    for name in VERSION_TABLES:
        if name in available:
            for row in db.execute(
                "SELECT " + COLUMNS + " FROM " + name + " WHERE article_id=? AND body_sha256=?",
                (article, body_hash),
            ):
                locations.append({"location": name, **body_record(row)})
    verified = [r for r in locations if r["bodyIntegrity"] == "VERIFIED_BODY"]
    # Identical verified body hash implies identical text, not necessarily raw HTML.
    raw_hashes = {r["rawSha256"] for r in verified if r["rawIntegrity"] == "VERIFIED_RAW"}
    html_hashes = {r["rawSha256"] for r in verified
                   if r["rawIntegrity"] == "VERIFIED_RAW" and r["format"] == "HTML"}
    return {
        "articleId": article, "bodySha256": body_hash,
        "status": "EXACT_BODY_FOUND" if verified else (
            "EXACT_BODY_INVALID" if locations else "EXACT_BODY_NOT_FOUND"),
        "markerStatus": marker_status(verified[0]) if verified else "NOT_SCREENABLE",
        "markers": verified[0]["markers"] if verified else {},
        "verifiedRawVariants": len(raw_hashes), "verifiedHTMLVariants": len(html_hashes),
        "rawVariantAmbiguous": len(raw_hashes) > 1,
        "locations": locations,
    }


def market_inputs(root: Path) -> dict:
    """Bind the already exposed P1-1/P1-2 records, not newly selected outcomes."""
    p1 = root / "p1-economic-market-mismatch-v1"
    p2 = root / "p1-target-relevance-v1"
    p1plan = engine.read(p1 / "diagnosis-plan.json")
    p1report = engine.read(p1 / "diagnosis-report.json")
    plan = engine.read(p2 / "relevance-plan.json")
    report = engine.read(p2 / "relevance-report.json")
    decisions = engine.read(p2 / "relevance-decisions.json")
    if (p1report["planSha256"] != p1plan["recordSha256"]
            or plan["p1PlanSha256"] != p1plan["recordSha256"]
            or plan["p1ReportSha256"] != p1report["recordSha256"]
            or report["planSha256"] != plan["recordSha256"]
            or decisions["planSha256"] != plan["recordSha256"]
            or report["decisionsSha256"] != decisions["recordSha256"]
            or report["reviews"] != decisions["reviews"]
            or report["status"] != "EXPOSED_RELEVANCE_DEVELOPMENT_COMPLETE"):
        raise ValueError("Prior research report binding mismatch")
    state = root / engine.ENGINE
    paths = {}
    for forecast_hash, path in plan["paths"].items():
        candidate = root / path
        if not candidate.resolve().is_relative_to(root) or candidate.is_symlink():
            raise ValueError("Invalid prior cohort path")
        paths[forecast_hash] = candidate
    with (state / "engine.lock").open("r") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        cases, baseline = relevance.inventory_cases(paths)
        if baseline != plan["baseline"]:
            raise ValueError("Original forecast inventory differs")
        observed = relevance.frozen_observations(paths, p1plan["feedback"])
        rows = relevance.join(baseline, observed, decisions["reviews"])
        if rows != report["rows"] or relevance.summarize(rows) != report["metrics"]:
            raise ValueError("Original price comparison differs")
    bindings = {}
    for case in cases:
        identity = case["identity"]
        packet = identity["packet"]
        key = (case["forecastSha256"], identity["articleId"])
        bindings[key] = {"articleId": identity["articleId"], "bodySha256": identity["bodySha256"],
                         "forecastSha256": case["forecastSha256"],
                         "source": identity.get("source", "UNKNOWN"),
                         "packetFlaggedPassages": {
                             p["id"]: hits for p in packet["sourcePassages"]
                             if (hits := indicators(p["text"]))
                         }}
    return {"p1ReportSha256": p1report["recordSha256"], "p2ReportSha256": report["recordSha256"],
            "bindings": bindings, "rows": rows, "reviews": decisions["reviews"]}


def market_exposure(db: sqlite3.Connection, available: set[str], inputs: dict) -> dict:
    versions = {}
    bindings = inputs["bindings"]
    for binding in bindings.values():
        key = (binding["articleId"], binding["bodySha256"])
        if key not in versions:
            versions[key] = exact_version(db, available, *key)
    joined = []
    for row in inputs["rows"]:
        binding = bindings[(row["forecastSha256"], row["articleId"])]
        version = versions[(binding["articleId"], binding["bodySha256"])]
        joined.append({**row, "sourceVersionStatus": version["status"],
                       "sourceMarkerStatus": version["markerStatus"],
                       "packetMarkerStatus": ("MARKER_FLAGGED" if binding["packetFlaggedPassages"]
                                              else "NO_MARKER_NOT_VERIFIED"),
                       "verifiedHTMLAvailable": version["verifiedHTMLVariants"] > 0})
    groups = {}
    for horizon in relevance.HORIZONS:
        for label in relevance.LABEL_KEYS:
            items = [r for r in joined if r["horizon"] == horizon and r["label"] == label]
            breakdown = {}
            for field in ("sourceVersionStatus", "sourceMarkerStatus", "packetMarkerStatus",
                          "verifiedHTMLAvailable"):
                breakdown[field] = {
                    str(v): relevance.metrics([r for r in items if r[field] == v])
                    for v in sorted({r[field] for r in items})
                }
            groups[f"{horizon}:{label}"] = {"all": relevance.metrics(items), "breakdown": breakdown}
    review_counts = Counter()
    for review in inputs["reviews"]:
        for decision in review["decisions"].values():
            quote = decision.get("evidenceQuote")
            review_counts["decisions"] += 1
            if isinstance(quote, str) and indicators(quote):
                review_counts["markerFlaggedCitations"] += 1
                review_counts["flagged:" + decision["decision"]] += 1
    return {
        "p1ReportSha256": inputs["p1ReportSha256"], "p2ReportSha256": inputs["p2ReportSha256"],
        "forecastArticlesWithTargets": len(bindings),
        "exactVersionCounts": dict(Counter(r["status"] for r in versions.values())),
        "versionMarkerCounts": dict(Counter(r["markerStatus"] for r in versions.values())),
        "packetFlaggedArticles": sum(bool(b["packetFlaggedPassages"]) for b in bindings.values()),
        "reviewCitationCounts": dict(review_counts),
        "metrics": groups, "versions": list(versions.values()), "bindings": list(bindings.values()),
        "scope": "EXPOSED_P1_1_P1_2_ONLY_NOT_ALL_HISTORICAL_TRAINING",
    }


def run(root: Path, out: Path) -> dict:
    root = root.resolve()
    if (out.is_symlink() or out.resolve().parent != root
            or not out.name.startswith("p1-source-integrity-")):
        raise ValueError("Separate p1-source-integrity-* directory required")
    db_path = root / "news.sqlite3"
    if db_path.is_symlink() or not db_path.is_file():
        raise ValueError("Existing regular source database required")
    out.mkdir(exist_ok=True)
    report_path = out / "source-integrity-report.json"
    if report_path.exists() or report_path.is_symlink():
        raise ValueError("Immutable audit exists; use a new output directory")
    inputs = market_inputs(root)
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        available = tables(db)
        started = datetime.now(UTC).isoformat()
        collection = census(db, available)
        exposure = market_exposure(db, available, inputs)
        db.rollback()
    return engine.seal(report_path, {
        "policy": POLICY, "status": "SOURCE_INTEGRITY_CENSUS_COMPLETE",
        "snapshotStartedAt": started, "completedAt": datetime.now(UTC).isoformat(),
        "collection": collection, "marketExposure": exposure,
        "databaseModified": False, "networkAccessed": False, "modelCalls": 0,
        "semanticCompletenessVerified": False, "causalityVerified": False,
        "marketReturnsAnalyzed": True, "marketEvidenceScope": "EXISTING_SEALED_PRICE_OUTCOMES",
        "improvementEstablished": False, "promotionAllowed": False,
        "limitations": [
            "Marker presence is a conservative investigation signal, not a contamination label.",
            "No-marker bodies are not certified clean; historical facts require semantic review.",
            "Raw hash verification proves preserved bytes, not page identity or point-in-time completeness.",
            "Current-body census and exact forecast versions are distinct; archived versions may be absent.",
            "Only the linked exposed P1-1/P1-2 price outcomes are analyzed, not all historic learning.",
        ],
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.data_dir, args.output_dir)
    summary = {k: v for k, v in report.items() if k not in ("collection", "marketExposure")}
    summary["collection"] = {k: v for k, v in report["collection"].items()
                             if k not in ("records", "bySource", "byFormat")}
    summary["collection"]["sources"] = {
        k: {f: v.get(f, 0) for f in ("articles", "VERIFIED_BODY", "MARKER_FLAGGED",
                                     "verifiedOriginalHTML", "flaggedWithVerifiedOriginalHTML")}
        for k, v in report["collection"]["bySource"].items()
    }
    summary["marketExposure"] = {k: v for k, v in report["marketExposure"].items()
                                 if k not in ("versions", "bindings", "metrics")}
    summary["marketExposure"]["metrics"] = {
        k: {"all": v["all"], "packetMarkerStatus": v["breakdown"]["packetMarkerStatus"],
            "sourceMarkerStatus": v["breakdown"]["sourceMarkerStatus"]}
        for k, v in report["marketExposure"]["metrics"].items()
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
