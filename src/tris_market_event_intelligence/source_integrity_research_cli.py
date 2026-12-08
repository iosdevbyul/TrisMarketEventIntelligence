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
from datetime import UTC, date, datetime, timedelta
from html.parser import HTMLParser
from importlib import import_module, metadata
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import httpx

from tris_market_event_intelligence import autonomous_continuous_learning_cli as engine
from tris_market_event_intelligence import fresh_market_forecast_cli as fresh
from tris_market_event_intelligence import prospective_channel_validation_cli as forward
from tris_market_event_intelligence import target_relevance_research_cli as relevance
from tris_market_event_intelligence.local_ai_adapter import approved_digest, capture_inference
from tris_market_event_intelligence.market_outcome_validation_cli import _mappings, _prices
from tris_market_event_intelligence.news_content_quality import classify
from tris_market_event_intelligence.source_article_content import MAX_HTML_BYTES, extract_html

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


EXTRACTION_POLICY = "offline-extraction-comparison-v1"
EXTRACTOR_VERSION = "2.0.0"
PRIORITY_SOURCES = (
    "asiaeconomy_all", "hankyung_all", "yna_economy", "sedaily_all", "zdnet_kr",
    "edaily_all", "mk_all", "etnews_economy", "bbc_business", "cnbc_top",
)
ARMS = ("stored", "legacy_reextract", "trafilatura_default", "trafilatura_precision")
PER_STRATUM = 5
NUMERIC_TOKEN = re.compile(r"(?<!\w)\d[\d,.]*(?:\s*%|\s*bp|\s*조|\s*억|\s*만)?")
# No output is admitted to training by this experiment.


def sample_plan(census_report: dict) -> list[dict]:
    """Fixed, outcome-independent selection from the already sealed census."""
    records = {r["articleId"]: r for r in census_report["collection"]["records"]}
    versions = {
        (v["articleId"], v["bodySha256"]): v
        for v in census_report["marketExposure"]["versions"]
    }
    selected = {}
    for binding in census_report["marketExposure"]["bindings"]:
        key = (binding["articleId"], binding["bodySha256"])
        if key in selected:
            selected[key]["forecastHashes"].append(binding["forecastSha256"])
            continue
        version = versions[key]
        raw_options = [
            loc for loc in version["locations"]
            if loc["format"] == "HTML" and loc["rawIntegrity"] == "VERIFIED_RAW"
            and loc["bodyIntegrity"] == "VERIFIED_BODY"
        ]
        candidate = min(raw_options, key=lambda loc: (loc["observedAt"], loc["location"])) if (
            raw_options and not version["rawVariantAmbiguous"]
        ) else None
        selected[key] = {
            "articleId": key[0], "bodySha256": key[1],
            "source": records[key[0]]["source"],
            "title": records[key[0]]["title"],
            "markerStatus": version["markerStatus"],
            "rawSha256": candidate["rawSha256"] if candidate else None,
            "observedAt": candidate["observedAt"] if candidate else None,
            "selection": "EXACT_FORECAST_VERSION",
            "forecastHashes": [binding["forecastSha256"]],
            "ineligibleReason": None if candidate else (
                "AMBIGUOUS_RAW_VARIANTS" if version["rawVariantAmbiguous"] else "NO_VERIFIED_HTML"
            ),
        }
    for source in PRIORITY_SOURCES:
        for marker in ("MARKER_FLAGGED", "NO_MARKER_NOT_VERIFIED"):
            pool = [
                r for r in records.values()
                if r["source"] == source and r["markerStatus"] == marker
                and r["format"] == "HTML" and r["rawIntegrity"] == "VERIFIED_RAW"
                and r["bodyIntegrity"] == "VERIFIED_BODY"
                and (r["articleId"], r["bodySha256"]) not in selected
            ]
            pool.sort(key=lambda r: sha(
                f"{EXTRACTION_POLICY}:{r['articleId']}:{r['bodySha256']}".encode()
            ))
            for item in pool[:PER_STRATUM]:
                key = (item["articleId"], item["bodySha256"])
                selected[key] = {
                    "articleId": key[0], "bodySha256": key[1], "source": source,
                    "title": item["title"], "markerStatus": marker,
                    "rawSha256": item["rawSha256"], "observedAt": item["observedAt"],
                    "selection": "PUBLISHER_STRATUM", "forecastHashes": [],
                    "ineligibleReason": None,
                }
    return list(selected.values())


def stored_html(db: sqlite3.Connection, available: set[str], item: dict) -> tuple | None:
    """Require exact frozen body/raw/observation identity; allow archived originals."""
    if item["ineligibleReason"]:
        return None
    params = (item["articleId"], item["bodySha256"], item["rawSha256"], item["observedAt"])
    predicate = " WHERE article_id=? AND body_sha256=? AND raw_sha256=? AND observed_at=?"
    urls = db.execute("SELECT url FROM articles WHERE id=?", (item["articleId"],)).fetchone()
    if not urls:
        return None
    for table in ("article_full_text", *VERSION_TABLES):
        if table not in available:
            continue
        for row in db.execute("SELECT " + COLUMNS + " FROM " + table + predicate, params):
            body, body_hash, raw_hash, raw, kind, _observed = row
            if (kind == "HTML" and check_body(body, body_hash) == "VERIFIED_BODY"
                    and check_raw(raw, raw_hash) == "VERIFIED_RAW"):
                return body, raw, urls[0], table
    return None


def normalize(text: str) -> str:
    return " ".join(text.split())


def extraction_record(text: str | None, original: str, *, error: str | None = None) -> dict:
    if not isinstance(text, str) or not text.strip():
        return {"status": "NO_TEXT" if error is None else "ERROR", "error": error,
                "body": None, "bodySha256": None, "characters": 0, "markers": {},
                "markerStatus": "NOT_SCREENABLE", "lengthRatio": None,
                "originalNumericTokenRecall": None}
    numbers = Counter(normalize(v) for v in NUMERIC_TOKEN.findall(original))
    new = Counter(normalize(v) for v in NUMERIC_TOKEN.findall(text))
    total = sum(numbers.values())
    hits = sum((numbers & new).values())
    found = indicators(text)
    return {
        "status": "TEXT_CANDIDATE", "error": None,
        "body": text, "bodySha256": sha(text.encode()), "characters": len(text),
        "markers": found, "markerStatus": "MARKER_FLAGGED" if found else "NO_MARKER_NOT_VERIFIED",
        "lengthRatio": len(normalize(text)) / len(normalize(original)),
        "originalNumericTokenRecall": hits / total if total else None,
    }


def compare_item(db: sqlite3.Connection, available: set[str], item: dict, extract) -> dict:
    retrieved = stored_html(db, available, item)
    if retrieved is None:
        return {**item, "status": item["ineligibleReason"] or "EXACT_RAW_UNAVAILABLE",
                "arms": {}, "semanticCompletenessVerified": False}
    original, raw, url, location = retrieved
    arms = {"stored": extraction_record(original, original)}
    try:
        legacy, _links = extract_html(raw, url, source=item["source"])
        arms["legacy_reextract"] = extraction_record(legacy, original)
    except (ValueError, UnicodeError) as exc:
        arms["legacy_reextract"] = extraction_record(None, original, error=type(exc).__name__)
    for name, precision in (("trafilatura_default", False), ("trafilatura_precision", True)):
        try:
            candidate = extract(raw, url=url, favor_precision=precision, include_comments=False,
                                include_tables=True, include_links=False, deduplicate=False)
            arms[name] = extraction_record(candidate, original)
        except (ValueError, TypeError, RuntimeError, UnicodeError) as exc:
            arms[name] = extraction_record(None, original, error=type(exc).__name__)
    return {**item, "status": "COMPARED", "storageLocation": location, "arms": arms,
            "url": url, "semanticCompletenessVerified": False}


def extraction_metrics(rows: list[dict]) -> dict:
    compared = [r for r in rows if r["status"] == "COMPARED"]
    output = {"planned": len(rows), "compared": len(compared),
              "availability": dict(Counter(r["status"] for r in rows)), "arms": {}}
    for arm in ARMS:
        candidates = [r["arms"][arm] for r in compared]
        texts = [c for c in candidates if c["status"] == "TEXT_CANDIDATE"]
        output["arms"][arm] = {
            "textCandidates": len(texts), "noTextOrError": len(compared) - len(texts),
            "markerFlagged": sum(c["markerStatus"] == "MARKER_FLAGGED" for c in texts),
            "noMarkerNotVerified": sum(
                c["markerStatus"] == "NO_MARKER_NOT_VERIFIED" for c in texts
            ),
            "flaggedToNoMarker": sum(
                r["markerStatus"] == "MARKER_FLAGGED"
                and r["arms"][arm]["markerStatus"] == "NO_MARKER_NOT_VERIFIED"
                for r in compared
            ),
            "noMarkerToFlagged": sum(
                r["markerStatus"] == "NO_MARKER_NOT_VERIFIED"
                and r["arms"][arm]["markerStatus"] == "MARKER_FLAGGED"
                for r in compared
            ),
            "lessThanHalfOriginalLength": sum(c["lengthRatio"] < .5 for c in texts),
            "numericTokenRecallBelowHalf": sum(
                c["originalNumericTokenRecall"] is not None
                and c["originalNumericTokenRecall"] < .5 for c in texts
            ),
        }
    return output


def run_extraction(root: Path, out: Path, census_dir: Path) -> dict:
    root = root.resolve()
    if (out.is_symlink() or out.resolve().parent != root
            or not out.name.startswith("p1-source-extraction-")):
        raise ValueError("Separate p1-source-extraction-* directory required")
    if census_dir.is_symlink() or census_dir.resolve().parent != root:
        raise ValueError("Existing census directory under data root required")
    db_path = root / "news.sqlite3"
    if db_path.is_symlink() or not db_path.is_file():
        raise ValueError("Existing regular source database required")
    census_report = engine.read(census_dir / "source-integrity-report.json")
    if (census_report["policy"] != POLICY
            or census_report["status"] != "SOURCE_INTEGRITY_CENSUS_COMPLETE"):
        raise ValueError("Completed sealed census required")
    if metadata.version("trafilatura") != EXTRACTOR_VERSION:
        raise ValueError("Install trafilatura==" + EXTRACTOR_VERSION + " for this experiment")
    extract = import_module("trafilatura").extract
    environment = {
        name: metadata.version(name) for name in ("trafilatura", "lxml", "htmldate", "courlan", "justext")
    }
    out.mkdir(exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = engine.seal(out / "extraction-plan.json", {
            "policy": EXTRACTION_POLICY, "censusSha256": census_report["recordSha256"],
            "environment": environment, "arms": list(ARMS), "sample": sample_plan(census_report),
            "perPublisherMarkerStratum": PER_STRATUM, "outcomesUsedForSelection": False,
        })
        destination = out / "extraction-report.json"
        if destination.exists():
            saved = engine.read(destination)
            if saved["planSha256"] != plan["recordSha256"]:
                raise ValueError("Extraction report plan mismatch")
            return saved
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            available = tables(db)
            rows = [compare_item(db, available, item, extract) for item in plan["sample"]]
            db.rollback()
        by_source = {
            source: extraction_metrics([r for r in rows if r["source"] == source])
            for source in sorted({r["source"] for r in rows})
        }
        return engine.seal(destination, {
            "policy": EXTRACTION_POLICY, "status": "EXTRACTION_COMPARISON_COMPLETE",
            "planSha256": plan["recordSha256"], "censusSha256": census_report["recordSha256"],
            "environment": environment, "completedAt": datetime.now(UTC).isoformat(),
            "metrics": extraction_metrics(rows), "bySource": by_source,
            "forecastVersionMetrics": extraction_metrics([
                r for r in rows if r["selection"] == "EXACT_FORECAST_VERSION"
            ]),
            "rows": rows, "databaseModified": False, "sourceNetworkAccessed": False,
            "modelCalls": 0, "semanticCompletenessVerified": False,
            "marketPerformanceImprovementEstablished": False, "promotionAllowed": False,
            "limitations": [
                "Marker reduction and text length are diagnostics, not semantic quality scores.",
                "Numeric retention uses contaminated stored text as reference; removed numbers may be noise.",
                "Trafilatura and legacy extraction may lose genuine facts or retain unrelated text.",
                "No candidate selected automatically; review original HTML and candidate body before reuse.",
                "Same original forecast versions retained; no new price or direction prediction in this phase.",
            ],
        })


VALIDATOR_POLICY = "publisher-structure-evidence-v1"
DOM_VOID = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
})
DOM_SKIP = frozenset({"script", "style", "noscript", "nav", "aside", "footer",
                      "header", "form", "button", "iframe", "template", "svg"})
SKIP_TOKENS = frozenset({
    "related-articles", "related-news", "recommended-articles", "recommendations",
    "advertisement", "advertising-banner", "ad-banner", "social-share",
    "article-share", "article-footer", "copyright", "newsletter", "subscribe",
    "comments", "comment-list", "sidebar", "navigation", "gg_textshow", "view_ad02",
    "news_domino", "copyright_s", "article_newsetc", "aibanner_sm_text",
    "aibanner_sm_aniimg", "view_ad01", "anymindavs", "sfbottomarea",
    "votetarget", "read_random_gg",
})
BODY_TOKENS = frozenset({
    "articlebody", "article-body", "article_body", "articlebodycontents",
    "article-content", "article_content", "article__body", "article__content",
    "story-body", "story-content", "dic_area", "bodycontent", "article_view",
    "articlecont", "harmonycontainer",
})
ARTICLE_TYPES = frozenset({"Article", "NewsArticle", "ReportageNewsArticle",
                           "AnalysisNewsArticle", "BusinessNewsArticle"})
MAX_DOM_NODES = 60000
MAX_DOM_DEPTH = 256
MAX_REGIONS = 32


class StructureProbe(HTMLParser):
    """Read captured HTML only. No scripts, network, or browser execution."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.nodes: list[dict] = [{"tag": "root", "attrs": {}, "parts": []}]
        self.stack = [0]
        self.page_titles: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {key: value or "" for key, value in attrs}
        if tag == "meta" and (attributes.get("property") == "og:title"
                              or attributes.get("name") == "twitter:title"):
            self.page_titles.append(attributes.get("content", ""))
        if len(self.nodes) >= MAX_DOM_NODES or len(self.stack) >= MAX_DOM_DEPTH:
            raise ValueError("DOM_LIMIT")
        # Recover common optional end tags without nesting adjacent paragraphs.
        if tag in {"p", "li", "td", "th", "tr"} and self.nodes[self.stack[-1]]["tag"] == tag:
            self.stack.pop()
        index = len(self.nodes)
        self.nodes.append({"tag": tag, "attrs": attributes, "parts": []})
        self.nodes[self.stack[-1]]["parts"].append(index)
        if tag not in DOM_VOID:
            self.stack.append(index)

    def handle_endtag(self, tag: str) -> None:
        for pos in range(len(self.stack) - 1, 0, -1):
            if self.nodes[self.stack[pos]]["tag"] == tag:
                del self.stack[pos:]
                break

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in DOM_VOID:
            self.handle_endtag(tag)

    def handle_data(self, data: str) -> None:
        if data.strip():
            self.nodes[self.stack[-1]]["parts"].append(data)


def excluded(node: dict) -> bool:
    attrs = node["attrs"]
    tokens = {attrs.get("id", "").casefold(), *attrs.get("class", "").casefold().split()}
    return (
        node["tag"] in DOM_SKIP or "hidden" in attrs
        or attrs.get("aria-hidden", "").casefold() == "true"
        or bool(tokens & SKIP_TOKENS)
        or any(token.startswith("dablewidget_") for token in tokens)
    )


def node_text(probe: StructureProbe, index: int, *, clean: bool) -> str:
    pieces = []
    pending = list(reversed(probe.nodes[index]["parts"]))
    while pending:
        part = pending.pop()
        if isinstance(part, str):
            pieces.append(part)
        else:
            node = probe.nodes[part]
            if clean and excluded(node):
                continue
            if node["tag"] in {"script", "style", "noscript", "template", "svg", "iframe"}:
                continue
            pending.extend(reversed(node["parts"]))
    return normalize(" ".join(pieces))


def title_key(text: str) -> str:
    return normalize(text).casefold()


def jsonld_objects(value: object) -> list[dict]:
    result = []
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, list):
            pending.extend(reversed(item))
        elif isinstance(item, dict):
            result.append(item)
            pending.extend(reversed(list(item.values())))
    return result


def reference_bodies(probe: StructureProbe, title: str) -> list[dict]:
    refs = {}
    for node in probe.nodes:
        if node["tag"] != "script" or node["attrs"].get("type", "").lower() != "application/ld+json":
            continue
        raw = "".join(p for p in node["parts"] if isinstance(p, str))
        try:
            objects = jsonld_objects(json.loads(raw))
        except (ValueError, RecursionError):
            continue
        for obj in objects:
            kind = obj.get("@type", [])
            kinds = [kind] if isinstance(kind, str) else kind
            if not isinstance(kinds, list) or not any(
                isinstance(k, str) and k.rsplit("/", 1)[-1] in ARTICLE_TYPES for k in kinds
            ):
                continue
            headline, body = obj.get("headline"), obj.get("articleBody")
            if (not isinstance(headline, str) or title_key(headline) != title_key(title)
                    or not isinstance(body, str) or not body.strip()):
                continue
            key = sha(normalize(body).encode())
            refs[key] = {"kind": "TITLE_MATCHED_JSONLD_ARTICLE_BODY", "headline": headline,
                         "body": body, "bodySha256": sha(body.encode()), "markers": indicators(body)}
    return list(refs.values())


def selectors(node: dict, source: str, url: str) -> list[str]:
    attrs = node["attrs"]
    tag, identifier = node["tag"], attrs.get("id", "")
    classes = attrs.get("class", "").split()
    result = []
    if "articleBody" in attrs.get("itemprop", "").split():
        result.append("itemprop=articleBody")
    if identifier.casefold() in BODY_TOKENS:
        result.append("id=" + identifier)
    for value in classes:
        if value.casefold() in BODY_TOKENS:
            result.append("class=" + value)
    # Existing source-specific rule, not an invented publisher selector.
    if (source == "zdnet_kr" and re.fullmatch(r"content-[0-9]+", identifier)
            and "no=" + identifier.removeprefix("content-") in url.split("?")[-1].split("&")):
        result.append("zdnet:content-id-matches-url")
    if tag == "article":
        result.append("tag=article")
    return result


def structure(raw: bytes, title: str, source: str, url: str) -> dict:
    if len(raw) > MAX_HTML_BYTES:
        raise ValueError("HTML_TOO_LARGE")
    probe = StructureProbe()
    probe.feed(raw.decode("utf-8-sig", errors="replace"))
    probe.close()
    page_titles = [*probe.page_titles, *[
        node_text(probe, i, clean=False) for i, node in enumerate(probe.nodes)
        if node["tag"] in {"h1", "title"}
    ]]
    refs = reference_bodies(probe, title)
    matched = any(title_key(t) == title_key(title) for t in page_titles if t.strip())
    regions = []
    eligible = 0
    pending = [0]
    while pending:
        index = pending.pop()
        node = probe.nodes[index]
        if excluded(node):
            continue
        pending.extend(reversed([p for p in node["parts"] if isinstance(p, int)]))
        names = selectors(node, source, url)
        if not names:
            continue
        eligible += 1
        if len(regions) >= MAX_REGIONS:
            continue
        full = node_text(probe, index, clean=False)
        clean = node_text(probe, index, clean=True)
        regions.append({
            "selectors": names, "tag": node["tag"], "id": node["attrs"].get("id", ""),
            "classes": node["attrs"].get("class", "").split(),
            "body": clean, "bodySha256": sha(clean.encode()),
            "unfilteredBodySha256": sha(full.encode()),
            "unfilteredCharacters": len(full), "filteredCharacters": len(clean),
            "markers": indicators(clean),
        })
    return {"titleMatchedInHTML": matched, "pageTitles": list(dict.fromkeys(page_titles))[:20],
            "references": refs, "regions": regions, "regionCount": eligible,
            "regionLimitExceeded": eligible > MAX_REGIONS}


def numeric_counts(text: str) -> Counter:
    # Exact occurrence counts, including units. No approximate financial equality.
    return Counter(re.sub(r"\s+", "", value) for value in NUMERIC_TOKEN.findall(text))


def validate_candidate(body: str | None, probe: dict) -> dict:
    """Conservative structural agreement, never a semantic acceptance decision."""
    result = {"status": "REVIEW_REQUIRED", "issues": [], "referenceExactText": None,
              "referenceNumericRecall": None, "referenceNumericPrecision": None,
              "missingReferenceNumbers": {}, "extraCandidateNumbers": {},
              "semanticCompletenessVerified": False, "approvedForTraining": False}
    issues = result["issues"]
    if not isinstance(body, str) or not body.strip():
        issues.append("NO_TEXT")
        return result
    if indicators(body):
        issues.append("MARKER_PRESENT")
    if not probe["titleMatchedInHTML"] and not probe["references"]:
        issues.append("TITLE_IDENTITY_UNCONFIRMED")
    if probe["regionLimitExceeded"]:
        issues.append("REGION_LIMIT_EXCEEDED")
    refs = probe["references"]
    if len(refs) != 1:
        issues.append("NO_UNIQUE_TITLE_MATCHED_BODY_REFERENCE")
        return result
    reference = refs[0]
    if reference["markers"]:
        issues.append("REFERENCE_MARKER_PRESENT")
    ref_body = reference["body"]
    result["referenceExactText"] = normalize(body) == normalize(ref_body)
    expected, actual = numeric_counts(ref_body), numeric_counts(body)
    hits = sum((expected & actual).values())
    result["referenceNumericRecall"] = hits / sum(expected.values()) if expected else None
    result["referenceNumericPrecision"] = hits / sum(actual.values()) if actual else None
    result["missingReferenceNumbers"] = dict(expected - actual)
    result["extraCandidateNumbers"] = dict(actual - expected)
    if not result["referenceExactText"]:
        issues.append("REFERENCE_TEXT_DIFFERS")
    if result["missingReferenceNumbers"] or result["extraCandidateNumbers"]:
        issues.append("REFERENCE_NUMBERS_DIFFER")
    if not issues:
        result["status"] = "STRUCTURAL_AGREEMENT_REVIEW_REQUIRED"
    return result


def inspect_structure(db: sqlite3.Connection, available: set[str], item: dict, prior: dict) -> dict:
    retrieved = stored_html(db, available, item)
    key = {k: item[k] for k in ("articleId", "bodySha256", "rawSha256", "observedAt",
                               "source", "title", "selection", "forecastHashes")}
    if retrieved is None:
        return {**key, "status": "EXACT_RAW_UNAVAILABLE", "candidates": [], "probe": None}
    original, raw, url, location = retrieved
    if (prior["status"] != "COMPARED" or prior["arms"]["stored"]["body"] != original
            or prior["rawSha256"] != item["rawSha256"]):
        raise ValueError("Prior comparison source binding mismatch")
    try:
        probe = structure(raw, item["title"], item["source"], url)
    except (ValueError, RecursionError) as exc:
        return {**key, "status": "STRUCTURE_UNAVAILABLE", "error": str(exc),
                "candidates": [], "probe": None}
    candidates = []
    for arm, record in prior["arms"].items():
        body = record["body"]
        if body is not None and sha(body.encode()) != record["bodySha256"]:
            raise ValueError("Prior extraction body hash mismatch")
        candidates.append({"arm": arm, "bodySha256": record["bodySha256"],
                           "validation": validate_candidate(body, probe)})
    for i, region in enumerate(probe["regions"]):
        candidates.append({"arm": "dom_region", "regionIndex": i,
                           "bodySha256": region["bodySha256"],
                           "validation": validate_candidate(region["body"], probe)})
    return {**key, "status": "STRUCTURE_INSPECTED", "storageLocation": location,
            "probe": probe, "candidates": candidates}


def publisher_profiles(rows: list[dict]) -> dict:
    result = {}
    for source in sorted({r["source"] for r in rows}):
        items = [r for r in rows if r["source"] == source]
        inspected = [r for r in items if r["status"] == "STRUCTURE_INSPECTED"]
        rules = defaultdict(Counter)
        arms = defaultdict(Counter)
        for row in inspected:
            seen = set()
            agreed = set()
            for candidate in row["candidates"]:
                status = candidate["validation"]["status"]
                arm = candidate["arm"]
                arms[arm][status] += 1
                if arm == "dom_region":
                    region = row["probe"]["regions"][candidate["regionIndex"]]
                    names = set(region["selectors"])
                    seen.update(names)
                    if status == "STRUCTURAL_AGREEMENT_REVIEW_REQUIRED":
                        agreed.update(names)
            for name in seen:
                rules[name]["articlesObserved"] += 1
            for name in agreed:
                rules[name]["articlesWithStructuralAgreement"] += 1
        result[source] = {
            "planned": len(items), "inspected": len(inspected),
            "titleMatchedHTML": sum(r["probe"]["titleMatchedInHTML"] for r in inspected),
            "uniqueStructuredBodyReference": sum(len(r["probe"]["references"]) == 1
                                                  for r in inspected),
            "candidateStatuses": {k: dict(v) for k, v in arms.items()},
            "observedSelectors": {k: dict(v) for k, v in sorted(rules.items())},
            "approvedSelector": None,
        }
    return result


def run_validator(root: Path, out: Path, extraction_dir: Path) -> dict:
    root = root.resolve()
    if (out.is_symlink() or out.resolve().parent != root
            or not out.name.startswith("p1-source-validator-")):
        raise ValueError("Separate p1-source-validator-* directory required")
    if extraction_dir.is_symlink() or extraction_dir.resolve().parent != root:
        raise ValueError("Extraction directory under data root required")
    plan = engine.read(extraction_dir / "extraction-plan.json")
    report = engine.read(extraction_dir / "extraction-report.json")
    if (report["policy"] != EXTRACTION_POLICY or plan["policy"] != EXTRACTION_POLICY
            or report["status"] != "EXTRACTION_COMPARISON_COMPLETE"
            or report["planSha256"] != plan["recordSha256"]
            or report["censusSha256"] != plan["censusSha256"]
            or len(report["rows"]) != len(plan["sample"])):
        raise ValueError("Sealed extraction evidence mismatch")
    for item, row in zip(plan["sample"], report["rows"], strict=True):
        if any(row[k] != v for k, v in item.items()):
            raise ValueError("Extraction sample identity mismatch")
    db_path = root / "news.sqlite3"
    if db_path.is_symlink() or not db_path.is_file():
        raise ValueError("Existing regular source database required")
    out.mkdir(exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        destination = out / "validator-report.json"
        if destination.exists():
            saved = engine.read(destination)
            if (saved["policy"] != VALIDATOR_POLICY
                    or saved["extractionReportSha256"] != report["recordSha256"]):
                raise ValueError("Validator report binding mismatch")
            return saved
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            available = tables(db)
            rows = [
                inspect_structure(db, available, item, prior)
                for item, prior in zip(plan["sample"], report["rows"], strict=True)
            ]
            db.rollback()
        return engine.seal(destination, {
            "status": "PUBLISHER_STRUCTURE_REVIEW_READY", "policy": VALIDATOR_POLICY,
            "extractionReportSha256": report["recordSha256"],
            "extractionPlanSha256": plan["recordSha256"],
            "completedAt": datetime.now(UTC).isoformat(),
            "counts": dict(Counter(r["status"] for r in rows)),
            "bySource": publisher_profiles(rows),
            "forecastVersions": publisher_profiles([
                r for r in rows if r["selection"] == "EXACT_FORECAST_VERSION"
            ]),
            "rows": rows, "databaseModified": False, "sourceNetworkAccessed": False,
            "modelCalls": 0, "semanticCompletenessVerified": False,
            "approvedForTraining": False, "promotionAllowed": False,
            "limitations": [
                "Structured articleBody and DOM are publisher-provided candidate references, not gold.",
                "Exact agreement is structural evidence only; all candidates require source review.",
                "No title-matched unique articleBody means no numeric-reference acceptance.",
                "Observed selectors describe this sample, not approved publisher-wide rules.",
                "No new market forecasts or price comparisons; original evidence is unchanged.",
            ],
        })


RECOVERY_POLICY = "publisher-candidate-recovery-v1"
RECOVERY_SELECTORS = {
    "asiaeconomy_all": "itemprop=articleBody",
    "hankyung_all": "class=article-body",
    "sedaily_all": "id=article-body",
    "yna_economy": "tag=article",
    "zdnet_kr": "zdnet:content-id-matches-url",
    "edaily_all": "itemprop=articleBody",
    "etnews_economy": "id=articleBody",
    "mk_all": "itemprop=articleBody",
}
RELATED_HEADINGS = frozenset({
    "관련기사", "관련뉴스", "추천기사", "함께보면좋은기사", "꼭봐야할주요뉴스",
})
EXTRA_UI = re.compile(
    r"꼭\s*봐야\s*할\s*주요\s*뉴스|많이\s*본\s*뉴스|AI\s*기사요약|AI\s*추천\s*뉴스|"
    r"이\s*기사를\s*추천합니다|오늘의\s*주요\s*뉴스|매일경제\s*AI\s*서비스|"
    r"무단\s*전재\s*배포\s*금지|기사\s*공유|본문\s*글자\s*크기\s*조정",
    re.IGNORECASE,
)
RIGHTS_NOTICE = re.compile(
    r"AI\s*학습(?:\s*및\s*활용|\s*활용)?\s*(?:을\s*)?금지|"
    r"AI\s*학습\s*활용\s*및\s*상업적\s*이용을\s*금합니다|"
    r"재판매\s*및\s*DB\s*금지|무단\s*전재",
    re.IGNORECASE,
)
ACCESS_NOTICE = re.compile(
    r"무료\s*열람\s*혜택|구독하고\s*무제한으로|구독자\s*전용|유료\s*회원\s*전용"
)
HOLDOUT_PER_STRATUM = 3


def compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def related_module(probe: StructureProbe, index: int) -> bool:
    """Require a heading and >=2 distinct links, with no other prose."""
    outside = []
    links = set()
    pending = [index]
    while pending:
        part = pending.pop()
        if isinstance(part, str):
            outside.append(part)
            continue
        node = probe.nodes[part]
        if excluded(node):
            continue
        if (node["tag"] == "a" and node["attrs"].get("href")
                and node_text(probe, part, clean=True).strip()):
            links.add(node["attrs"]["href"])
            continue
        pending.extend(reversed(node["parts"]))
    if len(links) < 2:
        return False
    text = compact(" ".join(outside))
    # Only link-list dates/punctuation are permissible outside the anchor texts.
    text = re.sub(r"\d{4}[./-]\d{1,2}[./-]\d{1,2}", "", text)
    text = re.sub(r"[·•:;|,.()\[\]–—-]", "", text)
    return text in RELATED_HEADINGS


def publisher_body(probe: StructureProbe, index: int) -> tuple[str, list[dict]]:
    """Remove proven link modules only, preserving following siblings."""
    removed = []
    pieces = []
    pending = list(reversed(probe.nodes[index]["parts"]))
    while pending:
        part = pending.pop()
        if isinstance(part, str):
            pieces.append(part)
            continue
        node = probe.nodes[part]
        if excluded(node):
            continue
        if node["tag"] in {"div", "section", "ul", "ol", "article"} and related_module(probe, part):
            text = node_text(probe, part, clean=False)
            removed.append({"bodySha256": sha(text.encode()), "characters": len(text),
                            "id": node["attrs"].get("id", ""),
                            "classes": node["attrs"].get("class", "").split()})
            continue
        pending.extend(reversed(node["parts"]))
    return normalize(" ".join(pieces)), removed


def recovery_candidate(raw: bytes, original: str, title: str, source: str, url: str,
                       *, body_extractor=publisher_body) -> dict:
    result = {"status": "REVIEW_REQUIRED", "selector": RECOVERY_SELECTORS.get(source),
              "issues": [], "body": None, "bodySha256": None, "removedModules": [],
              "rightsNotices": [], "approvedForTraining": False}
    issues = result["issues"]
    # Notices remain in the original and separately in the audit, not a license decision.
    if len(raw) > MAX_HTML_BYTES:
        issues.append("HTML_TOO_LARGE")
        return result
    probe = StructureProbe()
    probe.feed(raw.decode("utf-8-sig", errors="replace"))
    probe.close()
    rendered = node_text(probe, 0, clean=False)
    result["rightsNotices"] = sorted({
        match.group() for match in RIGHTS_NOTICE.finditer(original + "\n" + rendered)
    })
    if result["rightsNotices"]:
        issues.append("RIGHTS_REVIEW_REQUIRED")
    if ACCESS_NOTICE.search(original + "\n" + rendered):
        issues.append("ACCESS_LIMIT_REVIEW_REQUIRED")
    if title.startswith("[포토]"):
        issues.append("PHOTO_CAPTION_NOT_FULL_EVENT_ARTICLE")
    if result["selector"] is None:
        issues.append("NO_OBSERVED_PUBLISHER_RULE")
        return result
    page_titles = [*probe.page_titles, *[
        node_text(probe, i, clean=False) for i, node in enumerate(probe.nodes)
        if node["tag"] in {"h1", "title"}
    ]]
    title_candidates = {title_key(t) for t in page_titles}
    if source == "mk_all":
        title_candidates.update(
            title_key(t.removesuffix(" - 매일경제"))
            for t in page_titles if t.endswith(" - 매일경제")
        )
    if title_key(title) not in title_candidates:
        issues.append("TITLE_IDENTITY_UNCONFIRMED")
        return result
    matches = []
    pending = [0]
    while pending:
        index = pending.pop()
        node = probe.nodes[index]
        if excluded(node):
            continue
        pending.extend(reversed([p for p in node["parts"] if isinstance(p, int)]))
        if result["selector"] in selectors(node, source, url):
            matches.append(index)
    result["matchingRegions"] = len(matches)
    if len(matches) != 1:
        issues.append("MISSING_OR_AMBIGUOUS_BODY_REGION")
        return result
    body, removed = body_extractor(probe, matches[0])
    if not body:
        issues.append("NO_BODY")
        return result
    result.update({"body": body, "bodySha256": sha(body.encode()), "removedModules": removed,
                   "characters": len(body), "markers": indicators(body)})
    if indicators(body) or EXTRA_UI.search(body):
        issues.append("RESIDUAL_UI_OR_MARKER")
    if len(body) < 160:
        issues.append("SHORT_BODY_REVIEW_REQUIRED")
    # Even an unflagged candidate is not semantically verified.
    result["status"] = "BODY_CANDIDATE_REVIEW_REQUIRED"
    return result


def recovery_holdout(census_report: dict, old_sample: list[dict]) -> list[dict]:
    """Select a distinct captured-source sample, never use prices or outcomes."""
    ids = {r["articleId"] for r in old_sample}
    hashes = {r["bodySha256"] for r in old_sample}
    raws = {r["rawSha256"] for r in old_sample}
    titles = {title_key(r["title"]) for r in old_sample}
    chosen = []
    for source in RECOVERY_SELECTORS:
        for marker in ("MARKER_FLAGGED", "NO_MARKER_NOT_VERIFIED"):
            pool = [
                r for r in census_report["collection"]["records"]
                if r["source"] == source and r["markerStatus"] == marker
                and r["format"] == "HTML" and r["bodyIntegrity"] == "VERIFIED_BODY"
                and r["rawIntegrity"] == "VERIFIED_RAW"
            ]
            pool.sort(key=lambda r: sha(
                f"{RECOVERY_POLICY}:{r['articleId']}:{r['bodySha256']}".encode()
            ))
            count = 0
            for row in pool:
                title = title_key(row["title"])
                if (row["articleId"] in ids or row["bodySha256"] in hashes
                        or row["rawSha256"] in raws or title in titles):
                    continue
                chosen.append({
                    **{k: row[k] for k in ("articleId", "bodySha256", "rawSha256", "observedAt",
                                           "source", "title", "markerStatus")},
                    "selection": "DISTINCT_SOURCE_SAMPLE", "forecastHashes": [],
                    "ineligibleReason": None,
                })
                ids.add(row["articleId"])
                hashes.add(row["bodySha256"])
                raws.add(row["rawSha256"])
                titles.add(title)
                count += 1
                if count == HOLDOUT_PER_STRATUM:
                    break
    return chosen


def recovery_comparison(body: str, other: str | None) -> dict:
    if not other:
        return {"available": False}
    a, b = compact(body), compact(other)
    left, right = numeric_counts(body), numeric_counts(other)
    hits = sum((left & right).values())
    return {"available": True, "exactTextIgnoringWhitespace": a == b,
            "candidateContainedInOther": a in b, "otherContainedInCandidate": b in a,
            "candidateNumericRecallAgainstOther": hits / sum(right.values()) if right else None,
            "otherNumericRecallAgainstCandidate": hits / sum(left.values()) if left else None,
            "candidateOnlyNumbers": dict(left - right), "otherOnlyNumbers": dict(right - left)}


def recovery_item(db: sqlite3.Connection, available: set[str], item: dict,
                  prior: dict | None, extract) -> dict:
    retrieved = stored_html(db, available, item)
    if retrieved is None:
        return {**item, "status": "EXACT_RAW_UNAVAILABLE", "candidate": None}
    original, raw, url, _location = retrieved
    if prior is None:
        prior = compare_item(db, available, item, extract)
    if prior["status"] != "COMPARED" or prior["arms"]["stored"]["body"] != original:
        raise ValueError("Comparison evidence mismatch")
    try:
        candidate = recovery_candidate(raw, original, item["title"], item["source"], url)
    except (ValueError, RecursionError) as exc:
        return {**item, "status": "STRUCTURE_UNAVAILABLE", "error": str(exc), "candidate": None}
    comparisons = {}
    if candidate["body"]:
        for arm, record in prior["arms"].items():
            if record["body"] is not None and sha(record["body"].encode()) != record["bodySha256"]:
                raise ValueError("Prior arm body hash mismatch")
            comparisons[arm] = recovery_comparison(candidate["body"], record["body"])
    return {**item, "status": "COMPARED", "candidate": candidate, "comparisons": comparisons}


def recovery_summary(rows: list[dict]) -> dict:
    candidates = [r["candidate"] for r in rows if r.get("candidate") is not None]
    bodies = [c for c in candidates if c["body"]]
    return {"planned": len(rows), "availability": dict(Counter(r["status"] for r in rows)),
            "bodyCandidates": len(bodies),
            "withoutListedIssues": sum(not c["issues"] for c in bodies),
            "issues": dict(Counter(i for c in candidates for i in c["issues"])),
            "articlesWithRemovedModules": sum(bool(c["removedModules"]) for c in bodies),
            "removedModules": sum(len(c["removedModules"]) for c in bodies),
            "approvedForTraining": 0}


def run_recovery(root: Path, out: Path, census_dir: Path, extraction_dir: Path,
                 validator_dir: Path) -> dict:
    root = root.resolve()
    for directory in (census_dir, extraction_dir, validator_dir, out):
        if directory.is_symlink() or directory.resolve().parent != root:
            raise ValueError("All research directories must be direct data-root children")
    if not out.name.startswith("p1-source-recovery-"):
        raise ValueError("Separate recovery output required")
    census_report = engine.read(census_dir / "source-integrity-report.json")
    plan = engine.read(extraction_dir / "extraction-plan.json")
    report = engine.read(extraction_dir / "extraction-report.json")
    validator = engine.read(validator_dir / "validator-report.json")
    if (census_report["status"] != "SOURCE_INTEGRITY_CENSUS_COMPLETE"
            or report["status"] != "EXTRACTION_COMPARISON_COMPLETE"
            or validator["status"] != "PUBLISHER_STRUCTURE_REVIEW_READY"
            or plan["censusSha256"] != census_report["recordSha256"]
            or report["censusSha256"] != census_report["recordSha256"]
            or report["planSha256"] != plan["recordSha256"]
            or validator["extractionPlanSha256"] != plan["recordSha256"]
            or validator["extractionReportSha256"] != report["recordSha256"]):
        raise ValueError("Prior sealed evidence mismatch")
    for item, prior, checked in zip(plan["sample"], report["rows"], validator["rows"], strict=True):
        if any(prior[k] != v for k, v in item.items()) or any(
            checked[k] != item[k] for k in ("articleId", "bodySha256", "rawSha256", "observedAt")
        ):
            raise ValueError("Prior sample identity mismatch")
    if metadata.version("trafilatura") != EXTRACTOR_VERSION:
        raise ValueError("Install the pinned extraction environment")
    environment = {
        name: metadata.version(name) for name in ("trafilatura", "lxml", "htmldate", "courlan", "justext")
    }
    if environment != report["environment"]:
        raise ValueError("Original extraction environment differs")
    extract = import_module("trafilatura").extract
    db_path = root / "news.sqlite3"
    if db_path.is_symlink() or not db_path.is_file():
        raise ValueError("Existing regular source database required")
    out.mkdir(exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        recovery_plan = engine.seal(out / "recovery-plan.json", {
            "policy": RECOVERY_POLICY, "validatorSha256": validator["recordSha256"],
            "extractionSha256": report["recordSha256"], "censusSha256": census_report["recordSha256"],
            "selectors": RECOVERY_SELECTORS, "environment": environment,
            "developmentSample": plan["sample"],
            "distinctSample": recovery_holdout(census_report, plan["sample"]),
            "outcomesUsedForSelection": False,
        })
        destination = out / "recovery-report.json"
        if destination.exists():
            saved = engine.read(destination)
            if saved["planSha256"] != recovery_plan["recordSha256"]:
                raise ValueError("Recovery report binding mismatch")
            return saved
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            available = tables(db)
            development = [
                recovery_item(db, available, item, prior, extract)
                for item, prior in zip(plan["sample"], report["rows"], strict=True)
            ]
            distinct = [
                recovery_item(db, available, item, None, extract)
                for item in recovery_plan["distinctSample"]
            ]
            db.rollback()
        return engine.seal(destination, {
            "policy": RECOVERY_POLICY, "status": "RECOVERY_CANDIDATE_REVIEW_READY",
            "planSha256": recovery_plan["recordSha256"],
            "completedAt": datetime.now(UTC).isoformat(),
            "development": recovery_summary(development), "distinctSample": recovery_summary(distinct),
            "bySource": {
                source: {"development": recovery_summary([r for r in development if r["source"] == source]),
                         "distinctSample": recovery_summary([r for r in distinct if r["source"] == source])}
                for source in sorted({r["source"] for r in development + distinct})
            },
            "forecastVersions": recovery_summary([
                r for r in development if r["selection"] == "EXACT_FORECAST_VERSION"
            ]),
            "developmentRows": development, "distinctRows": distinct,
            "databaseModified": False, "sourceNetworkAccessed": False, "modelCalls": 0,
            "semanticCompletenessVerified": False, "approvedForTraining": False,
            "promotionAllowed": False, "marketPerformanceImprovementEstablished": False,
            "limitations": [
                "Selectors observed in development samples; separate source sample is not a market holdout.",
                "Link-only modules removed only with explicit heading and >=2 distinct links; other UI may remain.",
                "Numeric and text agreement with another extractor is not semantic truth or completeness.",
                "Rights and access notices are review signals; no permission to train is inferred.",
                "No automatic admission, production parser change, or new market evaluation.",
            ],
        })


RESUME_POLICY = "source-integrity-official-market-pilot-v1"
OFFICIAL_SOURCES = {
    "fed_all": "FED", "fed_monetary": "FED", "bls_cpi": "BLS",
    "bls_ppi": "BLS", "bls_employment": "BLS", "bls_latest": "BLS",
}
OFFICIAL_POLICIES = {
    "FED": "https://www.federalreserve.gov/disclaimer.htm",
    "BLS": "https://www.bls.gov/opub/copyright-information.htm",
}
AI_RESTRICTION = re.compile(
    r"(?:AI|인공지능)\s*(?:학습|훈련|활용|이용)[^\n.。]{0,65}(?:금지|금합니다|허용하지)",
    re.IGNORECASE,
)
REUSE_RESTRICTION = re.compile(r"재판매\s*및\s*DB\s*금지|무단\s*전재|all rights reserved",
                               re.IGNORECASE)
THIRD_PARTY = re.compile(r"(?:copyright|©)\s*(?:19|20)\d{2}|used by permission|third.party copyright",
                         re.IGNORECASE)
EXTRA_ACCESS = re.compile(r"구독자\s*전용|유료\s*회원\s*전용|무료\s*열람\s*혜택|"
                          r"subscribe to (?:read|continue)|sign in to (?:read|continue)",
                          re.IGNORECASE)
DATE_META = re.compile(r"\d{4}[./-]\d{1,2}[./-]\d{1,2}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?")
PURE_UI = frozenset({
    "기사스크랩", "기사공유", "광고닫기", "광고건너뛰기", "본문글자크기조정",
    "AI기사요약", "+구독", "관련기사", "관련뉴스", "함께보면좋은기사",
})


def notice_categories(text: str) -> list[str]:
    result = []
    if AI_RESTRICTION.search(text):
        result.append("EXPLICIT_AI_RESTRICTION_SIGNAL")
    if REUSE_RESTRICTION.search(text) or RIGHTS_NOTICE.search(text):
        result.append("COPYRIGHT_OR_REUSE_NOTICE")
    if EXTRA_ACCESS.search(text) or ACCESS_NOTICE.search(text):
        result.append("ACCESS_LIMIT_SIGNAL")
    if THIRD_PARTY.search(text):
        result.append("POSSIBLE_THIRD_PARTY_RIGHTS")
    return result or ["NO_NOTICE_NOT_PERMISSION"]


def link_list_only(probe: StructureProbe, index: int, *, require_heading: bool) -> bool:
    outside = []
    links = set()
    pending = [index]
    while pending:
        part = pending.pop()
        if isinstance(part, str):
            outside.append(part)
            continue
        node = probe.nodes[part]
        if excluded(node):
            continue
        if (node["tag"] == "a" and node["attrs"].get("href")
                and node_text(probe, part, clean=True).strip()):
            links.add(node["attrs"]["href"])
            continue
        pending.extend(reversed(node["parts"]))
    text = compact(DATE_META.sub("", " ".join(outside)))
    text = re.sub(r"[·•:;|,.()\[\]–—-]", "", text)
    return len(links) >= 2 and (text in RELATED_HEADINGS if require_heading else not text)


def publisher_body_v2(probe: StructureProbe, index: int) -> tuple[str, list[dict]]:
    """Delete only bounded UI/link blocks, including adjacent heading/list pairs."""
    removed = []
    pieces = []

    def record(part: int, reason: str) -> None:
        node = probe.nodes[part]
        text = node_text(probe, part, clean=False)
        removed.append({"bodySha256": sha(text.encode()), "characters": len(text),
                        "id": node["attrs"].get("id", ""),
                        "classes": node["attrs"].get("class", "").split(), "reason": reason})

    def visit(parent: int) -> None:
        parts = probe.nodes[parent]["parts"]
        pos = 0
        while pos < len(parts):
            part = parts[pos]
            pos += 1
            if isinstance(part, str):
                pieces.append(part)
                continue
            node = probe.nodes[part]
            if excluded(node):
                continue
            tag = node["tag"]
            text = node_text(probe, part, clean=True) if tag in {
                "div", "section", "ul", "ol", "h2", "h3", "h4", "strong", "span", "a"
            } else ""
            key = compact(text).rstrip(":")
            if tag in {"div", "section", "ul", "ol"} and link_list_only(
                probe, part, require_heading=True
            ):
                record(part, "HEADING_AND_LINKS_ONLY")
                continue
            if (key in RELATED_HEADINGS and pos < len(parts) and isinstance(parts[pos], int)
                    and probe.nodes[parts[pos]]["tag"] in {"div", "section", "ul", "ol"}
                    and link_list_only(probe, parts[pos], require_heading=False)):
                record(part, "ADJACENT_RELATED_HEADING")
                record(parts[pos], "ADJACENT_LINK_LIST_ONLY")
                pos += 1
                continue
            if tag in {"a", "span"} and key in PURE_UI and key not in RELATED_HEADINGS:
                record(part, "EXACT_UI_CONTROL")
                continue
            visit(part)

    visit(index)
    return normalize(" ".join(pieces)), removed


def residual_ancestry(raw: bytes, title: str, source: str, url: str) -> list[dict]:
    probe = StructureProbe()
    probe.feed(raw.decode("utf-8-sig", errors="replace"))
    probe.close()
    wanted = RECOVERY_SELECTORS.get(source)
    paths = []
    pending = [(0, [], False)]
    while pending:
        index, ancestors, inside = pending.pop()
        node = probe.nodes[index]
        if excluded(node):
            continue
        entry = {"tag": node["tag"], "id": node["attrs"].get("id", ""),
                 "classes": node["attrs"].get("class", "").split()}
        path = [*ancestors, entry]
        inside = inside or (wanted is not None and wanted in selectors(node, source, url))
        direct = normalize(" ".join(p for p in node["parts"] if isinstance(p, str)))
        if inside and (indicators(direct) or EXTRA_UI.search(direct)):
            paths.append({"path": path[-6:], "text": direct[:240], "markers": indicators(direct)})
        pending.extend((p, path, inside) for p in reversed(node["parts"]) if isinstance(p, int))
    return paths[:40]


def residual_review(db: sqlite3.Connection, available: set[str], item: dict) -> dict:
    identity = {k: item[k] for k in ("articleId", "source", "bodySha256", "rawSha256", "observedAt")}
    retrieved = stored_html(db, available, item)
    if retrieved is None:
        return {**identity, "status": "EXACT_RAW_UNAVAILABLE"}
    original, raw, url, _location = retrieved
    try:
        candidate = recovery_candidate(raw, original, item["title"], item["source"], url,
                                       body_extractor=publisher_body_v2)
        probe = StructureProbe()
        probe.feed(raw.decode("utf-8-sig", errors="replace"))
        probe.close()
        notices = notice_categories(original + "\n" + node_text(probe, 0, clean=False))
        ancestry = residual_ancestry(raw, item["title"], item["source"], url)
    except (ValueError, RecursionError) as exc:
        return {**identity, "status": "STRUCTURE_UNAVAILABLE", "error": type(exc).__name__}
    previous = item.get("candidate")
    technical = [i for i in candidate["issues"] if i not in {
        "RIGHTS_REVIEW_REQUIRED", "ACCESS_LIMIT_REVIEW_REQUIRED"
    }]
    return {**identity, "status": "REVIEWED", "noticeCategories": notices,
            "technicalIssues": technical, "candidate": candidate,
            "previousBodyCandidate": bool(previous and previous["body"]),
            "previousResidual": bool(previous and "RESIDUAL_UI_OR_MARKER" in previous["issues"]),
            "residualAncestry": ancestry, "permissionEstablished": False}


def residual_summary(rows: list[dict]) -> dict:
    compared = [r for r in rows if r["status"] == "REVIEWED"]
    return {
        "planned": len(rows), "availability": dict(Counter(r["status"] for r in rows)),
        "bodyCandidates": sum(bool(r["candidate"]["body"]) for r in compared),
        "technicalIssues": dict(Counter(i for r in compared for i in r["technicalIssues"])),
        "noticeCategories": dict(Counter(i for r in compared for i in r["noticeCategories"])),
        "residualClearedWithBody": sum(
            r["previousResidual"] and bool(r["candidate"]["body"])
            and "RESIDUAL_UI_OR_MARKER" not in r["technicalIssues"] for r in compared
        ),
        "newResidual": sum(not r["previousResidual"] and "RESIDUAL_UI_OR_MARKER" in r["technicalIssues"]
                           for r in compared),
        "approvedForTraining": 0,
    }


def official_release(source: str, url: str, published: datetime) -> tuple[str, str] | None:
    """Only dated first-party release paths, not rolling current release pages."""
    try:
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or parsed.username or parsed.password
                or parsed.port not in (None, 443) or parsed.fragment):
            return None
    except ValueError:
        return None
    group = OFFICIAL_SOURCES.get(source)
    day = published.astimezone(ZoneInfo("America/New_York")).date()
    if group == "FED" and parsed.hostname in {"www.federalreserve.gov", "federalreserve.gov"}:
        match = re.fullmatch(r"/newsevents/pressreleases/monetary(\d{8})a\.htm", parsed.path)
        if match and match[1] == day.strftime("%Y%m%d"):
            return group, parsed.path
    if group == "BLS" and parsed.hostname in {"www.bls.gov", "bls.gov"}:
        match = re.fullmatch(r"/news\.release/archives/(cpi|ppi|empsit)_(\d{8})\.htm", parsed.path)
        if match and match[2] == day.strftime("%m%d%Y"):
            return group, parsed.path
    return None


def official_candidate(row: tuple, mappings: dict) -> tuple[dict, dict | None]:
    (article, source, title, url, published, detected, observed, content_url, capture,
     body, body_hash, raw, raw_hash, kind, sparse) = row
    audit = {"articleId": article, "source": source, "title": title, "bodySha256": body_hash,
             "rawSha256": raw_hash, "publishedAt": published, "observedAt": observed}
    if capture != "COMPLETE" or kind != "HTML" or sparse not in ("[]", None):
        return {**audit, "status": "CAPTURE_NOT_COMPLETE_HTML"}, None
    if check_body(body, body_hash) != "VERIFIED_BODY" or check_raw(raw, raw_hash) != "VERIFIED_RAW":
        return {**audit, "status": "HASH_OR_CAPTURE_INVALID"}, None
    try:
        pub, det, obs = (datetime.fromisoformat(v) for v in (published, detected, observed))
        if any(v.utcoffset() is None for v in (pub, det, obs)):
            raise ValueError("Time zone absent")
        if not pub <= det <= obs <= datetime.now(UTC):
            raise ValueError("Inconsistent capture times")
    except (ValueError, TypeError):
        return {**audit, "status": "TIMESTAMP_UNVERIFIED"}, None
    binding = official_release(source, url, pub)
    if binding is None or not content_url or official_release(source, content_url, pub) != binding:
        return {**audit, "status": "NOT_EXACT_DATED_OFFICIAL_RELEASE"}, None
    group, path = binding
    audit["policyURL"] = OFFICIAL_POLICIES[group]
    audit["releasePath"] = path
    if len(raw) > MAX_HTML_BYTES:
        return {**audit, "status": "HTML_TOO_LARGE"}, None
    if group == "FED" and title_key(title) != "federal reserve issues fomc statement":
        return {**audit, "status": "NOT_STANDARD_FOMC_STATEMENT"}, None
    try:
        probe = StructureProbe()
        probe.feed(raw.decode("utf-8-sig", errors="replace"))
        probe.close()
        rendered = node_text(probe, 0, clean=False)
        titles = [*probe.page_titles, *[
            node_text(probe, i, clean=False) for i, node in enumerate(probe.nodes)
            if node["tag"] in {"h1", "h2", "h3", "title"}
        ]]
        title_candidates = {title_key(t) for t in titles}
        title_candidates.update(title_key(t.removeprefix("Federal Reserve Board - ")) for t in titles)
        title_candidates.update(title_key(t.removesuffix(" : U.S. Bureau of Labor Statistics"))
                                for t in titles)
        repeated, _links = extract_html(raw, content_url, source=source)
    except (ValueError, RecursionError, UnicodeError):
        return {**audit, "status": "HTML_STRUCTURE_UNAVAILABLE"}, None
    if title_key(title) not in title_candidates or normalize(repeated) != normalize(body):
        return {**audit, "status": "TITLE_OR_BODY_REPRODUCTION_MISMATCH"}, None
    notice = notice_categories(body + "\n" + rendered)
    audit["noticeCategories"] = notice
    if set(notice) - {"NO_NOTICE_NOT_PERMISSION"}:
        return {**audit, "status": "RIGHTS_OR_ACCESS_REVIEW_REQUIRED"}, None
    if (classify(body, url=url, title=title, sparse=sparse) != "TEXT_CANDIDATE"
            or indicators(body) or EXTRA_UI.search(body) or "\ufffd" in body
            or re.search(r"\b(?:revised release|corrected release|correction notice)\b",
                         body, re.IGNORECASE)):
        return {**audit, "status": "BODY_QUALITY_OR_REVISION_REVIEW_REQUIRED"}, None
    passages = [p for p in fresh.evidence_passages(body) if fresh.substantive(p["text"])]
    if not passages:
        return {**audit, "status": "NO_SUBSTANTIVE_PASSAGES"}, None
    zone = ZoneInfo("America/New_York")
    timing = ("SAME_DAY_CAPTURE" if obs.astimezone(zone).date() == pub.astimezone(zone).date()
              else "LATER_ARCHIVE_CAPTURE_UNVERIFIED")
    audit.update({"status": "OFFICIAL_TEXT_RESEARCH_CANDIDATE", "timing": timing,
                  "detectedAt": detected, "contentURL": content_url,
                  "permissionBasis": "AGENCY_PUBLIC_DOMAIN_POLICY_NARROW_TEXT_SCOPE",
                  "firstAvailabilityVerified": False})
    packet = {
        "title": title, "publishedAt": published, "sourcePassages": passages,
        "instruments": fresh.universe({"title": title, "body": body}, mappings),
        "bodyTruncated": len(body) > 12000,
    }
    return audit, {**audit, "packet": packet}


def official_inventory(db: sqlite3.Connection, mappings: dict, limit: int) -> tuple[list[dict], list[dict]]:
    sql = """SELECT a.id,a.source,a.title,a.url,a.published_at,a.detected_at,
                    f.observed_at,f.content_url,f.status,f.body,f.body_sha256,
                    f.raw_payload,f.raw_sha256,f.format,f.sparse_pages
             FROM articles a LEFT JOIN article_full_text f ON a.id=f.article_id
             WHERE a.source IN (""" + ",".join("?" for _ in OFFICIAL_SOURCES) + ") ORDER BY a.id"
    audits, candidates = [], []
    for row in db.execute(sql, tuple(OFFICIAL_SOURCES)):
        audit, candidate = official_candidate(row, mappings)
        audits.append(audit)
        if candidate is not None:
            candidates.append(candidate)
    candidates.sort(key=lambda c: (c["timing"] != "SAME_DAY_CAPTURE", c["publishedAt"], c["articleId"]))
    unique = {}
    seen_bodies = set()
    for candidate in candidates:
        key = (candidate["policyURL"], candidate["releasePath"])
        if key not in unique and candidate["bodySha256"] not in seen_bodies:
            unique[key] = candidate
            seen_bodies.add(candidate["bodySha256"])
    # Alternate agencies inside each timing stratum; never inspect price coverage to select.
    chosen = []
    for timing in ("SAME_DAY_CAPTURE", "LATER_ARCHIVE_CAPTURE_UNVERIFIED"):
        groups = {
            policy: [c for c in unique.values() if c["policyURL"] == policy and c["timing"] == timing]
            for policy in OFFICIAL_POLICIES.values()
        }
        for i in range(max(map(len, groups.values()), default=0)):
            for group in groups.values():
                if i < len(group) and len(chosen) < limit:
                    chosen.append(group[i])
    return audits, chosen


def market_pilot_forecasts(out: Path, plan: dict, client: httpx.Client) -> dict:
    destination = out / "official-forecasts.json"
    if destination.exists():
        saved = engine.read(destination)
        if saved["planSha256"] != plan["recordSha256"]:
            raise ValueError("Forecast plan mismatch")
        return saved
    records = []
    for article in plan["selected"]:
        path = out / "forecasts" / (str(article["articleId"]) + ".json")
        identity = {"planSha256": plan["recordSha256"], "articleId": article["articleId"],
                    "bodySha256": article["bodySha256"], "rawSha256": article["rawSha256"]}
        if path.exists():
            saved = engine.read(path)
            if saved["identity"] != identity:
                raise ValueError("Forecast checkpoint mismatch")
            records.append(saved)
            continue
        try:
            with capture_inference("official-source-pilot", identity) as provenance:
                forecasts = fresh.infer(client, plan["model"], article["packet"])
            if not provenance or any(
                p["model_digest"] != approved_digest(plan["model"]) for p in provenance
            ):
                raise ValueError("Unverified inference provenance")
            record = {"identity": identity, "status": "SEALED", "forecasts": forecasts,
                      "inferenceProvenance": provenance}
        except (ValueError, KeyError, TypeError, httpx.HTTPError) as exc:
            record = {"identity": identity, "status": "FAILED", "error": type(exc).__name__,
                      "forecasts": []}
        records.append(engine.seal(path, record))
    return engine.seal(destination, {
        "planSha256": plan["recordSha256"], "records": records,
        "sealedAt": datetime.now(UTC).isoformat(), "evaluationPricesRead": False,
        "historicalResearchOnly": True, "promotionAllowed": False,
    })


def pilot_metrics(rows: list[dict]) -> dict:
    result = {}
    for timing in ("SAME_DAY_CAPTURE", "LATER_ARCHIVE_CAPTURE_UNVERIFIED"):
        for horizon in (1, 5):
            group = [r for r in rows if r["timing"] == timing and r["horizon"] == horizon]
            scored = [r for r in group if r["status"] == "SCORED"]
            result[f"{timing}:H{horizon}"] = {
                "forecastPairs": len(group), "scored": len(scored),
                "unscored": len(group) - len(scored),
                "absoluteCorrect": sum(r["prediction"] == r["actualDirection"] for r in scored),
                "relativeCorrect": sum(r["prediction"] == r["relativeActualDirection"] for r in scored),
                "uniquePriceWindows": len({
                    (r["symbol"], r["entryDay"], r["exitDay"]) for r in scored
                }),
            }
    return result


def score_pilot(plan: dict, sealed: dict, prices: Path) -> dict:
    if sealed["planSha256"] != plan["recordSha256"] or sealed["evaluationPricesRead"] is not False:
        raise ValueError("Forecasts must be sealed before price loading")
    price_hash = sha(prices.read_bytes())
    series = {}
    for bar in _prices(prices):
        days = series.setdefault(bar.symbol, {})
        if bar.day in days:
            raise ValueError("Duplicate price observation")
        days[bar.day] = bar.adjusted_close
    if sha(prices.read_bytes()) != price_hash:
        raise ValueError("Price input changed during scoring")
    asof = min(datetime.now(UTC).date(),
               max((day for days in series.values() for day in days), default=date.min)
               + timedelta(days=2))
    rows = []
    by_id = {a["articleId"]: a for a in plan["selected"]}
    for record in sealed["records"]:
        article = by_id[record["identity"]["articleId"]]
        anchor = datetime.fromisoformat(article["publishedAt"])
        if article["timing"] == "SAME_DAY_CAPTURE":
            anchor = datetime.fromisoformat(article["observedAt"])
        for forecast in record["forecasts"]:
            inst = forecast["instrument"]
            for horizon in (1, 5):
                actual = forward.outcome(inst, anchor, horizon, series, asof)
                rows.append({"articleId": article["articleId"], "source": article["source"],
                             "timing": article["timing"], "symbol": inst["symbol"],
                             "market": inst["market"], "prediction": forecast["direction"],
                             "horizon": horizon, **actual})
    return {"pricesSha256": price_hash, "asOfExclusive": asof.isoformat(),
            "metrics": pilot_metrics(rows), "rows": rows,
            "marketReturnsAnalyzed": any(r["status"] == "SCORED" for r in rows),
            "priceWindow": "first benchmark session strictly after historical source anchor, then H1/H5",
            "historicalResearchOnly": True, "firstPublicAvailabilityVerified": False}


def run_resume(root: Path, out: Path, recovery_dir: Path, model: str, limit: int,
               client: httpx.Client) -> dict:
    root = root.resolve()
    if (out.is_symlink() or out.resolve().parent != root or not out.name.startswith("p1-source-resume-")
            or recovery_dir.is_symlink() or recovery_dir.resolve().parent != root):
        raise ValueError("Distinct local source research directories required")
    if not 1 <= limit <= 30:
        raise ValueError("Pilot limit must be 1..30")
    approved_digest(model)
    recovery_plan = engine.read(recovery_dir / "recovery-plan.json")
    recovery = engine.read(recovery_dir / "recovery-report.json")
    if (recovery["policy"] != RECOVERY_POLICY
            or recovery["status"] != "RECOVERY_CANDIDATE_REVIEW_READY"
            or recovery["planSha256"] != recovery_plan["recordSha256"]):
        raise ValueError("Verified recovery evidence required")
    db_path = root / "news.sqlite3"
    if db_path.is_symlink() or not db_path.is_file():
        raise ValueError("Existing regular source DB required")
    mappings_path = root / "semantic-market-resolution-v2" / "reviewed-alias-mappings.csv"
    prices = root / "semantic-market-resolution-v2" / "expanded-adjusted-daily.csv"
    mappings_hash = sha(mappings_path.read_bytes())
    config = {"policy": RESUME_POLICY, "recoverySha256": recovery["recordSha256"],
              "model": model, "limit": limit, "mappingsSha256": mappings_hash,
              "officialPolicies": OFFICIAL_POLICIES}
    out.mkdir(exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        residual_path = out / "residual-report.json"
        plan_path = out / "official-plan.json"
        if residual_path.exists() and plan_path.exists():
            residual = engine.read(residual_path)
            plan = engine.read(plan_path)
            if residual["config"] != config or plan["config"] != config:
                raise ValueError("Research config changed")
        else:
            with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
                db.execute("PRAGMA query_only=ON")
                db.execute("BEGIN")
                available = tables(db)
                source_rows = recovery["developmentRows"] + recovery["distinctRows"]
                checked = [residual_review(db, available, item) for item in source_rows]
                audits, selected = official_inventory(db, _mappings(mappings_path), limit)
                db.rollback()
            if sha(mappings_path.read_bytes()) != mappings_hash:
                raise ValueError("Mappings changed during source selection")
            residual = engine.seal(residual_path, {
                "config": config, "metrics": residual_summary(checked),
                "bySource": {
                    source: residual_summary([r for r in checked if r["source"] == source])
                    for source in sorted({r["source"] for r in checked})
                }, "rows": checked,
            })
            plan = engine.seal(plan_path, {
                "config": config, "model": model, "inventory": audits, "selected": selected,
                "outcomesUsedForSelection": False, "mediaPermissionAssumed": False,
                "firstPublicAvailabilityVerified": False,
            })
        sealed = market_pilot_forecasts(out, plan, client)
        destination = out / "resume-report.json"
        if destination.exists():
            saved = engine.read(destination)
            if saved["forecastSha256"] != sealed["recordSha256"]:
                raise ValueError("Final report forecast mismatch")
            return saved
        evaluation = score_pilot(plan, sealed, prices) if plan["selected"] else {
            "marketReturnsAnalyzed": False, "metrics": {}, "rows": [],
            "reason": "NO_ELIGIBLE_OFFICIAL_CAPTURE",
        }
        return engine.seal(destination, {
            "status": ("HISTORICAL_MARKET_PILOT_EVALUATED" if evaluation["marketReturnsAnalyzed"]
                       else "HISTORICAL_MARKET_PILOT_UNSCORED"),
            "policy": RESUME_POLICY, "residualSha256": residual["recordSha256"],
            "planSha256": plan["recordSha256"], "forecastSha256": sealed["recordSha256"],
            "residual": residual["metrics"], "residualBySource": residual["bySource"],
            "officialInventory": dict(Counter(r["status"] for r in plan["inventory"])),
            "officialBySource": {
                source: dict(Counter(r["status"] for r in plan["inventory"] if r["source"] == source))
                for source in sorted({r["source"] for r in plan["inventory"]})
            },
            "selected": len(plan["selected"]),
            "selectionTiming": dict(Counter(r["timing"] for r in plan["selected"])),
            "forecastStatuses": dict(Counter(r["status"] for r in sealed["records"])),
            "noForecastArticles": sum(r["status"] == "SEALED" and not r["forecasts"]
                                      for r in sealed["records"]),
            "evaluation": evaluation, "databaseModified": False, "sourceNetworkAccessed": False,
            "approvedForTraining": False, "promotionAllowed": False, "independentValidation": False,
            "limitations": [
                "Media rights signals are not legal determinations; no media inference or training.",
                "Official agency text policies apply only to narrowly matched first-party releases.",
                "Exact capture hashes and re-extraction agreement are not semantic gold.",
                "Later captured archived releases may contain changes; not PIT-qualified.",
                "Historical outcomes already existed before local model calls; no prospective claim.",
                "Daily next-session windows do not measure the immediate publication reaction.",
                "No training, model promotion, or automatic bulk recovery.",
            ],
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("census", "compare", "validate", "recover", "resume"), default="census")
    parser.add_argument("--census-dir", type=Path)
    parser.add_argument("--extraction-dir", type=Path)
    parser.add_argument("--validator-dir", type=Path)
    parser.add_argument("--recovery-dir", type=Path)
    parser.add_argument("--model", default="gemma4:e2b")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    if args.phase == "resume":
        if args.recovery_dir is None:
            parser.error("--recovery-dir required for resume")
        with httpx.Client(timeout=300, trust_env=False) as client:
            report = run_resume(args.data_dir, args.output_dir, args.recovery_dir,
                                args.model, args.limit, client)
        summary = {**report, "evaluation": {k: v for k, v in report["evaluation"].items()
                                              if k != "rows"}}
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    if args.recovery_dir is not None:
        parser.error("--recovery-dir is only used for resume")
    if args.phase == "recover":
        if args.census_dir is None or args.extraction_dir is None or args.validator_dir is None:
            parser.error("--census-dir, --extraction-dir and --validator-dir required")
        report = run_recovery(args.data_dir, args.output_dir, args.census_dir,
                              args.extraction_dir, args.validator_dir)
        print(json.dumps({k: v for k, v in report.items()
                          if k not in ("developmentRows", "distinctRows")},
                         ensure_ascii=False, indent=2))
        return
    if args.validator_dir is not None:
        parser.error("--validator-dir is only used for recover")
    if args.phase == "validate":
        if args.extraction_dir is None or args.census_dir is not None:
            parser.error("--extraction-dir is required for validate")
        report = run_validator(args.data_dir, args.output_dir, args.extraction_dir)
        print(json.dumps({k: v for k, v in report.items() if k != "rows"},
                         ensure_ascii=False, indent=2))
        return
    if args.extraction_dir is not None:
        parser.error("--extraction-dir is only used for validate")
    if args.phase == "compare":
        if args.census_dir is None:
            parser.error("--census-dir is required for compare")
        report = run_extraction(args.data_dir, args.output_dir, args.census_dir)
        print(json.dumps({k: v for k, v in report.items() if k != "rows"},
                         ensure_ascii=False, indent=2))
        return
    if args.census_dir is not None:
        parser.error("--census-dir is only used for compare")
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
