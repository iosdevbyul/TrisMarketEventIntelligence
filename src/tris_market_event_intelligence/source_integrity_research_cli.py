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
from importlib import import_module, metadata
from pathlib import Path

from tris_market_event_intelligence import autonomous_continuous_learning_cli as engine
from tris_market_event_intelligence import target_relevance_research_cli as relevance
from tris_market_event_intelligence.news_content_quality import classify
from tris_market_event_intelligence.source_article_content import extract_html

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("census", "compare"), default="census")
    parser.add_argument("--census-dir", type=Path)
    args = parser.parse_args()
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
