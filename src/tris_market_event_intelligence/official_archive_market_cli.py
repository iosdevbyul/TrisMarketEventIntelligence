"""Bounded official archive acquisition and retrospective market replay."""
from __future__ import annotations

import argparse
import base64
import csv
import fcntl
import json
import re
import time
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from zoneinfo import ZoneInfo

import httpx

from tris_market_event_intelligence import autonomous_continuous_learning_cli as engine
from tris_market_event_intelligence import fresh_market_forecast_cli as fresh
from tris_market_event_intelligence import source_integrity_research_cli as integrity
from tris_market_event_intelligence.local_ai_adapter import approved_digest
from tris_market_event_intelligence.market_outcome_validation_cli import _mappings

POLICY = "official-archive-market-v1"
INDEXES = {
    "FOMC": "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
    "CPI": "https://www.bls.gov/bls/news-release/cpi.htm",
    "PPI": "https://www.bls.gov/bls/news-release/ppi.htm",
    "EMPLOYMENT": "https://www.bls.gov/bls/news-release/empsit.htm",
}
SOURCE = {"FOMC": "fed_monetary", "CPI": "bls_cpi", "PPI": "bls_ppi",
          "EMPLOYMENT": "bls_employment"}
BLS_SLUG = {"CPI": "cpi", "PPI": "ppi", "EMPLOYMENT": "empsit"}
BLS_TITLE = {"CPI": "Consumer Price Index", "PPI": "Producer Price Index",
             "EMPLOYMENT": "The Employment Situation"}
ZONE = ZoneInfo("America/New_York")
MAX_RELEASES = 48
MAX_BYTES = 2_000_000
MONTH_DATE = r"(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, \d{4}"
CLOCK = r"(\d{1,2}:\d{2})\s*([ap])\.?m\.?"
FED_CLOCK = re.compile(r"For release at\s+" + CLOCK + r"\s+(EDT|EST|ET)\b", re.IGNORECASE)
BLS_CLOCK = re.compile(
    r"Transmission of material in this release is embargoed until\s+" + CLOCK
    + r"\s*\((ET|EDT|EST)\)\s+(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),?\s+("
    + MONTH_DATE + r")", re.IGNORECASE,
)
LABELS = ("UP", "DOWN", "NEUTRAL")


def coverage(path: Path) -> dict:
    """Selection reads only symbol and date columns, never price values."""
    days = defaultdict(set)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            days[row["symbol"]].add(date.fromisoformat(row["date"]))
    required = {s for _, symbol, benchmark, _ in fresh.BASE.values() for s in (symbol, benchmark)}
    if not required <= days.keys():
        raise ValueError("Existing broad target or benchmark price dates missing")
    start = max(min(days[s]) for s in required)
    end = min(max(days[s]) for s in required)
    if start >= end:
        raise ValueError("No common historical date range")
    return {"start": start.isoformat(), "end": end.isoformat(), "symbolCount": len(days),
            "required": {s: {"start": min(days[s]).isoformat(), "end": max(days[s]).isoformat(),
                             "sessions": len(days[s])} for s in sorted(required)}}


def release_date(kind: str, url: str) -> date | None:
    try:
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or parsed.username or parsed.password or parsed.port is not None
                or parsed.query or parsed.fragment):
            return None
        if kind == "FOMC" and parsed.hostname == "www.federalreserve.gov":
            match = re.fullmatch(r"/newsevents/pressreleases/monetary(\d{8})a\.htm", parsed.path)
            return datetime.strptime(match[1], "%Y%m%d").date() if match else None
        if kind in BLS_SLUG and parsed.hostname == "www.bls.gov":
            match = re.fullmatch(r"/news\.release/archives/" + BLS_SLUG[kind] + r"_(\d{8})\.htm",
                                 parsed.path)
            return datetime.strptime(match[1], "%m%d%Y").date() if match else None
    except ValueError:
        return None
    return None


def probe_html(raw: bytes) -> integrity.StructureProbe:
    if len(raw) > MAX_BYTES:
        raise ValueError("HTML_TOO_LARGE")
    probe = integrity.StructureProbe()
    probe.feed(raw.decode("utf-8-sig", errors="strict"))
    probe.close()
    return probe


def discover(kind: str, raw: bytes, start: date, end: date) -> list[dict]:
    probe = probe_html(raw)
    links = {}
    for i, node in enumerate(probe.nodes):
        if node["tag"] != "a" or not node["attrs"].get("href"):
            continue
        url = urljoin(INDEXES[kind], node["attrs"]["href"])
        day = release_date(kind, url)
        if day is not None and start <= day <= end:
            links[url] = {"kind": kind, "url": url, "date": day.isoformat(),
                          "indexURL": INDEXES[kind], "linkText": integrity.node_text(probe, i, clean=True)}
    return sorted(links.values(), key=lambda row: (row["date"], row["url"]))


def capture(client: httpx.Client, out: Path, url: str, kind: str) -> dict:
    if url != INDEXES[kind] and release_date(kind, url) is None:
        raise ValueError("URL outside fixed archive scope")
    path = out / "captures" / (integrity.sha(url.encode()) + ".json")
    if path.exists():
        record = engine.read(path)
        if record["url"] != url:
            raise ValueError("Capture identity mismatch")
        return record
    time.sleep(1.0)
    result = {"url": url, "requestedAt": datetime.now(UTC).isoformat()}
    try:
        with client.stream("GET", url, follow_redirects=False) as response:
            result["httpStatus"] = response.status_code
            result["contentType"] = response.headers.get("content-type", "")
            if response.status_code != 200:
                result["status"] = "HTTP_UNAVAILABLE"
            elif "text/html" not in result["contentType"].lower():
                result["status"] = "NOT_HTML"
            else:
                raw = bytearray()
                for chunk in response.iter_bytes():
                    raw.extend(chunk)
                    if len(raw) > MAX_BYTES:
                        raise ValueError("HTML_TOO_LARGE")
                result.update({"status": "CAPTURED", "rawSha256": integrity.sha(bytes(raw)),
                               "rawBase64": base64.b64encode(raw).decode("ascii")})
    except (httpx.HTTPError, ValueError) as exc:
        result.update({"status": "CAPTURE_FAILED", "error": type(exc).__name__})
    result["observedAt"] = datetime.now(UTC).isoformat()
    return engine.seal(path, result)


def captured_bytes(record: dict) -> bytes:
    if record["status"] != "CAPTURED":
        raise ValueError("Original unavailable")
    raw = base64.b64decode(record["rawBase64"], validate=True)
    if len(raw) > MAX_BYTES or integrity.sha(raw) != record["rawSha256"]:
        raise ValueError("Original digest mismatch")
    return raw


def declared_clock(day: date, match: re.Match) -> datetime:
    clock = datetime.strptime(match[1] + " " + match[2].upper() + "M", "%I:%M %p").time()
    stamp = datetime.combine(day, clock, ZONE)
    if match[3].upper() not in {"ET", stamp.tzname()}:
        raise ValueError("Declared time zone mismatch")
    return stamp


def fed_text(probe: integrity.StructureProbe, day: date) -> tuple[str, str, datetime, str]:
    title = "Federal Reserve issues FOMC statement"
    headings = [i for i, n in enumerate(probe.nodes) if n["tag"] in {"h1", "h2", "h3"}
                and integrity.title_key(integrity.node_text(probe, i, clean=True)) == title.casefold()]
    if len(headings) != 1:
        raise ValueError("FOMC_TITLE_UNCONFIRMED")
    page = integrity.node_text(probe, 0, clean=False)
    date_text = day.strftime("%B ") + str(day.day) + day.strftime(", %Y")
    matches = list(FED_CLOCK.finditer(page))
    if date_text not in page or len(matches) != 1:
        raise ValueError("FOMC_DECLARED_CLOCK_UNCONFIRMED")
    match = matches[0]
    # Preserve the exact statement paragraphs, not subsequent implementation notes or site UI.
    paragraphs = []
    started = False
    for i, node in enumerate(probe.nodes):
        if i <= headings[0] or node["tag"] != "p":
            continue
        text = integrity.node_text(probe, i, clean=True)
        if FED_CLOCK.search(text):
            started = True
            continue
        if not started:
            # Some official layouts put the release clock in a non-paragraph element.
            if re.search(r"\b(?:economic activity|indicators|Committee|inflation)\b", text, re.IGNORECASE):
                started = True
            else:
                continue
        if re.match(r"(?:For media inquiries|Implementation Note|Last Update:)", text, re.IGNORECASE):
            break
        if text:
            paragraphs.append(text)
        if text.startswith("Voting ") and "monetary policy action" in text:
            break
    body = integrity.normalize(" ".join(paragraphs))
    if not re.search(r"\bfederal funds rate\b", body, re.IGNORECASE) or not re.search(
        r"\b(?:Voting for|voted)\b", body, re.IGNORECASE
    ):
        raise ValueError("FOMC_STATEMENT_BOUNDARY_UNCONFIRMED")
    return title, body, declared_clock(day, match), date_text + " " + match.group()


def bls_text(probe: integrity.StructureProbe, kind: str, day: date) -> tuple[str, str, datetime, str]:
    title = BLS_TITLE[kind]
    blocks = [integrity.node_text(probe, i, clean=True) for i, n in enumerate(probe.nodes)
              if n["tag"] == "pre"]
    matches = [(i, m) for i, block in enumerate(blocks) for m in BLS_CLOCK.finditer(block)]
    if len(matches) != 1:
        raise ValueError("BLS_DECLARED_CLOCK_UNCONFIRMED")
    index, match = matches[0]
    if datetime.strptime(match[4], "%B %d, %Y").date() != day:
        raise ValueError("BLS_RELEASE_DATE_MISMATCH")
    # Narrow release lead only. Preserve full HTML separately including all tables.
    # Stop at the first table marker when it is present in the same pre block.
    block = blocks[index]
    heading = re.search(r"\b" + re.escape(title) + r"\s*[-–—]", block, re.IGNORECASE)
    if heading is None and index + 1 < len(blocks):
        block = blocks[index + 1]
        heading = re.search(r"\b" + re.escape(title) + r"\s*[-–—]", block, re.IGNORECASE)
    if heading is None:
        raise ValueError("BLS_RELEASE_LEAD_UNCONFIRMED")
    body = re.split(r"\bTable\s+(?:[A-Z]|\d+)[.:]", block[heading.start():], maxsplit=1)[0]
    body = integrity.normalize(body)
    if not re.search(r"\d", body) or not re.search(r"\b(?:percent|employment|payroll)\b", body,
                                                  re.IGNORECASE):
        raise ValueError("BLS_NUMERIC_LEAD_UNCONFIRMED")
    return title, body, declared_clock(day, match), match.group()


def source_candidate(item: dict, original: dict, mappings: dict, *,
                     parse=None, extract_fed=fed_text, extract_bls=bls_text) -> dict:
    audit = {**item, "captureSha256": original["recordSha256"], "observedAt": original["observedAt"],
             "captureStatus": original["status"]}
    if original["status"] != "CAPTURED":
        return {**audit, "status": original["status"]}
    try:
        raw = captured_bytes(original)
        probe = probe_html(raw) if parse is None else parse(raw, original)
        day = date.fromisoformat(item["date"])
        kind = item["kind"]
        title, body, published, evidence = (
            extract_fed(probe, day) if kind == "FOMC" else extract_bls(probe, kind, day)
        )
        if published > datetime.fromisoformat(original["observedAt"]):
            raise ValueError("DECLARED_TIME_AFTER_CAPTURE")
        notices = integrity.notice_categories(body + " " + integrity.node_text(probe, 0, clean=False))
        if set(notices) - {"NO_NOTICE_NOT_PERMISSION"}:
            return {**audit, "status": "RIGHTS_OR_ACCESS_REVIEW_REQUIRED", "noticeCategories": notices}
        if (integrity.indicators(body) or integrity.EXTRA_UI.search(body)
                or re.search(r"\b(?:corrected release|revised release|correction notice)\b", body, re.IGNORECASE)):
            raise ValueError("SOURCE_QUALITY_OR_REVISION_REVIEW_REQUIRED")
        passages = [p for p in fresh.evidence_passages(body) if fresh.substantive(p["text"])]
        if not passages:
            raise ValueError("NO_SUBSTANTIVE_PASSAGES")
    except (ValueError, UnicodeError, RecursionError) as exc:
        return {**audit, "status": "SOURCE_REVIEW_REQUIRED", "reason": str(exc)[:120]}
    return {**audit, "status": "RESEARCH_CANDIDATE", "articleId": integrity.sha(item["url"].encode()),
            "source": SOURCE[kind], "bodySha256": integrity.sha(body.encode()),
            "rawSha256": original["rawSha256"], "body": body,
            "publishedAt": published.isoformat(), "declaredTimeEvidence": evidence,
            "timing": "LATER_ARCHIVE_CAPTURE_UNVERIFIED", "firstAvailabilityVerified": False,
            "scope": "FOMC_STATEMENT_PARAGRAPHS" if kind == "FOMC" else "BLS_RELEASE_LEAD_ONLY",
            "policyURL": integrity.OFFICIAL_POLICIES["FED" if kind == "FOMC" else "BLS"],
            "packet": {"title": title, "publishedAt": published.isoformat(),
                       "sourcePassages": passages, "instruments": fresh.universe(
                           {"title": title, "body": body}, mappings),
                       "bodyTruncated": len(body) > 12000 or kind != "FOMC"}}


def confusion(rows: list[dict]) -> dict:
    result = {}
    for horizon in (1, 5):
        selected = [r for r in rows if r["horizon"] == horizon and r["status"] == "SCORED"]
        for field in ("actualDirection", "relativeActualDirection"):
            matrix = {actual: dict.fromkeys(LABELS, 0) for actual in LABELS}
            for row in selected:
                matrix[row[field]][row["prediction"]] += 1
            recalls = [matrix[label][label] / sum(matrix[label].values()) for label in LABELS
                       if sum(matrix[label].values())]
            f1 = []
            for label in LABELS:
                total = sum(matrix[label].values()) + sum(matrix[a][label] for a in LABELS)
                if total:
                    f1.append(2 * matrix[label][label] / total)
            result[f"H{horizon}:{field}"] = {
                "matrixActualByPredicted": matrix, "scored": len(selected),
                "accuracy": sum(matrix[l][l] for l in LABELS) / len(selected) if selected else None,
                "balancedAccuracyObservedClasses": sum(recalls) / len(recalls) if recalls else None,
                "macroF1PresentClasses": sum(f1) / len(f1) if f1 else None,
            }
    return result


def run(root: Path, out: Path, model: str, limit: int, client: httpx.Client) -> dict:
    root = root.resolve()
    if out.is_symlink() or out.resolve().parent != root or not out.name.startswith("p1-official-archive-"):
        raise ValueError("Separate archive output directory required")
    if not 1 <= limit <= MAX_RELEASES:
        raise ValueError("Limit must be 1..48")
    approved_digest(model)
    prices = root / "semantic-market-resolution-v2/expanded-adjusted-daily.csv"
    mappings = root / "semantic-market-resolution-v2/reviewed-alias-mappings.csv"
    config = {"policy": POLICY, "model": model, "limit": limit, "coverage": coverage(prices),
              "mappingsSha256": integrity.sha(mappings.read_bytes()), "indexes": INDEXES,
              "horizons": [1, 5], "window": "next benchmark close to H1/H5 later close"}
    out.mkdir(exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        engine.seal(out / "config.json", config)
        discovery_path = out / "discovery.json"
        if discovery_path.exists():
            discovery = engine.read(discovery_path)
        else:
            indexes, links = [], []
            for kind, url in INDEXES.items():
                original = capture(client, out, url, kind)
                found = []
                if original["status"] == "CAPTURED":
                    try:
                        found = discover(kind, captured_bytes(original),
                                         date.fromisoformat(config["coverage"]["start"]),
                                         date.fromisoformat(config["coverage"]["end"]))
                    except (ValueError, RecursionError):
                        original = {**original, "status": "INDEX_PARSE_FAILED"}
                indexes.append({"kind": kind, "status": original["status"],
                                "recordSha256": original["recordSha256"], "links": len(found)})
                links.extend(found)
            # Chronological source-only selection; no outcome-dependent replacement.
            links.sort(key=lambda row: (row["date"], row["kind"], row["url"]))
            discovery = engine.seal(discovery_path, {"indexes": indexes, "links": links,
                                                     "selected": links[:limit]})
        plan_path = out / "official-plan.json"
        if plan_path.exists():
            plan = engine.read(plan_path)
            if plan["discoverySha256"] != discovery["recordSha256"]:
                raise ValueError("Discovery binding mismatch")
        else:
            aliases = _mappings(mappings)
            rows = [source_candidate(item, capture(client, out, item["url"], item["kind"]), aliases)
                    for item in discovery["selected"]]
            if integrity.sha(mappings.read_bytes()) != config["mappingsSha256"]:
                raise ValueError("Mappings changed")
            plan = engine.seal(plan_path, {"model": model, "discoverySha256": discovery["recordSha256"],
                                          "config": config, "inventory": rows,
                                          "selected": [r for r in rows if r["status"] == "RESEARCH_CANDIDATE"],
                                          "outcomesUsedForSelection": False})
        sealed = integrity.market_pilot_forecasts(out, plan, client)
        destination = out / "archive-report.json"
        if destination.exists():
            saved = engine.read(destination)
            if saved["forecastSha256"] != sealed["recordSha256"]:
                raise ValueError("Report forecast binding mismatch")
            return saved
        evaluation = integrity.score_pilot(plan, sealed, prices) if plan["selected"] else {
            "marketReturnsAnalyzed": False, "rows": [], "metrics": {},
            "reason": "NO_ELIGIBLE_ARCHIVE_CAPTURE",
        }
        return engine.seal(destination, {
            "policy": POLICY,
            "status": "HISTORICAL_ARCHIVE_EVALUATED" if evaluation["marketReturnsAnalyzed"]
            else "HISTORICAL_ARCHIVE_UNSCORED",
            "priceDateCoverage": config["coverage"], "indexes": discovery["indexes"],
            "discovered": len(discovery["links"]), "attempted": len(plan["inventory"]),
            "inventory": dict(Counter(r["status"] for r in plan["inventory"])),
            "byKind": {k: dict(Counter(r["status"] for r in plan["inventory"] if r["kind"] == k))
                       for k in INDEXES},
            "selected": len(plan["selected"]), "forecastStatuses": dict(
                Counter(r["status"] for r in sealed["records"])),
            "noForecastArticles": sum(r["status"] == "SEALED" and not r["forecasts"]
                                      for r in sealed["records"]),
            "planSha256": plan["recordSha256"], "forecastSha256": sealed["recordSha256"],
            "evaluation": evaluation, "confusion": confusion(evaluation["rows"]),
            "databaseModified": False, "historicalResearchOnly": True,
            "pointInTimeQualified": False, "approvedForTraining": False, "promotionAllowed": False,
            "limitations": [
                "Later archive captures may differ from the originally published version.",
                "BLS lead-only scope omits tables; original HTML retained.",
                "No original-time availability or independently verified price claim.",
                "Next-session close windows omit immediate publication reaction.",
                "No expectation data, causal claim, training or independent validation.",
            ],
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--acquire", action="store_true", required=True,
                        help="Explicit opt-in bounded official archive HTTP acquisition")
    parser.add_argument("--model", default="gemma4:e2b")
    parser.add_argument("--limit", type=int, default=MAX_RELEASES)
    args = parser.parse_args()
    with httpx.Client(timeout=45, trust_env=False, headers={
        "User-Agent": "TrisMarketEventIntelligence/0.1 (local research)",
        "Accept": "text/html",
    }) as client:
        report = run(args.data_dir, args.output_dir, args.model, args.limit, client)
    print(json.dumps({**report, "evaluation": {k: v for k, v in report["evaluation"].items()
                                              if k != "rows"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
