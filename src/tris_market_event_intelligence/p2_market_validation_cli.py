"""Historical market validation of sealed economic summaries."""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx

from tris_market_event_intelligence.economic_impact_cli import checked_records
from tris_market_event_intelligence.experience_memory import digest
from tris_market_event_intelligence.fresh_forecast_learning_cli import metrics, publication_rows
from tris_market_event_intelligence.fresh_market_forecast_cli import infer, universe
from tris_market_event_intelligence.gemma_original_article_batch_cli import verified_articles
from tris_market_event_intelligence.local_ai_adapter import capture_inference
from tris_market_event_intelligence.market_outcome_validation_cli import _mappings


def packet_for(record: dict, article: dict, mappings: dict) -> dict:
    if record["body_sha256"] != article["bodySha256"]:
        raise ValueError("Source identity mismatch")
    if record["published_at"] != article["publishedAt"]:
        raise ValueError("Publication mismatch")
    published = datetime.fromisoformat(article["publishedAt"])
    if published.utcoffset() is None:
        raise ValueError("Publication must be timezone-aware")
    if "error" in record or record.get("summary_coverage") != "COMPLETE":
        raise ValueError("Incomplete economic analysis")
    summary = record["summary"]
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("Missing summary")
    return {
        "title": article["title"], "publishedAt": article["publishedAt"],
        "sourcePassages": [{"id": "SUMMARY", "text": summary}],
        "economicAssessments": record["assessments"],
        "instruments": universe(article, mappings),
        "summaryIsDerived": True,
    }


def seal(args: argparse.Namespace) -> None:
    articles, _ = verified_articles(args.db, None)
    by_id = {a["articleId"]: a for a in articles}
    mappings = _mappings(args.mappings)
    records = [r for directory in args.analysis for r in checked_records(directory)]
    if len({r["article_id"] for r in records}) != len(records):
        raise ValueError("Duplicate article")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    forecasts = []
    skipped = []
    with httpx.Client(timeout=300, trust_env=False) as client:
        for record in records:
            article_id = record["article_id"]
            try:
                packet = packet_for(record, by_id[article_id], mappings)
                identity = {
                    "articleId": article_id, "bodySha256": record["body_sha256"],
                    "model": args.model, "packet": packet,
                    "economicRecordSha256": digest(record), "version": "p2-v1",
                }
                key = digest(identity)
                with capture_inference("p2-market-forecast", [key]) as provenance:
                    rows = infer(client, args.model, packet)
                result = {
                    "id": key, "identity": identity, "forecasts": rows,
                    "generatedAt": datetime.now(UTC).isoformat(),
                    "forecastSealedBeforeOutcomes": False,
                    "historicalResearchOnly": True, "inferenceProvenance": provenance,
                }
                result["recordSha256"] = digest(result)
                forecasts.append(result)
            except (ValueError, KeyError, TypeError) as exc:
                skipped.append({"articleId": article_id, "reason": str(exc)})
    payload = {"records": forecasts, "skipped": skipped, "historicalResearchOnly": True}
    payload["sha256"] = digest(payload)
    with (args.output_dir / "sealed.json").open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"articles": len(forecasts), "skipped": skipped,
                      "forecasts": sum(len(r["forecasts"]) for r in forecasts)}))


def evaluate(sealed: Path, prices: Path, output: Path) -> None:
    payload = json.loads(sealed.read_text(encoding="utf-8"))
    expected = payload.pop("sha256")
    if digest(payload) != expected:
        raise ValueError("Seal integrity failure")
    records = payload["records"]
    rows = publication_rows(records, prices)
    report = {
        "sealSha256": expected, "marketRows": rows, "metrics": metrics(rows),
        "skipped": payload["skipped"],
        "abstainedArticles": sum(not r["forecasts"] for r in records),
        "historicalResearchOnly": True, "prospectivePredictionAccuracy": None,
        "promotionAllowed": False,
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "marketRows"}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("seal")
    run.add_argument("--analysis", type=Path, action="append", required=True)
    for name in ("db", "mappings", "output-dir"):
        run.add_argument("--" + name, type=Path, required=True)
    run.add_argument("--model", default="gemma4:e2b")
    score = commands.add_parser("evaluate")
    for name in ("sealed", "prices", "output"):
        score.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "seal":
        seal(args)
    else:
        evaluate(args.sealed, args.prices, args.output)


if __name__ == "__main__":
    main()
