"""One-command development and frozen independent historical hybrid validation."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import httpx

from tris_market_event_intelligence.autonomous_market_experience_cli import cohort, read_sealed
from tris_market_event_intelligence.compute_coordination import learning_reservation
from tris_market_event_intelligence.experience_memory import digest
from tris_market_event_intelligence.fresh_forecast_learning_cli import load_forecasts
from tris_market_event_intelligence.historical_experience_abc_v2_cli import (
    _sealed,
    load_experiences,
)
from tris_market_event_intelligence.hybrid_direction_model import FIELDS
from tris_market_event_intelligence.hybrid_learning_curve import BUDGETS, learning_curve
from tris_market_event_intelligence.hybrid_market_research_cli import (
    SYSTEM,
    evaluate,
    extraction_coverage,
    materialize_rows,
)
from tris_market_event_intelligence.hybrid_model_comparison import feature_quality


def split_check(development: list[dict], validation: list[dict]) -> None:
    for field in ("articleId", "bodySha256"):
        values = [r[field] for r in [*development, *validation]]
        if len(values) != len(set(values)):
            raise ValueError("Duplicate or overlapping article identity: " + field)
    if development and validation:
        last = max(datetime.fromisoformat(r["packet"]["publishedAt"]) for r in development)
        if any(datetime.fromisoformat(r["packet"]["publishedAt"]) <= last for r in validation):
            raise ValueError("Validation must follow the development publication period")


def run(args: argparse.Namespace, client: httpx.Client) -> dict:
    if not 1 <= args.limit <= 100:
        raise ValueError("Validation limit must be 1..100")
    root = args.data_dir.resolve()
    prior = root / "autonomous-market-experience-v1"
    development = root / "autonomous-market-experience-v2"
    exposed = root / "market-research-campaign-v1" / "validation"
    forecasts = root / "fresh-market-forecast-v1"
    experiences = root / "fresh-forecast-learning-v1"
    mapping = root / "semantic-market-resolution-v2"
    prices = mapping / "expanded-adjusted-daily.csv"
    mappings = mapping / "reviewed-alias-mappings.csv"
    out = args.output_dir.resolve()
    protected = (prior, development, exposed.parent, forecasts, experiences, mapping)
    if args.output_dir.is_symlink() or out == root or any(
        out.is_relative_to(p) or p.is_relative_to(out) for p in protected
    ):
        raise ValueError("Separate research output required")
    price_hash = hashlib.sha256(prices.read_bytes()).hexdigest()
    dev = []
    for source in (development, exposed):
        plan = read_sealed(source / "cohort.json")
        if plan["config"]["pricesSha256"] != price_hash:
            raise ValueError("Frozen price source mismatch")
        dev.extend(plan["identities"])
    split_check(dev, [])
    exclusions = [prior, development, exposed]
    originals = load_forecasts(forecasts)
    memories = load_experiences(experiences)
    config = {
        "model": args.model, "limit": args.limit, "pricesSha256": price_hash,
        "mappingsSha256": hashlib.sha256(mappings.read_bytes()).hexdigest(),
        "featurePolicy": digest({"system": SYSTEM, "fields": FIELDS}),
        "developmentDigest": digest(dev),
        "exclusions": [read_sealed(p / "cohort.json")["recordSha256"] for p in exclusions],
        "originalDigest": digest(originals), "seedDigest": digest(memories),
        "evaluationPolicy": "fixed-development-only-three-model-v2",
        "learningCurveBudgets": list(BUDGETS),
    }
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "cohort.json"
    if manifest.exists():
        frozen = read_sealed(manifest)
        if frozen["config"] != config:
            raise ValueError("Validation configuration changed")
        validation = frozen["identities"]
    else:
        # Scan the bounded eligible pool before selecting a strictly later cohort.
        candidates = cohort(argparse.Namespace(
            db=root / "news.sqlite3", mappings=mappings, prices=prices,
            exclude_run=exclusions, model=args.model, limit=10000,
        ), originals, memories)
        cutoff = max(datetime.fromisoformat(i["packet"]["publishedAt"]) for i in dev)
        validation = [
            i for i in candidates
            if datetime.fromisoformat(i["packet"]["publishedAt"]) > cutoff
        ][:args.limit]
        _sealed(manifest, {"config": config, "identities": validation})
    split_check(dev, validation)
    if not validation:
        return {"status": "NO_LATER_ELIGIBLE_ARTICLES", "developmentArticles": len(dev)}
    train_rows = materialize_rows(dev, out / "development", prices, args.model, client)
    validation_rows = materialize_rows(
        validation, out / "validation", prices, args.model, client,
    )
    with learning_reservation("hybrid-development") as development_reservation:
        development_result = evaluate(train_rows)
    with learning_reservation("hybrid-validation") as validation_reservation:
        validation_result = evaluate(train_rows, targets=validation_rows)
    with learning_reservation("hybrid-learning-curve") as curve_reservation:
        curve_result = learning_curve(train_rows, validation_rows)
    report = {
        "computeReservationIds": [development_reservation, validation_reservation, curve_reservation],
        "status": "INDEPENDENT_HISTORICAL_HYBRID_COMPARISON",
        "developmentArticles": len(dev), "validationArticles": len(validation),
        "developmentFeatureExtraction": extraction_coverage(dev, out / "development"),
        "validationFeatureExtraction": extraction_coverage(validation, out / "validation"),
        "developmentFeatureQuality": feature_quality(train_rows, len(dev)),
        "validationFeatureQuality": feature_quality(validation_rows, len(validation)),
        "historicalResearchOnly": True, "promotionAllowed": False,
        "prospectiveAccuracy": None,
        "limitations": [
            "Historical pretrained model knowledge may leak events.",
            "Daily return windows may include pre-release movement.",
            "Only extracted targets are scored; feature coverage is reported separately.",
            "Validation outcomes never enter training in this comparison.",
        ],
        "development": development_result,
        "validation": validation_result,
        "learningCurve": curve_result,
    }
    _sealed(out / "report.json", report)
    return {**{k: v for k, v in report.items() if k not in {"development", "validation"}},
            "developmentMetrics": report["development"]["metrics"],
            "validationMetrics": report["validation"]["metrics"],
            "report": str(out / "report.json")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="gemma4:e2b")
    parser.add_argument("--limit", type=int, default=30)
    with httpx.Client(timeout=180, trust_env=False) as client:
        print(json.dumps(run(parser.parse_args(), client), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
