"""Frozen development-only, independent historical hybrid market validation."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, date, datetime, timedelta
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
from tris_market_event_intelligence.local_ai_adapter import APPROVED_OLLAMA_VERSION, approved_digest

POLICY = "frozen-completed-development-independent-historical-v3"


def published(identity: dict) -> datetime:
    value = datetime.fromisoformat(identity["packet"]["publishedAt"])
    if value.utcoffset() is None:
        raise ValueError("Timezone-aware publication required")
    return value.astimezone(UTC)


def split_check(development: list[dict], validation: list[dict]) -> None:
    for field in ("articleId", "bodySha256"):
        values = [r[field] for r in [*development, *validation]]
        if len(values) != len(set(values)):
            raise ValueError("Duplicate or overlapping article identity: " + field)
    if development and validation:
        last = max(map(published, development))
        if any(published(r) <= last for r in validation):
            raise ValueError("Validation must follow the development publication period")


def check_exposed(validation: list[dict], exposed: list[dict]) -> None:
    for field in ("articleId", "bodySha256"):
        if {r[field] for r in validation} & {r[field] for r in exposed}:
            raise ValueError("Validation overlaps a previously exposed article: " + field)


def freeze_training(rows: list[dict], cutoff: datetime) -> list[dict]:
    """Apply the existing two-calendar-day maturity rule at the FIRST holdout event."""
    return [
        row for row in rows if row["exitDay"] is not None
        and date.fromisoformat(row["exitDay"]) + timedelta(days=2) <= cutoff.date()
        and datetime.fromisoformat(row["publishedAt"]) < cutoff
    ]


def completed_development(
    source: Path, identities: list[dict], price_hash: str, model: str,
) -> tuple[dict, list[dict]]:
    """Read only completed, source-only feature artifacts; never re-infer the baseline."""
    manifest = read_sealed(source / "cohort.json")
    if (manifest["identities"] != identities or manifest["pricesSha256"] != price_hash
            or manifest["model"] != model
            or manifest["featurePolicy"] != digest({"system": SYSTEM, "fields": FIELDS})):
        raise ValueError("Completed development identity or policy mismatch")
    report = read_sealed(source / "report.json")
    if (report["status"] != "DEVELOPMENT_WALK_FORWARD_ONLY"
            or report["articles"] != len(identities) or not report["trainingPerformed"]
            or report["featureExtraction"]["failedArticles"] != 0
            or report["promotionAllowed"] is not False):
        raise ValueError("Completed development report required")
    records = []
    for identity in identities:
        key = digest(identity)
        if (source / (key + ".feature-failure.json")).exists():
            raise ValueError("Unexpected development feature failure")
        artifact = read_sealed(source / (key + ".features.json"))
        if artifact["identity"] != identity:
            raise ValueError("Development feature identity mismatch")
        provenance = artifact.get("inferenceProvenance") or []
        if not provenance or any(
            r.get("model") != model or r.get("model_digest") != approved_digest(model)
            or r.get("ollama_version") != APPROVED_OLLAMA_VERSION
            or not r.get("request_id") for r in provenance
        ):
            raise ValueError("Development feature inference identity unverified")
        records.append(artifact)
    if sum(len(r["features"]) for r in records) != report["featureRows"]:
        raise ValueError("Development feature count differs from completed report")
    # The development evaluation must reference only these exact sealed features.
    feature_hashes = {r["recordSha256"] for r in records}
    if any(r["forecastSha256"] not in feature_hashes for r in report["predictions"]):
        raise ValueError("Development prediction feature provenance mismatch")
    return report, records


def copy_development(records: list[dict], destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for record in records:
        path = destination / (digest(record["identity"]) + ".features.json")
        if (destination / (digest(record["identity"]) + ".feature-failure.json")).exists():
            raise ValueError("Conflicting development checkpoint")
        _sealed(path, {k: v for k, v in record.items() if k != "recordSha256"})


def selection_coverage(identities: list[dict], rows: list[dict]) -> dict:
    offered = {
        (i["articleId"], x["market"], x["symbol"])
        for i in identities for x in i["packet"]["instruments"]
    }
    selected = {(r["articleId"], r["market"], r["symbol"]) for r in rows}
    if not selected <= offered:
        raise ValueError("Extracted target outside frozen candidate universe")
    return {
        "candidateArticleInstrumentPairs": len(offered),
        "selectedPairs": len(selected), "unselectedPairs": len(offered - selected),
        "articlesWithSelectedTargets": len({k[0] for k in selected}),
        "articlesWithoutSelectedTargets": len(identities) - len({k[0] for k in selected}),
        "selectionRate": len(selected) / len(offered) if offered else None,
        "accuracyConditionalOnSelectedAndScoredTargets": True,
    }


def summary(report: dict, out: Path) -> dict:
    return {
        **{k: v for k, v in report.items() if k not in {"development", "validation"}},
        "developmentMetrics": report["development"]["metrics"],
        "validationMetrics": report["validation"]["metrics"],
        "report": str(out / "report.json"),
    }


def run(args: argparse.Namespace, client: httpx.Client) -> dict:
    if not 1 <= args.limit <= 100:
        raise ValueError("Validation limit must be 1..100")
    root = args.data_dir.resolve()
    prior = root / "autonomous-market-experience-v1"
    development = root / "autonomous-market-experience-v2"
    campaign = root / "market-research-campaign-v1" / "validation"
    integration = root / "tris-local-ai-compute-validation-v1"
    completed = root / "hybrid-compute-lease-validation-v1"
    forecasts = root / "fresh-market-forecast-v1"
    experiences = root / "fresh-forecast-learning-v1"
    mapping = root / "semantic-market-resolution-v2"
    prices = mapping / "expanded-adjusted-daily.csv"
    mappings = mapping / "reviewed-alias-mappings.csv"
    exclusions = list(dict.fromkeys([
        prior, development, campaign, integration,
        *(p.resolve() for p in getattr(args, "exclude_run", [])),
    ]))
    out = args.output_dir.resolve()
    protected = (*exclusions, campaign.parent, completed, forecasts, experiences, mapping)
    if args.output_dir.is_symlink() or out == root or any(
        out.is_relative_to(p) or p.is_relative_to(out) for p in protected
    ):
        raise ValueError("Separate research output required")
    price_hash = hashlib.sha256(prices.read_bytes()).hexdigest()
    plan = read_sealed(development / "cohort.json")
    if plan["config"]["pricesSha256"] != price_hash:
        raise ValueError("Frozen price source mismatch")
    dev = plan["identities"]
    split_check(dev, [])
    dev_report, records = completed_development(completed, dev, price_hash, args.model)
    excluded_plans = [read_sealed(p / "cohort.json") for p in exclusions]
    originals = load_forecasts(forecasts)
    memories = load_experiences(experiences)
    exposed = [
        *(i for plan in excluded_plans for i in plan["identities"]),
        *(r["identity"] for r in originals),
        *(r["outcome"] for r in memories),
    ]
    config = {
        "model": args.model, "limit": args.limit, "pricesSha256": price_hash,
        "mappingsSha256": hashlib.sha256(mappings.read_bytes()).hexdigest(),
        "featurePolicy": digest({"system": SYSTEM, "fields": FIELDS}),
        "developmentDigest": digest(dev),
        "developmentReportSha256": dev_report["recordSha256"],
        "developmentFeatureDigest": digest([r["recordSha256"] for r in records]),
        "exclusions": [
            {"path": str(p.relative_to(root)) if p.is_relative_to(root) else str(p),
             "sha256": item["recordSha256"], "articles": len(item["identities"])}
            for p, item in zip(exclusions, excluded_plans, strict=True)
        ],
        "originalDigest": digest(originals), "seedDigest": digest(memories),
        "evaluationPolicy": POLICY, "learningCurveBudgets": list(BUDGETS),
    }
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "cohort.json"
    if manifest.exists():
        frozen = read_sealed(manifest)
        if frozen["config"] != config:
            raise ValueError("Validation configuration changed; use a new output directory")
        validation = frozen["identities"]
    else:
        cutoff = max(map(published, dev))
        validation = cohort(argparse.Namespace(
            db=root / "news.sqlite3", mappings=mappings, prices=prices,
            exclude_run=exclusions, model=args.model, limit=args.limit,
            published_after=cutoff,
        ), originals, memories)
        split_check(dev, validation)
        check_exposed(validation, exposed)
        frozen = _sealed(manifest, {"config": config, "identities": validation})
    split_check(dev, validation)
    check_exposed(validation, exposed)
    preflight = {
        "developmentArticles": len(dev), "requestedValidationArticles": args.limit,
        "validationArticles": len(validation),
        "developmentLastPublication": max(map(published, dev)).isoformat(),
        "validationFirstPublication": min(map(published, validation)).isoformat()
        if validation else None,
        "validationLastPublication": max(map(published, validation)).isoformat()
        if validation else None,
        "validationCandidatePairs": sum(len(i["packet"]["instruments"]) for i in validation),
        "cohortSha256": frozen["recordSha256"], "exclusions": config["exclusions"],
        "promotionAllowed": False,
    }
    print(json.dumps({"event": "INDEPENDENT_COHORT_FROZEN", **preflight}), flush=True)
    if not validation or getattr(args, "preflight", False):
        return {**preflight, "status": "PREFLIGHT_ONLY" if validation
                else "NO_LATER_ELIGIBLE_ARTICLES"}
    if (out / "report.json").exists():
        report = read_sealed(out / "report.json")
        if report["cohortSha256"] != frozen["recordSha256"]:
            raise ValueError("Independent report cohort mismatch")
        return summary(report, out)
    # Copy only the exact, verified checkpoints. Never write in the source directory.
    copy_development(records, out / "development")
    train_rows = materialize_rows(dev, out / "development", prices, args.model, client)
    cutoff = min(map(published, validation))
    fixed = freeze_training(train_rows, cutoff)
    validation_rows = materialize_rows(validation, out / "validation", prices, args.model, client)
    reservations = []
    if fixed and validation_rows:
        with learning_reservation("hybrid-validation") as reservation:
            validation_result = evaluate(fixed, targets=validation_rows)
        reservations.append(reservation)
        with learning_reservation("hybrid-learning-curve") as reservation:
            curve_result = learning_curve(fixed, validation_rows)
        reservations.append(reservation)
    else:
        validation_result = evaluate([], targets=validation_rows)
        curve_result = learning_curve([], validation_rows)
    scored = [r for r in validation_result["predictions"] if r["probabilities"] is not None]
    report = {
        **preflight, "computeReservationIds": reservations,
        "status": "INDEPENDENT_HISTORICAL_HYBRID_COMPARISON" if scored
        else "NO_SCORED_VALIDATION",
        "trainingPerformed": bool(scored),
        "trainingCutoff": cutoff.isoformat(),
        "fixedMaturedRows": len(fixed), "fixedMaturedArticles": len({r["articleId"] for r in fixed}),
        "developmentReportSha256": dev_report["recordSha256"],
        "developmentFeatureExtraction": extraction_coverage(dev, out / "development"),
        "validationFeatureExtraction": extraction_coverage(validation, out / "validation"),
        "developmentFeatureQuality": feature_quality(train_rows, len(dev)),
        "validationFeatureQuality": feature_quality(validation_rows, len(validation)),
        "validationSelectionCoverage": selection_coverage(validation, validation_rows),
        "historicalResearchOnly": True, "prospectiveAccuracy": None,
        "limitations": [
            "Historical pretrained model knowledge may leak events.",
            "Daily return windows may include pre-release movement.",
            "Calendar availability selects the historically evaluable universe.",
            "Only extracted and scored targets contribute to accuracy; coverage is separate.",
            "Exclusions cover listed runs and seed artifacts, not all possible model exposure.",
            "Development labels are frozen at the first holdout publication; no holdout labels train.",
            "Learning curves are descriptive, not a model selection or promotion decision.",
        ],
        "development": {"metrics": dev_report["metrics"], "predictions": dev_report["predictions"]},
        "validation": validation_result, "learningCurve": curve_result,
    }
    _sealed(out / "report.json", report)
    return summary(report, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="gemma4:e2b")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--exclude-run", type=Path, action="append", default=[])
    parser.add_argument("--preflight", action="store_true")
    with httpx.Client(timeout=180, trust_env=False) as client:
        print(json.dumps(run(parser.parse_args(), client), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
