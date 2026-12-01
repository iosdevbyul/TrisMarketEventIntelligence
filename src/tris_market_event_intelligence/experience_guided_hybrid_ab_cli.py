"""Matched, retrospective A/B test of a sealed experience-derived extraction checklist."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import httpx

from tris_market_event_intelligence.autonomous_market_experience_cli import cohort, read_sealed
from tris_market_event_intelligence.compute_coordination import learning_reservation
from tris_market_event_intelligence.experience_memory import digest
from tris_market_event_intelligence.fresh_forecast_learning_cli import load_forecasts
from tris_market_event_intelligence.fresh_market_forecast_cli import BASE
from tris_market_event_intelligence.historical_experience_abc_v2_cli import (
    _sealed,
    load_experiences,
)
from tris_market_event_intelligence.hybrid_direction_model import FIELDS, LABELS
from tris_market_event_intelligence.hybrid_feature_failure_learning_cli import (
    candidate_guidance,
    learn_policy,
)
from tris_market_event_intelligence.hybrid_market_research_cli import (
    MODELS,
    SYSTEM,
    FeatureValidationError,
    evaluate,
    extract,
    extraction_coverage,
    materialize_rows,
)
from tris_market_event_intelligence.hybrid_model_comparison import feature_quality
from tris_market_event_intelligence.independent_hybrid_validation_cli import (
    check_exposed,
    completed_development,
    copy_development,
    freeze_training,
    published,
    selection_coverage,
    split_check,
)
from tris_market_event_intelligence.local_ai_adapter import (
    APPROVED_OLLAMA_VERSION,
    approved_digest,
    capture_inference,
)
from tris_market_event_intelligence.market_outcome_validation_cli import _mappings
from tris_market_event_intelligence.market_price_recovery_cli import _observations
from tris_market_event_intelligence.prediction_failure_analysis_cli import _matrix

POLICY = "experience-guided-matched-hybrid-ab-v2"
PRIMARY = "1d:actualDirection:LOGISTIC_REGRESSION"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluation_snapshot(path: Path, mappings: Path) -> str:
    """Admit a separate, self-contained recent quote snapshot; never stitch prices."""
    manifest_path = path.with_name(path.name + ".manifest.json")
    if path.is_symlink() or manifest_path.is_symlink():
        raise ValueError("Non-symlink evaluation snapshot required")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("schemaVersion") != "market_price_collection_v1"
            or manifest.get("provider") != "Yahoo Finance via yfinance"
            or manifest.get("adjustment") != "yfinance history(auto_adjust=True) Close"
            or manifest.get("pointInTimeArchive") is not False
            or manifest.get("includesResearchUniverse") is not True
            or manifest.get("outputSha256") != sha(path)
            or manifest.get("mappingsSha256") != sha(mappings)):
        raise ValueError("Evaluation price manifest or source mismatch")
    start = date.fromisoformat(manifest["periodStartInclusive"])
    end = date.fromisoformat(manifest["periodEndExclusive"])
    retrieved = datetime.fromisoformat(manifest["retrievedAt"])
    if (retrieved.utcoffset() is None or not start < end
            or end > retrieved.astimezone(UTC).date() or end > datetime.now(UTC).date()):
        raise ValueError("Invalid completed-date evaluation interval")
    expected = {s for item in _mappings(mappings).values()
                for s in (item["symbol"], item["benchmark"])}
    expected.update(s for _, symbol, benchmark, _ in BASE.values() for s in (symbol, benchmark))
    observed = _observations(path)
    if (set(manifest["requestedSymbols"]) != expected
            or set(observed) | set(manifest["missingSymbols"]) != expected
            or set(observed) & set(manifest["missingSymbols"])
            or sum(len(rows) for rows in observed.values()) != manifest["priceRows"]
            or not observed):
        raise ValueError("Evaluation price coverage manifest mismatch")
    if any(not start <= date.fromisoformat(r["date"]) < end
           or r["source"] != "Yahoo Finance via yfinance; daily auto_adjust=True"
           for rows in observed.values() for r in rows):
        raise ValueError("Evaluation price row outside declared source or interval")
    return sha(manifest_path)


def load_policy(review_dir: Path, prior: Path, model: str) -> tuple[dict, dict, dict]:
    plan = read_sealed(prior / "cohort.json")
    prior_report = read_sealed(prior / "report.json")
    review_plan = read_sealed(review_dir / "cohort.json")
    review = read_sealed(review_dir / "report.json")
    policy = read_sealed(review_dir / "candidate-policy.json")
    if (prior_report["cohortSha256"] != plan["recordSha256"]
            or prior_report["status"] != "INDEPENDENT_HISTORICAL_HYBRID_COMPARISON"
            or review_plan["sourceCohortSha256"] != plan["recordSha256"]
            or review_plan["sourceReportSha256"] != prior_report["recordSha256"]
            or review_plan["identities"] != plan["identities"]
            or review_plan["model"] != model or plan["config"]["model"] != model
            or review["sourceReportSha256"] != prior_report["recordSha256"]
            or review["status"] != "REVIEW_COMPLETE"
            or review["candidatePolicySha256"] != policy["recordSha256"]
            or review["promotionAllowed"] is not False
            or policy["status"] != "CANDIDATE_ONLY"):
        raise ValueError("Completed, linked review and research candidate required")
    cases = review["cases"]
    expected = {(i["articleId"], i["bodySha256"], i["packet"]["publishedAt"])
                for i in plan["identities"]}
    actual = {(c["articleId"], c["bodySha256"], c["publishedAt"]) for c in cases}
    if actual != expected or len(cases) != len(expected) or any(
        c["status"] != "REVIEWED" for c in cases
    ):
        raise ValueError("Review coverage mismatch")
    rebuilt = learn_policy(cases, prior_report["recordSha256"], plan["recordSha256"])
    if {k: v for k, v in policy.items() if k != "recordSha256"} != rebuilt:
        raise ValueError("Candidate policy differs from sealed experience")
    return policy, review, plan


def policy_cutoff(policy: dict) -> datetime:
    cutoff = datetime.fromisoformat(policy["latestSourcePublication"])
    if cutoff.utcoffset() is None:
        raise ValueError("Timezone-aware policy cutoff required")
    exit_day = policy["latestObservedExitDay"]
    if exit_day:
        cutoff = max(cutoff, datetime.combine(
            date.fromisoformat(exit_day) + timedelta(days=2), time.min, tzinfo=UTC,
        ))
    return cutoff.astimezone(UTC)


def verify_provenance(record: dict, model: str) -> None:
    provenance = record.get("inferenceProvenance") or []
    if not provenance or any(
        r.get("model") != model or r.get("model_digest") != approved_digest(model)
        or r.get("ollama_version") != APPROVED_OLLAMA_VERSION
        or not r.get("request_id") for r in provenance
    ):
        raise ValueError("Unverified extraction model provenance")


def seal_arm(
    client: httpx.Client, model: str, identities: list[dict], out: Path,
    policy: dict, cohort_sha: str, arm: str,
) -> None:
    if arm not in {"A", "B"}:
        raise ValueError("Unknown arm")
    out.mkdir(parents=True, exist_ok=True)
    for identity in identities:
        key = digest(identity)
        # Both arms receive exactly the original source packet. Only the static system
        # checklist differs; neither receives the other arm or historical outcomes.
        candidate = candidate_guidance(policy, identity)
        guidance = candidate if arm == "B" else ""
        binding = digest([cohort_sha, arm, guidance, key, model])
        path = out / (key + ".features.json")
        failed = out / (key + ".feature-failure.json")
        if path.exists() or failed.exists():
            if path.exists() and failed.exists():
                raise ValueError("Conflicting arm checkpoint")
            record = read_sealed(path if path.exists() else failed)
            if (record["identity"] != identity or record["experimentBinding"] != binding
                    or record["arm"] != arm or record["candidatePolicySha256"] != policy["recordSha256"]):
                raise ValueError("Arm checkpoint binding mismatch")
            verify_provenance(record, model)
        else:
            common = {
                "identity": identity, "experimentBinding": binding, "arm": arm,
                "candidatePolicySha256": policy["recordSha256"],
                "repairPolicy": "keyed-instrument-v1",
            }
            with capture_inference("experience-guided-ab", [binding, model]) as provenance:
                try:
                    features = extract(client, model, identity["packet"], guidance=guidance)
                    error = None
                except FeatureValidationError as exc:
                    features, error = [], str(exc).split(":")[0]
            common.update(inferenceProvenance=provenance, generatedAt=datetime.now(UTC).isoformat())
            verify_provenance(common, model)
            if error:
                record = _sealed(failed, {**common, "status": "FEATURE_VALIDATION_FAILED",
                                          "errorCode": error})
            else:
                record = _sealed(path, {**common, "features": features})
        print(json.dumps({"event": "ARM_FEATURE_FAILED" if "errorCode" in record else "ARM_FEATURE_READY",
                          "arm": arm, "articleId": identity["articleId"],
                          "error": record.get("errorCode")}), flush=True)


def pair_key(row: dict) -> tuple:
    return row["articleId"], row["market"], row["symbol"]


def index_predictions(rows: list[dict]) -> dict:
    result = {}
    for row in rows:
        key = (*pair_key(row), row["horizonSessions"], row["label"], row["model"])
        if key in result:
            raise ValueError("Duplicate A/B prediction")
        result[key] = row
    return result


def matched_metrics(rows: list[dict], label: str) -> dict:
    result = _matrix(rows, actual_key=label)
    n = len(rows)
    return {
        "count": n, "correct": result["correct"], "accuracy": result["accuracy"],
        "balancedAccuracy": result["balancedAccuracyPresentClasses"],
        "brier": sum(sum((r["probabilities"][d] - (r[label] == d)) ** 2 for d in LABELS)
                     for r in rows) / n if n else None,
        "logLoss": -sum(math.log(max(r["probabilities"][r[label]], 1e-15))
                        for r in rows) / n if n else None,
        "confusionMatrix": result["matrixActualRowsPredictedColumns"],
        "perClass": result["perClass"], "alwaysBaselines": result["alwaysBaselines"],
    }


def compare(identities: list[dict], a: list[dict], b: list[dict]) -> dict:
    offered = {(i["articleId"], x["market"], x["symbol"])
               for i in identities for x in i["packet"]["instruments"]}
    left, right = index_predictions(a), index_predictions(b)
    if any(k[:3] not in offered for k in [*left, *right]):
        raise ValueError("Prediction outside frozen universe")
    for key in left.keys() & right.keys():
        x, y = left[key], right[key]
        if any(x[f] != y[f] for f in (
            "bodySha256", "publishedAt", "entryDay", "exitDay", "stockReturn",
            "benchmarkReturn", "excessReturn", "actualDirection", "relativeActualDirection",
            "pricesSha256", "trainingRows", "trainingArticles", "mappingKind",
        )):
            raise ValueError("A/B outcome or training population mismatch")
        if (x["probabilities"] is None) != (y["probabilities"] is None):
            raise ValueError("A/B eligibility mismatch")
        if (x["model"] == "TRAINING_PRIOR" or all(x[f] == y[f] for f in FIELDS)) and (
            x["probabilities"] != y["probabilities"] or x["prediction"] != y["prediction"]
        ):
            raise ValueError("Identical input or prior produced different predictions")
    comparisons = {}
    for horizon in (1, 5):
        for label in ("actualDirection", "relativeActualDirection"):
            for model in MODELS:
                suffix = (horizon, label, model)
                aa = {k for k, r in left.items() if k[3:] == suffix and r["probabilities"] is not None}
                bb = {k for k, r in right.items() if k[3:] == suffix and r["probabilities"] is not None}
                common = sorted(aa & bb)
                x, y = [left[k] for k in common], [right[k] for k in common]
                ma, mb = matched_metrics(x, label), matched_metrics(y, label)
                wins = sum(p["prediction"] != p[label] and q["prediction"] == q[label]
                           for p, q in zip(x, y, strict=True))
                losses = sum(p["prediction"] == p[label] and q["prediction"] != q[label]
                             for p, q in zip(x, y, strict=True))
                ca = sum(left[k]["prediction"] == left[k][label] for k in aa)
                cb = sum(right[k]["prediction"] == right[k][label] for k in bb)
                comparisons[f"{horizon}d:{label}:{model}"] = {
                    "matchedCount": len(common), "matchedArticles": len({k[0] for k in common}),
                    "aOnlyScored": len(aa - bb), "bOnlyScored": len(bb - aa),
                    "aScored": len(aa), "bScored": len(bb), "candidatePairs": len(offered),
                    "aNotScored": len(offered) - len(aa), "bNotScored": len(offered) - len(bb),
                    "aAllCandidateCorrectYield": ca / len(offered) if offered else None,
                    "bAllCandidateCorrectYield": cb / len(offered) if offered else None,
                    "A": ma, "B": mb, "bCorrectedAErrors": wins, "bLostACorrect": losses,
                    "accuracyDelta": (mb["correct"] - ma["correct"]) / len(common) if common else None,
                }
    return comparisons


def feature_changes(a: list[dict], b: list[dict]) -> dict:
    def unique(rows):
        result = {}
        for r in rows:
            key = pair_key(r)
            value = {f: r[f] for f in FIELDS}
            if key in result and result[key] != value:
                raise ValueError("Conflicting instrument features")
            result[key] = value
        return result

    left, right = unique(a), unique(b)
    common = left.keys() & right.keys()
    counts = Counter(f for k in common for f in FIELDS if left[k][f] != right[k][f])
    return {
        "commonPairs": len(common), "aOnlyPairs": len(left.keys() - right.keys()),
        "bOnlyPairs": len(right.keys() - left.keys()),
        "changedCommonPairs": sum(left[k] != right[k] for k in common),
        "changedFields": dict(counts),
    }


def summary(report: dict) -> dict:
    return {k: v for k, v in report.items() if k != "arms"}


def run(args: argparse.Namespace, client: httpx.Client) -> dict:
    if not 1 <= args.limit <= 100:
        raise ValueError("Limit must be 1..100")
    root, out = args.data_dir.resolve(), args.output_dir.resolve()
    prior = root / "independent-hybrid-validation-v1"
    review_dir = args.review_run.resolve()
    development = root / "autonomous-market-experience-v2"
    completed = root / "hybrid-compute-lease-validation-v1"
    mapping = root / "semantic-market-resolution-v2"
    prices, mappings = mapping / "expanded-adjusted-daily.csv", mapping / "reviewed-alias-mappings.csv"
    forecasts, experiences = root / "fresh-market-forecast-v1", root / "fresh-forecast-learning-v1"
    policy, review, old_plan = load_policy(review_dir, prior, args.model)
    # Reuse every exclusion actually pinned by the previous independent test, not
    # just a hardcoded subset. Never include reviewed articles in the training pool.
    exclusions = list(dict.fromkeys([
        *((root / item["path"]).resolve() for item in old_plan["config"]["exclusions"]),
        prior, review_dir, *(p.resolve() for p in args.exclude_run),
    ]))
    evaluation_prices = args.evaluation_prices.resolve() if args.evaluation_prices else prices
    protected = [*exclusions, completed, mapping, forecasts, experiences,
                 evaluation_prices, evaluation_prices.with_name(evaluation_prices.name + ".manifest.json")]
    if args.output_dir.is_symlink() or out == root or any(
        out.is_relative_to(p) or p.is_relative_to(out) for p in protected
    ):
        raise ValueError("Separate research output required")
    price_hash = sha(prices)
    if price_hash != old_plan["config"]["pricesSha256"] or sha(mappings) != old_plan["config"]["mappingsSha256"]:
        raise ValueError("Price or mapping snapshot changed; separate data extension protocol required")
    eval_manifest_sha = evaluation_snapshot(evaluation_prices, mappings) if args.evaluation_prices else None
    eval_price_hash = sha(evaluation_prices)
    dev = read_sealed(development / "cohort.json")["identities"]
    dev_report, records = completed_development(completed, dev, price_hash, args.model)
    if dev_report["recordSha256"] != old_plan["config"]["developmentReportSha256"]:
        raise ValueError("Development baseline changed")
    old_exclusions = {str((root / item["path"]).resolve()): item["sha256"]
                      for item in old_plan["config"]["exclusions"]}
    plans = [read_sealed(p / "cohort.json") for p in exclusions]
    for p, plan in zip(exclusions, plans, strict=True):
        if str(p) in old_exclusions and plan["recordSha256"] != old_exclusions[str(p)]:
            raise ValueError("Prior exclusion manifest changed")
    originals, memories = load_forecasts(forecasts), load_experiences(experiences)
    if (digest(originals) != old_plan["config"]["originalDigest"]
            or digest(memories) != old_plan["config"]["seedDigest"]):
        raise ValueError("Prior exposure snapshots changed")
    exposed = [*(i for p in plans for i in p["identities"]),
               *(r["identity"] for r in originals), *(r["outcome"] for r in memories)]
    cutoff = max(policy_cutoff(policy), max(map(published, dev)))
    config = {
        "evaluationPolicy": POLICY, "primaryComparison": PRIMARY, "model": args.model,
        "modelDigest": approved_digest(args.model), "ollamaVersion": APPROVED_OLLAMA_VERSION,
        "limit": args.limit, "pricesSha256": eval_price_hash, "mappingsSha256": sha(mappings),
        "developmentPricesSha256": price_hash, "evaluationPriceManifestSha256": eval_manifest_sha,
        "candidatePolicySha256": policy["recordSha256"], "reviewReportSha256": review["recordSha256"],
        "developmentReportSha256": dev_report["recordSha256"],
        "developmentFeatureDigest": digest([r["recordSha256"] for r in records]),
        "featurePolicy": digest({"system": SYSTEM, "fields": FIELDS}),
        "publishedAfter": cutoff.isoformat(),
        "exclusions": [{"path": str(p), "sha256": plan["recordSha256"]}
                       for p, plan in zip(exclusions, plans, strict=True)],
        "originalDigest": digest(originals), "seedDigest": digest(memories),
    }
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "cohort.json"
    if manifest_path.exists():
        manifest = read_sealed(manifest_path)
        if manifest["config"] != config:
            raise ValueError("Experiment inputs changed; use a new output")
        targets = manifest["identities"]
    else:
        diagnostics = {}
        targets = cohort(argparse.Namespace(
            db=root / "news.sqlite3", mappings=mappings, prices=evaluation_prices, exclude_run=exclusions,
            model=args.model, limit=args.limit, published_after=cutoff,
            scan_all_articles=True, coverage_diagnostics=diagnostics,
        ), originals, memories)
        split_check(dev, targets)
        check_exposed(targets, exposed)
        for identity in targets:
            candidate_guidance(policy, identity)
            if published(identity) <= cutoff:
                raise ValueError("Candidate publication cutoff violation")
        manifest = _sealed(manifest_path, {"config": config, "identities": targets,
                                           "selectionDiagnostics": diagnostics})
    split_check(dev, targets)
    check_exposed(targets, exposed)
    for identity in targets:
        candidate_guidance(policy, identity)
        if published(identity) <= cutoff:
            raise ValueError("Candidate publication cutoff violation")
    preflight = {
        "articles": len(targets), "requestedArticles": args.limit,
        "candidatePairs": sum(len(i["packet"]["instruments"]) for i in targets),
        "publishedAfter": cutoff.isoformat(), "candidatePolicySha256": policy["recordSha256"],
        "guidance": [c["guidance"] for c in policy["candidates"]],
        "cohortSha256": manifest["recordSha256"], "primaryComparison": PRIMARY,
        "historicalResearchOnly": True, "promotionAllowed": False,
        "developmentPricesSha256": price_hash, "evaluationPricesSha256": eval_price_hash,
        "evaluationPriceManifestSha256": eval_manifest_sha,
        "selectionDiagnostics": manifest["selectionDiagnostics"],
    }
    print(json.dumps({"event": "AB_COHORT_FROZEN", **preflight}, ensure_ascii=False), flush=True)
    if not targets or args.preflight:
        return {**preflight, "status": "PREFLIGHT_ONLY" if targets else "NO_LATER_ELIGIBLE_ARTICLES"}
    if (out / "report.json").exists():
        report = read_sealed(out / "report.json")
        if report["cohortSha256"] != manifest["recordSha256"]:
            raise ValueError("AB report identity mismatch")
        return summary(report)
    copy_development(records, out / "development")
    train = materialize_rows(dev, out / "development", prices, args.model, client)
    fixed = freeze_training(train, min(map(published, targets)))
    # Seal both source-only arms before attaching their outcomes.
    for arm in ("A", "B"):
        seal_arm(client, args.model, targets, out / arm, policy, manifest["recordSha256"], arm)
    if sha(prices) != price_hash or sha(evaluation_prices) != eval_price_hash:
        raise ValueError("Price source changed during extraction")
    rows = {arm: materialize_rows(targets, out / arm, evaluation_prices, args.model, client)
            for arm in ("A", "B")}
    if any(r["pricesSha256"] != eval_price_hash for arm_rows in rows.values() for r in arm_rows):
        raise ValueError("Evaluation rows do not match frozen price snapshot")
    evaluations = {}
    reservations = []
    for arm in ("A", "B"):
        if fixed and rows[arm]:
            with learning_reservation("experience-guided-ab-" + arm) as reservation:
                evaluations[arm] = evaluate(fixed, targets=rows[arm])
            reservations.append(reservation)
        else:
            evaluations[arm] = evaluate([], targets=rows[arm])
    matched = compare(targets, evaluations["A"]["predictions"], evaluations["B"]["predictions"])
    coverage = {arm: extraction_coverage(targets, out / arm) for arm in ("A", "B")}
    report = _sealed(out / "report.json", {
        **preflight, "status": "HISTORICAL_AB_COMPARISON" if matched[PRIMARY]["matchedCount"]
        else "NO_MATCHED_PRIMARY_PREDICTIONS",
        "trainingCutoff": min(map(published, targets)).isoformat(),
        "fixedMaturedRows": len(fixed), "fixedMaturedArticles": len({r["articleId"] for r in fixed}),
        "fixedTrainingDigest": digest(fixed), "computeReservationIds": reservations,
        "featureExtraction": coverage,
        "selectionCoverage": {arm: selection_coverage(targets, rows[arm]) for arm in ("A", "B")},
        "featureQuality": {arm: feature_quality(rows[arm], len(targets)) for arm in ("A", "B")},
        "featureChanges": feature_changes(rows["A"], rows["B"]),
        "matchedComparisons": matched, "arms": evaluations,
        "prospectiveAccuracy": None, "independentlyVerified": False,
        "limitations": [
            "Retrospective article and price availability, not real-time forecasting.",
            "Only common scored targets support paired comparison; all-candidate correct yield is not accuracy.",
            "Models share frozen training data; guidance may alter any extracted field or selected target.",
            "Small correlated sample, descriptive results only, no automatic promotion.",
            "Daily windows can contain unrelated and pre-release movements; causal attribution not established.",
        ],
    })
    return summary(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--review-run", type=Path, required=True)
    parser.add_argument("--evaluation-prices", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="gemma4:e2b")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--exclude-run", type=Path, action="append", default=[])
    parser.add_argument("--preflight", action="store_true")
    with httpx.Client(timeout=180, trust_env=False) as client:
        print(json.dumps(run(parser.parse_args(), client), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
