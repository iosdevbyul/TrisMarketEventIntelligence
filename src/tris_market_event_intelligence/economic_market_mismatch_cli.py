"""P1-1: diagnose actual economic-feature versus market-direction mismatches."""
from __future__ import annotations

import argparse
import fcntl
import json
from collections import Counter, defaultdict
from pathlib import Path

import httpx

from tris_market_event_intelligence import autonomous_continuous_learning_cli as engine
from tris_market_event_intelligence.autonomous_runtime_validation import snapshot
from tris_market_event_intelligence.experience_memory import digest
from tris_market_event_intelligence.hybrid_direction_model import FIELDS, LABELS
from tris_market_event_intelligence.hybrid_feature_failure_learning_cli import review_case
from tris_market_event_intelligence.market_feedback_report_cli import inspect
from tris_market_event_intelligence.prospective_channel_validation_cli import seal_baseline

SCOPE = "P1-1"
POLICY = "economic-market-mismatch-v1"


def support(rows: list[dict]) -> dict:
    return {
        "pairs": len(rows),
        "articles": len({r["articleId"] for r in rows}),
        "priceWindows": len({(r["market"], r["symbol"], r["entryDay"], r["exitDay"])
                             for r in rows}),
    }


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    result = {
        **support(rows),
        "actualCounts": {label: sum(r["actualDirection"] == label for r in rows)
                         for label in LABELS},
    }
    for arm in ("a", "b"):
        correct = sum(r[arm + "Prediction"] == r["actualDirection"] for r in rows)
        matrix = {actual: {pred: 0 for pred in LABELS} for actual in LABELS}
        for row in rows:
            matrix[row["actualDirection"]][row[arm + "Prediction"]] += 1
        result[arm] = {"correct": correct, "wrong": n - correct,
                       "accuracy": correct / n if n else None, "confusion": matrix}
    result["corrected"] = sum(not r["aCorrect"] and r["bCorrect"] for r in rows)
    result["regressed"] = sum(r["aCorrect"] and not r["bCorrect"] for r in rows)
    return result


def diagnosis(feedback: dict) -> dict:
    horizons = {}
    for horizon in ("1", "5"):
        group = feedback["horizons"][horizon]
        rows = group["cases"]
        dimensions = {
            **{field: lambda r, name=field: r["AFeatures"][name] for field in FIELDS},
            "market": lambda r: r["market"],
            "mappingKind": lambda r: r["mappingKind"],
            "predictedDirection": lambda r: r["aPrediction"],
            "actualDirection": lambda r: r["actualDirection"],
            "channelTransition": lambda r: r["fromChannel"] + "->" + r["toChannel"],
        }
        breakdown = {}
        for name, key in dimensions.items():
            buckets = defaultdict(list)
            for row in rows:
                buckets[key(row)].append(row)
            breakdown[name] = {value: summarize(items) for value, items in sorted(buckets.items())}
        horizons[horizon] = {
            **summarize(rows),
            "unscoredPairs": group["unscoredPairs"],
            "unknownFeatures": {
                field: {"count": sum(r["AFeatures"][field] == "UNKNOWN" for r in rows),
                        "rate": sum(r["AFeatures"][field] == "UNKNOWN" for r in rows) / len(rows)
                        if rows else None}
                for field, values in FIELDS.items() if "UNKNOWN" in values
            },
            "breakdown": breakdown,
        }
    return {
        "scope": SCOPE, "policy": POLICY, "horizons": horizons,
        "primary": "H1 absolute logistic A/B; H5 separate",
        "pressureMeaning": "Descriptive economic pressure versus observed direction; not causality",
        "targetCoverage": "Selected scored pairs only; omitted candidates are not forecast errors",
        "improvementEstablished": False, "promotionAllowed": False,
    }


def select_cases(cases: list[dict], limit: int) -> list[dict]:
    """Interleave article-level error cases and all-correct controls, without cherry-picking."""
    failed, controls = [], []
    for case in sorted(cases, key=lambda c: (
        c["identity"]["packet"]["publishedAt"], c["identity"]["articleId"], c["forecastSha256"],
    )):
        primary = [o for o in case["observations"] if o["horizon"] == 1]
        observations = primary or case["observations"]
        (failed if any(not o["correct"] for o in observations) else controls).append(case)
    selected = []
    for i in range(max(len(failed), len(controls))):
        for bucket in (failed, controls):
            if i < len(bucket) and len(selected) < limit:
                selected.append(bucket[i])
    return selected


def bind_cases(root: Path, feedback: dict, inventory: dict) -> list[dict]:
    """Use inventory paths, not the display-only cohort basename in the feedback report."""
    if inventory["issues"]:
        raise ValueError("Invalid research inventory")
    runs = {sha: root / meta["run"] for sha, meta in inventory["forecasts"].items()}
    reported = {c["forecastSha256"]: c["run"] for c in feedback["cohorts"]}
    if (len(reported) != len(feedback["cohorts"]) or set(reported) != set(runs)
            or any(runs[sha].name != name for sha, name in reported.items())):
        raise ValueError("Feedback cohort inventory mismatch")
    grouped = defaultdict(list)
    for horizon in ("1", "5"):
        for row in feedback["horizons"][horizon]["cases"]:
            grouped[(row["forecastSha256"], row["articleId"])].append((int(horizon), row))
    result = []
    for (sha, article_id), observations in sorted(grouped.items()):
        run = runs[sha]
        plan, forecast = engine.verify_run(run)
        if forecast["recordSha256"] != sha:
            raise ValueError("Forecast changed after feedback inspection")
        identity = next(i for i in plan["identities"] if i["articleId"] == article_id)
        article = next(a for a in forecast["articles"] if a["articleId"] == article_id)
        original = engine.read(run / (digest(identity) + ".channel-features.json"))
        if (original["recordSha256"] != article["featureRecordSha256"]
                or original["identity"] != identity):
            raise ValueError("Original economic feature binding mismatch")
        features = original["baseline"]
        options = {f["instrument"]["id"]: f for f in features}
        candidates = {i["id"]: i for i in identity["packet"]["instruments"]}
        evidence = {p["text"] for p in identity["packet"]["sourcePassages"]}
        if len(options) != len(features) or any(
            candidates.get(key) != f["instrument"] or f["evidenceQuote"] not in evidence
            or any(f[k] not in FIELDS[k] for k in FIELDS)
            for key, f in options.items()
        ):
            raise ValueError("Invalid original economic evidence")
        bound = []
        for horizon, row in observations:
            matches = [f for f in features if f["instrument"]["symbol"] == row["symbol"]
                       and f["instrument"]["market"] == row["market"]]
            if (len(matches) != 1 or row["bodySha256"] != identity["bodySha256"]
                    or any(matches[0][k] != row["AFeatures"][k] for k in FIELDS)):
                raise ValueError("Feedback does not match original baseline features")
            bound.append({
                "observationId": f"O{len(bound) + 1}",
                "instrumentId": matches[0]["instrument"]["id"],
                "symbol": row["symbol"], "market": row["market"], "horizon": horizon,
                "label": "actualDirection", "model": "LOGISTIC_REGRESSION",
                "predicted": row["aPrediction"], "actual": row["actualDirection"],
                "correct": row["aCorrect"],
                **{k: row[k] for k in ("stockReturn", "benchmarkReturn", "excessReturn",
                                      "entryDay", "exitDay", "feedbackSha256", "evaluationSha256")},
            })
        result.append({
            "identity": identity, "artifact": {"identity": identity, "features": features,
                                               "recordSha256": original["recordSha256"]},
            "observations": bound, "forecastSha256": sha,
        })
    return result


def run(root: Path, out: Path, model: str, limit: int, client: httpx.Client) -> dict:
    root = root.resolve()
    if (out.is_symlink() or out.resolve().parent != root
            or not out.name.startswith("p1-economic-market-mismatch-")):
        raise ValueError("Use a separate p1-economic-market-mismatch-* directory under data-dir")
    if not 0 <= limit <= 100:
        raise ValueError("Review limit must be 0..100")
    out.mkdir(exist_ok=True)
    plan_path, report_path = out / "diagnosis-plan.json", out / "diagnosis-report.json"
    if plan_path.is_symlink() or report_path.is_symlink():
        raise ValueError("Symlink output prohibited")
    if plan_path.exists():
        plan = engine.read(plan_path)
        if (plan["policy"] != POLICY or plan["model"] != model or plan["reviewLimit"] != limit
                or plan["dataDir"] != str(root)):
            raise ValueError("Frozen diagnosis plan mismatch; use a new run directory")
    else:
        state = root / engine.ENGINE
        with (state / "engine.lock").open("r") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            feedback = inspect(root, state)
            cases = bind_cases(root, feedback, snapshot(root, state)) if limit else []
        eligible = {(row["forecastSha256"], row["articleId"])
                    for h in feedback["horizons"].values() for row in h["cases"]}
        plan = seal_baseline(plan_path, {
            "scope": SCOPE, "policy": POLICY, "dataDir": str(root), "model": model,
            "reviewLimit": limit, "feedback": feedback, "eligibleReviewCases": len(eligible),
            "cases": select_cases(cases, limit),
        })
    if report_path.exists():
        report = engine.read(report_path)
        if report["planSha256"] != plan["recordSha256"]:
            raise ValueError("Diagnosis report binding mismatch")
        return report
    metrics = diagnosis(plan["feedback"])
    reviews = []
    for case in plan["cases"]:
        review_dir = out / ("review-" + case["forecastSha256"])
        if review_dir.is_symlink():
            raise ValueError("Symlink review directory prohibited")
        review_dir.mkdir(exist_ok=True)
        reviews.append(review_case(client, model, case, review_dir))
    count = sum(h["pairs"] for h in metrics["horizons"].values())
    failures = Counter(r["errorStage"] for r in reviews if r["error"])
    status = ("NO_OBSERVED_MARKET_FEEDBACK" if not count else
              "DIAGNOSIS_WITH_REVIEW_FAILURES" if failures else
              "DIAGNOSIS_COMPLETE" if reviews else "DIAGNOSIS_METRICS_ONLY")
    return seal_baseline(report_path, {
        **metrics, "status": status, "planSha256": plan["recordSha256"],
        "eligibleReviewCases": plan["eligibleReviewCases"], "selectedReviewCases": len(plan["cases"]),
        "reviewed": sum(r["status"] == "REVIEWED" for r in reviews),
        "reviewFailures": dict(failures), "reviewRecords": reviews,
        "hypothesesStatus": "UNVERIFIED_RESEARCH_ONLY",
        "semanticCorrectnessEstablished": False, "causalityVerified": False,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", default="gemma4:e2b")
    parser.add_argument("--review-limit", type=int, default=10)
    args = parser.parse_args()
    with httpx.Client(timeout=180, trust_env=False) as client:
        report = run(args.data_dir, args.output_dir, args.model, args.review_limit, client)
    summary = {k: v for k, v in report.items() if k not in ("reviewRecords", "horizons")}
    summary["horizons"] = {
        k: {name: value for name, value in h.items() if name != "breakdown"}
        for k, h in report["horizons"].items()
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
