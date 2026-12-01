"""Retrospective matched feature attribution; never select or promote a live policy."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from tris_market_event_intelligence.autonomous_market_experience_cli import read_sealed
from tris_market_event_intelligence.compute_coordination import (
    check_learning_budget,
    learning_reservation,
)
from tris_market_event_intelligence.experience_guided_hybrid_ab_cli import (
    POLICY as AB_POLICY,
)
from tris_market_event_intelligence.experience_guided_hybrid_ab_cli import (
    PRIMARY,
    compare,
    evaluation_snapshot,
    index_predictions,
    sha,
    verify_provenance,
)
from tris_market_event_intelligence.experience_memory import digest
from tris_market_event_intelligence.historical_experience_abc_v2_cli import _sealed
from tris_market_event_intelligence.hybrid_direction_model import (
    FIELDS,
    LABELS,
    features,
    fit_predict,
    matured_training,
)
from tris_market_event_intelligence.hybrid_feature_failure_learning_cli import bind_observations
from tris_market_event_intelligence.hybrid_market_research_cli import (
    MODELS,
    SYSTEM,
    extraction_coverage,
    materialize_rows,
)
from tris_market_event_intelligence.hybrid_model_comparison import fit_softmax_predictor
from tris_market_event_intelligence.independent_hybrid_validation_cli import (
    completed_development,
    freeze_training,
    published,
    split_check,
)
from tris_market_event_intelligence.local_ai_adapter import (
    APPROVED_OLLAMA_VERSION,
    approved_digest,
)

POLICY = "matched-feature-transition-shapley-v1"
LEARNED = ("NAIVE_BAYES", "LOGISTIC_REGRESSION")
LABEL_KEYS = ("actualDirection", "relativeActualDirection")


def row_key(row: dict) -> tuple:
    return row["articleId"], row["market"], row["symbol"], row["horizonSessions"]


def verify_rows(rows: list[dict], saved: list[dict]) -> None:
    """Every scored/eligible model row must match reconstructed source and price data."""
    population = {}
    for row in rows:
        key = row_key(row)
        if key in population:
            raise ValueError("Duplicate reconstructed feature row")
        population[key] = row
    expected = {
        (*key, label, model)
        for key, row in population.items() for label in LABEL_KEYS
        if row[label] in LABELS for model in MODELS
    }
    actual = index_predictions(saved)
    if actual.keys() != expected:
        raise ValueError("Saved prediction population mismatch")
    for key, prediction in actual.items():
        row = population[key[:4]]
        if any(prediction[k] != v for k, v in row.items()):
            raise ValueError("Saved prediction source/outcome mismatch")


def verify_arm(root: Path, identities: list[dict], report: dict, manifest: dict,
               model: str, arm: str) -> None:
    saved = report["arms"][arm]["predictions"]
    grouped = defaultdict(list)
    for row in saved:
        grouped[row["articleId"]].append(row)
    if extraction_coverage(identities, root) != report["featureExtraction"][arm]:
        raise ValueError("Saved extraction coverage mismatch")
    guidance = "\n".join(report["guidance"]) if arm == "B" else ""
    for identity in identities:
        key = digest(identity)
        path = root / (key + ".features.json")
        failed = root / (key + ".feature-failure.json")
        record = read_sealed(path if path.exists() else failed)
        binding = digest([manifest["recordSha256"], arm, guidance, key, model])
        if (record["identity"] != identity or record["experimentBinding"] != binding
                or record["arm"] != arm
                or record["candidatePolicySha256"] != report["candidatePolicySha256"]):
            raise ValueError("A/B feature checkpoint binding mismatch")
        verify_provenance(record, model)
        observations = grouped[identity["articleId"]]
        if failed.exists():
            if observations:
                raise ValueError("Failed feature checkpoint has predictions")
        else:
            bind_observations(identity, record, observations)


def utility(result: dict, actual: str) -> tuple[float, float, float]:
    probabilities = result["probabilities"]
    if probabilities is None or set(probabilities) != set(LABELS):
        raise ValueError("Attribution requires scored predictions")
    if (any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities.values())
            or not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-12)):
        raise ValueError("Invalid probability distribution")
    return (
        float(result["prediction"] == actual),
        probabilities[actual],
        -sum((probabilities[d] - (actual == d)) ** 2 for d in LABELS),
    )


def verify_endpoint(result: dict, saved: dict) -> None:
    if (result["prediction"] != saved["prediction"]
            or result["trainingRows"] != saved["trainingRows"]):
        raise ValueError("Original model prediction did not reproduce")
    actual, expected = result["probabilities"], saved["probabilities"]
    if actual is None or expected is None or set(actual) != set(expected) or any(
        not math.isclose(actual[k], expected[k], rel_tol=1e-12, abs_tol=1e-12)
        for k in expected
    ):
        raise ValueError("Original model probabilities did not reproduce")


def transition(a: dict, b: dict, predict) -> dict:
    """Exact Shapley decomposition over the changed fields of one A-to-B pair.

    Synthetic mixed vectors are model inputs only, not validated economic facts.
    The model, target identity, labels, prices and training rows never change.
    """
    changed = [f for f in FIELDS if a[f] != b[f]]
    n = len(changed)
    full = (1 << n) - 1
    label = a["label"]
    actual = a[label]
    values = {}
    predictions = {}
    for mask in range(full + 1):
        check_learning_budget()
        target = {**a, **{f: b[f] for j, f in enumerate(changed) if mask & (1 << j)}}
        result = predict(target)
        predictions[mask] = result
        values[mask] = utility(result, actual)
    verify_endpoint(predictions[0], a)
    verify_endpoint(predictions[full], b)
    delta = [values[full][k] - values[0][k] for k in range(3)]
    contributions = {}
    for j, field in enumerate(changed):
        bit = 1 << j
        shapley = [0.0] * 3
        for mask in range(full + 1):
            if mask & bit:
                continue
            size = mask.bit_count()
            weight = math.factorial(size) * math.factorial(n - size - 1) / math.factorial(n)
            for k in range(3):
                shapley[k] += weight * (values[mask | bit][k] - values[mask][k])
        contributions[field] = {
            "A": a[field], "B": b[field],
            "correctness": shapley[0], "trueProbability": shapley[1],
            "brierImprovement": shapley[2],
            "aloneCorrectness": values[bit][0] - values[0][0],
            "lastCorrectness": values[full][0] - values[full ^ bit][0],
        }
    for index, name in enumerate(("correctness", "trueProbability", "brierImprovement")):
        if not math.isclose(sum(r[name] for r in contributions.values()), delta[index], abs_tol=1e-12):
            raise ValueError("Attribution conservation failure")
    return {
        "articleId": a["articleId"], "bodySha256": a["bodySha256"],
        "market": a["market"], "symbol": a["symbol"], "horizonSessions": a["horizonSessions"],
        "label": label, "model": a["model"], "actual": actual,
        "A": a["prediction"], "B": b["prediction"],
        "aFeatureSha256": a["forecastSha256"], "bFeatureSha256": b["forecastSha256"],
        "aFeatures": {f: a[f] for f in FIELDS}, "bFeatures": {f: b[f] for f in FIELDS},
        "entryDay": a["entryDay"], "exitDay": a["exitDay"],
        "stockReturn": a["stockReturn"], "benchmarkReturn": a["benchmarkReturn"],
        "excessReturn": a["excessReturn"], "subsetEvaluations": full + 1,
        "correctDelta": delta[0], "trueProbabilityDelta": delta[1],
        "brierImprovement": delta[2], "fields": contributions,
    }


def aggregate(cases: list[dict]) -> dict:
    n = len(cases)
    fields = {}
    for field in FIELDS:
        changed = [c for c in cases if field in c["fields"]]
        per_article = defaultdict(float)
        for case in changed:
            per_article[case["articleId"]] += case["fields"][field]["correctness"]
        total = sum(per_article.values())
        fields[field] = {
            "changedPairs": len(changed), "changedArticles": len(per_article),
            "correctnessContribution": total,
            "accuracyContribution": total / n if n else None,
            "trueProbabilityContribution": sum(c["fields"][field]["trueProbability"] for c in changed),
            "brierImprovementContribution": sum(c["fields"][field]["brierImprovement"] for c in changed),
            "aloneCorrectDelta": sum(c["fields"][field]["aloneCorrectness"] for c in changed),
            "lastCorrectDelta": sum(c["fields"][field]["lastCorrectness"] for c in changed),
            "positiveArticleIds": sorted(a for a, v in per_article.items() if v > 1e-12),
            "negativeArticleIds": sorted(a for a, v in per_article.items() if v < -1e-12),
            "zeroArticleIds": sorted(a for a, v in per_article.items() if abs(v) <= 1e-12),
        }
    net = sum(c["correctDelta"] for c in cases)
    if not math.isclose(sum(f["correctnessContribution"] for f in fields.values()), net, abs_tol=1e-10):
        raise ValueError("Aggregate attribution conservation failure")
    return {
        "matchedCount": n, "distinctArticles": len({c["articleId"] for c in cases}),
        "changedPairs": sum(bool(c["fields"]) for c in cases),
        "aCorrect": sum(c["A"] == c["actual"] for c in cases),
        "bCorrect": sum(c["B"] == c["actual"] for c in cases),
        "netCorrectDelta": net, "accuracyDelta": net / n if n else None,
        "subsetEvaluations": sum(c["subsetEvaluations"] for c in cases),
        "fields": fields,
    }


def selection_decomposition(a: list[dict], b: list[dict]) -> dict:
    """Separate common-target correction from coverage/target-selection changes."""
    left, right = index_predictions(a), index_predictions(b)
    result = {}
    for h in (1, 5):
        for label in LABEL_KEYS:
            for model in MODELS:
                suffix = (h, label, model)
                x = {k for k, r in left.items() if k[4:] == (label, model)
                     and k[3] == h and r["probabilities"] is not None}
                y = {k for k, r in right.items() if k[4:] == (label, model)
                     and k[3] == h and r["probabilities"] is not None}
                common = x & y
                a_common = sum(left[k]["prediction"] == left[k][label] for k in common)
                b_common = sum(right[k]["prediction"] == right[k][label] for k in common)
                a_only = sum(left[k]["prediction"] == left[k][label] for k in x - y)
                b_only = sum(right[k]["prediction"] == right[k][label] for k in y - x)
                result[f"{suffix[0]}d:{suffix[1]}:{suffix[2]}"] = {
                    "matchedCount": len(common), "aOnlyScored": len(x - y), "bOnlyScored": len(y - x),
                    "aCommonCorrect": a_common, "bCommonCorrect": b_common,
                    "aOnlyCorrect": a_only, "bOnlyCorrect": b_only,
                    "matchedCorrectDelta": b_common - a_common,
                    "selectionCorrectDelta": b_only - a_only,
                    "allSelectedCorrectDelta": b_common + b_only - a_common - a_only,
                }
    return result


def attribution(fixed: list[dict], a: list[dict], b: list[dict]) -> dict:
    """Train at most one softmax predictor per exact fixed training population."""
    left, right = index_predictions(a), index_predictions(b)
    grouped = defaultdict(list)
    fitted = {}
    cached = {}
    calls = Counter()
    for key in sorted(left.keys() & right.keys()):
        check_learning_budget()
        x, y = left[key], right[key]
        model, label = x["model"], x["label"]
        if model not in LEARNED or x["probabilities"] is None:
            continue
        train = matured_training(fixed, x, label)
        if train != matured_training(fixed, y, label):
            raise ValueError("A/B attribution training mismatch")
        if len({r["articleId"] for r in train}) != x["trainingArticles"]:
            raise ValueError("Original training article population mismatch")
        train_key = (x["horizonSessions"], label)
        # A fixed cohort and maturity cutoff imply identical rows for every target
        # sharing a horizon and label. Explicitly verify rather than assume.
        signature = digest(train)
        if train_key not in fitted:
            fitted[train_key] = (signature, fit_softmax_predictor(train, label))
            calls["logisticFits"] += 1
        elif fitted[train_key][0] != signature:
            raise ValueError("Training population changed within fixed comparison")

        def predict(target, *, model=model, label=label, train=train, train_key=train_key):
            key = (model, train_key, tuple(features(target).items()))
            if key not in cached:
                if model == "LOGISTIC_REGRESSION":
                    cached[key] = fitted[train_key][1](target)
                else:
                    cached[key] = fit_predict(train, target, label)
                    calls["naiveBayesEvaluations"] += 1
            return cached[key]

        group = f"{x['horizonSessions']}d:{label}:{model}"
        grouped[group].append(transition(x, y, predict))
    summaries = {
        f"{h}d:{label}:{model}": aggregate(grouped[f"{h}d:{label}:{model}"])
        for h in (1, 5) for label in LABEL_KEYS for model in LEARNED
    }
    return {
        "comparisons": summaries, "cases": dict(grouped),
        "compute": {**dict(calls), "uniqueModelFeatureEvaluations": len(cached)},
    }


def research_experience(result: dict, selection: dict, identities: list[dict]) -> dict:
    """Structured evidence for later research, never an executable prompt policy."""
    primary = result["comparisons"][PRIMARY]
    evidence = []
    for field, stats in primary["fields"].items():
        # Predeclared descriptive screen, not a significance or promotion gate.
        enough = stats["changedArticles"] >= 5 and len(stats["positiveArticleIds"]) >= 3
        consistent = (
            stats["correctnessContribution"] > 1e-12
            and stats["aloneCorrectDelta"] > 0 and stats["lastCorrectDelta"] > 0
            and stats["trueProbabilityContribution"] > 0
            and stats["brierImprovementContribution"] >= -1e-12
        )
        evidence.append({
            "field": field, **stats,
            "researchStatus": "RETEST_HYPOTHESIS" if enough and consistent else "INSUFFICIENT_OR_MIXED",
        })
    return {
        "primaryComparison": PRIMARY, "evidence": evidence,
        "minimumChangedArticles": 5, "minimumPositiveArticles": 3,
        "primarySelection": selection[PRIMARY],
        "sourceArticleIds": sorted(i["articleId"] for i in identities),
        "sourceBodyHashes": sorted(i["bodySha256"] for i in identities),
        "status": "RETROSPECTIVE_RESEARCH_ONLY", "promotionAllowed": False,
        "executablePolicy": False, "independentlyVerified": False,
    }


def run(args: argparse.Namespace) -> dict:
    root, source, out = args.data_dir.resolve(), args.run.resolve(), args.output_dir.resolve()
    completed = root / "hybrid-compute-lease-validation-v1"
    development = root / "autonomous-market-experience-v2"
    mapping = root / "semantic-market-resolution-v2"
    prices = mapping / "expanded-adjusted-daily.csv"
    mappings = mapping / "reviewed-alias-mappings.csv"
    evaluation = args.evaluation_prices.resolve()
    protected = (source, completed, development, mapping, evaluation, root / "news.sqlite3")
    if args.output_dir.is_symlink() or out == root or any(
        out.is_relative_to(p) or p.is_relative_to(out) for p in protected
    ):
        raise ValueError("Separate attribution output required")
    manifest = read_sealed(source / "cohort.json")
    report = read_sealed(source / "report.json")
    config = manifest["config"]
    model = config["model"]
    if (config["evaluationPolicy"] != AB_POLICY
            or report["status"] != "HISTORICAL_AB_COMPARISON"
            or report["promotionAllowed"] is not False
            or report["cohortSha256"] != manifest["recordSha256"]
            or report["candidatePolicySha256"] != config["candidatePolicySha256"]
            or config["modelDigest"] != approved_digest(model)
            or config["ollamaVersion"] != APPROVED_OLLAMA_VERSION
            or config["featurePolicy"] != digest({"system": SYSTEM, "fields": FIELDS})
            or report["primaryComparison"] != PRIMARY):
        raise ValueError("Completed original A/B experiment required")
    if (sha(prices) != config["developmentPricesSha256"] or sha(mappings) != config["mappingsSha256"]
            or sha(evaluation) != config["pricesSha256"]
            or evaluation_snapshot(evaluation, mappings) != config["evaluationPriceManifestSha256"]):
        raise ValueError("Original price or mapping snapshot changed")
    identities = manifest["identities"]
    dev = read_sealed(development / "cohort.json")["identities"]
    split_check(dev, identities)
    dev_report, records = completed_development(completed, dev, sha(prices), model)
    if (dev_report["recordSha256"] != config["developmentReportSha256"]
            or digest([r["recordSha256"] for r in records]) != config["developmentFeatureDigest"]):
        raise ValueError("Original development features changed")
    training_cutoff = datetime.fromisoformat(report["trainingCutoff"])
    if training_cutoff != min(map(published, identities)):
        raise ValueError("Original training cutoff mismatch")
    train = materialize_rows(dev, completed, prices, model, None, require_checkpoints=True)
    fixed = freeze_training(train, training_cutoff)
    if (digest(fixed) != report["fixedTrainingDigest"] or len(fixed) != report["fixedMaturedRows"]
            or len({r["articleId"] for r in fixed}) != report["fixedMaturedArticles"]):
        raise ValueError("Original fixed training population did not reproduce")
    for arm in ("A", "B"):
        verify_arm(source / arm, identities, report, manifest, model, arm)
        rows = materialize_rows(identities, source / arm, evaluation, model, None,
                                require_checkpoints=True)
        verify_rows(rows, report["arms"][arm]["predictions"])
    a, b = [report["arms"][arm]["predictions"] for arm in ("A", "B")]
    matched = compare(identities, a, b)
    if matched != report["matchedComparisons"]:
        raise ValueError("Original matched metrics did not reproduce")
    selection = selection_decomposition(a, b)
    binding = {
        "policy": POLICY, "identities": identities, "sourceReportSha256": report["recordSha256"],
        "sourceCohortSha256": manifest["recordSha256"], "fixedTrainingDigest": digest(fixed),
        "developmentPricesSha256": sha(prices), "evaluationPricesSha256": sha(evaluation),
        "candidatePolicySha256": report["candidatePolicySha256"],
        "historicalResearchOnly": True, "promotionAllowed": False,
    }
    out.mkdir(parents=True, exist_ok=True)
    plan = _sealed(out / "cohort.json", binding)
    if (out / "report.json").exists():
        prior = read_sealed(out / "report.json")
        if prior["cohortSha256"] != plan["recordSha256"]:
            raise ValueError("Attribution report binding mismatch")
        return {k: v for k, v in prior.items() if k != "cases"}
    with learning_reservation("hybrid-feature-attribution") as reservation:
        result = attribution(fixed, a, b)
        for key, row in result["comparisons"].items():
            if (row["matchedCount"] != matched[key]["matchedCount"]
                    or row["aCorrect"] != matched[key]["A"]["correct"]
                    or row["bCorrect"] != matched[key]["B"]["correct"]):
                raise ValueError("Original attribution endpoint coverage mismatch")
    experience = _sealed(out / "attribution-experience.json", {
        **research_experience(result, selection, identities),
        "sourceReportSha256": report["recordSha256"], "cohortSha256": plan["recordSha256"],
    })
    final = _sealed(out / "report.json", {
        "status": "RETROSPECTIVE_ATTRIBUTION_COMPLETE", "cohortSha256": plan["recordSha256"],
        "sourceReportSha256": report["recordSha256"], "computeReservationId": reservation,
        "fixedTrainingDigest": digest(fixed), "fixedMaturedArticles": report["fixedMaturedArticles"],
        "fixedMaturedRows": len(fixed), "sourceFeatureExtraction": report["featureExtraction"],
        "selectionDecomposition": selection, "attributionExperienceSha256": experience["recordSha256"],
        "primaryResearchEvidence": experience["evidence"], **result,
        "gemmaRequests": 0, "historicalResearchOnly": True, "promotionAllowed": False,
        "prospectiveAccuracy": None, "causalityVerified": False,
        "limitations": [
            "Exposed historical cohort only; do not use it again as an independent test.",
            "Synthetic mixed feature vectors may not be economically coherent.",
            "Shapley values describe this fixed model transition, not causal economic effects.",
            "Correlated article/instrument/horizon observations; no statistical significance claim.",
            "Failed B extraction remains a selection/coverage loss, not silently repaired.",
            "Research screening thresholds are descriptive and cannot authorize a new policy.",
        ],
    })
    return {k: v for k, v in final.items() if k != "cases"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--evaluation-prices", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    print(json.dumps(run(parser.parse_args()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
