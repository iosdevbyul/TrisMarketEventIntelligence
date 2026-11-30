"""Descriptive learning curves with an identical scored holdout population."""
from __future__ import annotations

import math

from tris_market_event_intelligence.compute_coordination import check_learning_budget
from tris_market_event_intelligence.hybrid_market_research_cli import MODELS, evaluate
from tris_market_event_intelligence.prediction_failure_analysis_cli import LABELS, _matrix

BUDGETS = (20, 40, 60, 100, 130)


def key(row: dict) -> tuple:
    return (row["articleId"], row["market"], row["symbol"], row["horizonSessions"],
            row["label"], row["model"])


def learning_curve(training: list[dict], targets: list[dict]) -> dict:
    runs = {}
    for budget in BUDGETS:
        check_learning_budget()
        result = evaluate(training, targets=targets, training_article_limit=budget)
        scored = [r for r in result["predictions"] if r["probabilities"] is not None]
        index = {key(r): r for r in scored}
        if len(index) != len(scored):
            raise ValueError("Duplicate scored prediction key")
        runs[budget] = {"metrics": result["metrics"], "index": index}
    check_learning_budget()
    comparisons = {}
    for h in (1, 5):
        for label in ("actualDirection", "relativeActualDirection"):
            for model in MODELS:
                suffix = (h, label, model)
                sets = {
                    b: {k for k in run["index"] if k[3:] == suffix}
                    for b, run in runs.items()
                }
                supported = [b for b in BUDGETS if sets[b]]
                common = set.intersection(*(sets[b] for b in supported)) if supported else set()
                points = []
                for budget in BUDGETS:
                    rows = [runs[budget]["index"][k] for k in sorted(common)] if sets[budget] else []
                    matrix = _matrix(rows, actual_key=label)
                    points.append({
                        "budget": budget,
                        "status": "MATCHED" if rows else "NOT_COMPARABLE",
                        "availableScored": len(sets[budget]),
                        "matchedCount": len(rows),
                        "accuracy": matrix["accuracy"] if rows else None,
                        "balancedAccuracy": (
                            matrix["balancedAccuracyPresentClasses"] if rows else None
                        ),
                        "brier": sum(
                            sum((r["probabilities"][d] - (r[label] == d)) ** 2 for d in LABELS)
                            for r in rows
                        ) / len(rows) if rows else None,
                        "logLoss": -sum(
                            math.log(max(r["probabilities"][r[label]], 1e-15)) for r in rows
                        ) / len(rows) if rows else None,
                    })
                comparisons[f"{h}d:{label}:{model}"] = {
                    "matchedPopulation": len(common),
                    "matchedArticles": len({k[0] for k in common}),
                    "supportedBudgets": supported,
                    "points": points,
                }
    return {
        "policy": "chronological-exact-article-budgets-matched-holdout-v1",
        "descriptiveOnly": True, "promotionAllowed": False,
        "budgets": list(BUDGETS),
        "comparisons": comparisons,
        "unmatchedMetrics": {str(b): run["metrics"] for b, run in runs.items()},
    }
