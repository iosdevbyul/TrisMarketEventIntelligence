"""Small supervised categorical model for historical market direction research."""
from __future__ import annotations

import math
from collections import Counter
from datetime import UTC, date, datetime, timedelta

from tris_market_event_intelligence.compute_coordination import check_learning_budget

LABELS = ("UP", "DOWN", "NEUTRAL")
FIELDS = {
    "event": ("MONETARY_POLICY", "INFLATION", "GROWTH", "LABOR", "EARNINGS",
              "CORPORATE_ACTION", "TRADE", "REGULATION", "OTHER"),
    "channel": ("DISCOUNT_RATE", "DEMAND", "COST", "CASH_FLOW", "CURRENCY",
                "RISK", "SUPPLY", "OTHER"),
    "change": ("INCREASE", "DECREASE", "UNCHANGED", "MIXED", "UNKNOWN"),
    "surprise": ("ABOVE", "BELOW", "IN_LINE", "UNKNOWN"),
    "economicPressure": ("POSITIVE", "NEGATIVE", "MIXED", "UNKNOWN"),
}


def features(row: dict) -> dict:
    return {**{name: row[name] for name in FIELDS},
            "mappingKind": row["mappingKind"], "market": row["market"]}


def matured_training(rows: list[dict], target: dict, label: str) -> list[dict]:
    cutoff = datetime.fromisoformat(target["publishedAt"])
    if cutoff.utcoffset() is None:
        raise ValueError("Timezone-aware publication required")
    return [
        row for row in rows
        if row["articleId"] != target["articleId"]
        and row["bodySha256"] != target["bodySha256"]
        and row["horizonSessions"] == target["horizonSessions"]
        and row[label] in LABELS
        and row["exitDay"] is not None
        and date.fromisoformat(row["exitDay"]) + timedelta(days=2) <= cutoff.astimezone(UTC).date()
        and datetime.fromisoformat(row["publishedAt"]) < cutoff
    ]


def fit_predict(training: list[dict], target: dict, label: str) -> dict:
    """Laplace-smoothed categorical naive Bayes; no hand-coded direction rule."""
    check_learning_budget(max(0.1, len(training) * 0.0001))
    counts = Counter(row[label] for row in training)
    if len({row["articleId"] for row in training}) < 20 or len(counts) < 2:
        return {"prediction": "UNCERTAIN", "probabilities": None,
                "trainingRows": len(training)}
    vector = features(target)
    training_vectors = [(features(row), row[label]) for row in training]
    scores = {}
    for direction in LABELS:
        check_learning_budget()
        n = counts[direction]
        score = math.log((n + 1) / (len(training) + len(LABELS)))
        for name, value in vector.items():
            vocabulary = {x[name] for x, _ in training_vectors} | {value}
            matches = sum(x[name] == value and y == direction for x, y in training_vectors)
            score += math.log((matches + 1) / (n + len(vocabulary)))
        scores[direction] = score
    peak = max(scores.values())
    weights = {key: math.exp(value - peak) for key, value in scores.items()}
    total = sum(weights.values())
    probabilities = {key: value / total for key, value in weights.items()}
    return {"prediction": max(LABELS, key=lambda key: probabilities[key]),
            "probabilities": probabilities, "trainingRows": len(training)}
