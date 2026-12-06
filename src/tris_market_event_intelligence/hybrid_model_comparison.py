"""Fixed supervised comparison on identical matured training populations."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable

from tris_market_event_intelligence.compute_coordination import (
    FIT_ROW_EPOCH_SECONDS,
    check_learning_budget,
)
from tris_market_event_intelligence.hybrid_direction_model import LABELS, features


def fit_softmax_predictor(
    training: list[dict], label: str, *, row_weights: list[float] | None = None,
) -> Callable[[dict], dict]:
    """Fit the unchanged regularized softmax model once for a fixed population."""
    if len({r["articleId"] for r in training}) < 20 or len({r[label] for r in training}) < 2:
        def uncertain(_target: dict) -> dict:
            return {"prediction": "UNCERTAIN", "probabilities": None,
                    "trainingRows": len(training)}
        return uncertain
    # Reject a fit whose estimated cost cannot fit before the release margin.
    # Continue to check during the fit: the estimate is not a hard runtime bound.
    check_learning_budget(max(1.0, len(training) * 100 * FIT_ROW_EPOCH_SECONDS))
    vectors = [features(r) for r in training]
    vocabulary = sorted({(k, v) for vector in vectors for k, v in vector.items()})
    indices = {key: i + 1 for i, key in enumerate(vocabulary)}
    size = len(indices) + 1

    def encode(vector):
        return [0, *[indices[(k, v)] for k, v in vector.items() if (k, v) in indices]]

    encoded = [encode(vector) for vector in vectors]
    weights = [[0.0] * size for _ in LABELS]
    counts = Counter(r["articleId"] for r in training)
    sample_weights = ([1 / counts[r["articleId"]] for r in training]
                      if row_weights is None else row_weights)
    if (len(sample_weights) != len(training)
            or any(not math.isfinite(w) or w <= 0 for w in sample_weights)):
        raise ValueError("Invalid training weights")
    total = sum(sample_weights)

    def probability(active):
        scores = [sum(w[i] for i in active) for w in weights]
        peak = max(scores)
        exp = [math.exp(s - peak) for s in scores]
        return [v / sum(exp) for v in exp]

    for _ in range(100):
        check_learning_budget()
        gradient = [[0.0] * size for _ in LABELS]
        for index, (row, active, weight) in enumerate(
            zip(training, encoded, sample_weights, strict=True),
        ):
            if index % 64 == 0:
                check_learning_budget()
            probs = probability(active)
            for j, direction in enumerate(LABELS):
                error = (probs[j] - (row[label] == direction)) * weight / total
                for i in active:
                    gradient[j][i] += error
        for j in range(len(LABELS)):
            for i in range(size):
                weights[j][i] -= 0.2 * (gradient[j][i] + (0.05 * weights[j][i] if i else 0))
    check_learning_budget()
    def predict(target: dict) -> dict:
        check_learning_budget()
        probabilities = dict(zip(LABELS, probability(encode(features(target))), strict=True))
        return {"prediction": max(LABELS, key=lambda key: probabilities[key]),
                "probabilities": probabilities, "trainingRows": len(training)}

    return predict


def fit_softmax(training: list[dict], target: dict, label: str) -> dict:
    """Regularized multinomial logistic regression with fixed hyperparameters."""
    return fit_softmax_predictor(training, label)(target)


def feature_quality(rows: list[dict], article_count: int) -> dict:
    """Report coverage and categorical distributions, not semantic certification."""
    unique = {}
    for row in rows:
        key = (row["articleId"], row["market"], row["symbol"])
        vector = features(row)
        if key in unique and unique[key] != vector:
            raise ValueError("Conflicting features for identical article/instrument")
        unique[key] = vector
    vectors = list(unique.values())
    articles = len({key[0] for key in unique})
    return {
        "articles": article_count, "articlesWithFeatures": articles,
        "articlesWithoutFeatures": article_count - articles,
        "instrumentRows": len(vectors),
        "distributions": {
            k: dict(Counter(v[k] for v in vectors)) for k in (vectors[0] if vectors else {})
        },
        "semanticValidity": "NOT_INDEPENDENTLY_VERIFIED",
    }
