"""Fixed H1 experience-weighted research candidate; no automatic promotion."""
from __future__ import annotations

from collections import Counter
from datetime import UTC, date, datetime, timedelta

from tris_market_event_intelligence.experience_memory import digest
from tris_market_event_intelligence.hybrid_direction_model import FIELDS, LABELS, matured_training
from tris_market_event_intelligence.hybrid_model_comparison import fit_softmax_predictor

POLICY = "experience-weighted-softmax-v1"
LABEL = "actualDirection"


def observation_key(row: dict) -> tuple:
    return tuple(row[k] for k in ("market", "symbol", "entryDay", "exitDay"))


def freeze(cases: list[dict], cutoff: datetime) -> dict:
    rows = []
    seen = set()
    for case in cases:
        key = (case["articleId"], case["market"], case["symbol"])
        if key in seen:
            raise ValueError("Duplicate experience pair")
        seen.add(key)
        if date.fromisoformat(case["exitDay"]) + timedelta(days=2) > cutoff.date():
            continue
        if datetime.fromisoformat(case["sealedAt"]) >= cutoff:
            raise ValueError("Experience postdates training cutoff")
        rows.append({
            **case["AFeatures"],
            **{k: case[k] for k in (
                "articleId", "bodySha256", "market", "symbol", "mappingKind",
                "publishedAt", "entryDay", "exitDay", "actualDirection", "feedbackSha256",
            )},
            "horizonSessions": 1,
        })
    return {"policy": POLICY, "frozenAt": cutoff.isoformat(), "rows": rows,
            "promotionAllowed": False}


def weights(
    historical: list[dict], experience: list[dict], *, cap: float = 0.2,
    balance: bool = True,
) -> tuple[list[float], dict]:
    """Cap new evidence by price interval, then apply bounded class reweighting."""
    if not 0 < cap <= 1:
        raise ValueError("Invalid experience cap")
    counts = Counter(r["articleId"] for r in historical)
    groups = Counter(observation_key(r) for r in experience)
    old = [1 / counts[r["articleId"]] for r in historical]
    new = [1 / groups[observation_key(r)] for r in experience]
    # Experience mass <= 20% of historical mass, never replicate observations.
    scale = min(1.0, cap * sum(old) / sum(new)) if new else 1.0
    raw = old + [w * scale for w in new]
    rows = historical + experience
    classes: Counter = Counter()
    for row, weight in zip(rows, raw, strict=True):
        classes[row[LABEL]] += weight
    total = sum(raw)
    factors = {k: (min(2.0, max(0.5, total / (len(classes) * v))) if balance else 1.0)
               for k, v in classes.items()}
    adjusted = [w * factors[r[LABEL]] for r, w in zip(rows, raw, strict=True)]
    # Cap again after class weighting so the declared mass bound still holds.
    old_mass = sum(adjusted[:len(old)])
    new_mass = sum(adjusted[len(old):])
    if new_mass > cap * old_mass:
        adjusted[len(old):] = [w * cap * old_mass / new_mass
                               for w in adjusted[len(old):]]
    return adjusted, {
        "historicalRows": len(old), "experienceRows": len(new),
        "experiencePriceWindows": len(groups),
        "historicalWeight": sum(adjusted[:len(old)]),
        "experienceWeight": sum(adjusted[len(old):]),
        "classFactors": factors, "weightDigest": digest(adjusted),
    }


def fit(historical: list[dict], frozen: dict, target: dict) -> tuple:
    if frozen["policy"] != POLICY or frozen["promotionAllowed"] is not False:
        raise ValueError("Invalid retraining policy")
    cutoff = datetime.fromisoformat(frozen["frozenAt"])
    if cutoff.utcoffset() is None or cutoff > datetime.now(UTC):
        raise ValueError("Invalid retraining cutoff")
    # Same publication-time filter for both sets. Never train on target identity.
    old = matured_training(historical, target, LABEL)
    new = matured_training(frozen["rows"], target, LABEL)
    if not new:
        return None, {"status": "NO_ELIGIBLE_EXPERIENCE"}
    if any(r["actualDirection"] not in LABELS or
           any(r[k] not in FIELDS[k] for k in FIELDS) for r in new):
        raise ValueError("Invalid experience feature")
    old_ids = {r["articleId"] for r in old}
    old_bodies = {r["bodySha256"] for r in old}
    if any(r["articleId"] in old_ids or r["bodySha256"] in old_bodies for r in new):
        raise ValueError("Historical and experience identity overlap")
    if len({r["articleId"] for r in old}) < 20 or len({r[LABEL] for r in old}) < 2:
        return None, {"status": "INSUFFICIENT_HISTORICAL_TRAINING"}
    w, info = weights(old, new)
    predictor = fit_softmax_predictor(old + new, LABEL, row_weights=w)
    return predictor, {"status": "FITTED", **info, "trainingDigest": digest(old + new)}
