"""Chronological replay on exposed historical development prices, never forward outcomes."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from tris_market_event_intelligence.autonomous_market_experience_cli import read_sealed
from tris_market_event_intelligence.compute_coordination import learning_reservation
from tris_market_event_intelligence.experience_guided_hybrid_ab_cli import matched_metrics, sha
from tris_market_event_intelligence.experience_memory import digest
from tris_market_event_intelligence.experience_weighted_model import weights
from tris_market_event_intelligence.historical_experience_abc_v2_cli import _sealed
from tris_market_event_intelligence.hybrid_direction_model import LABELS, matured_training
from tris_market_event_intelligence.hybrid_market_research_cli import materialize_rows
from tris_market_event_intelligence.hybrid_model_comparison import fit_softmax_predictor
from tris_market_event_intelligence.independent_hybrid_validation_cli import completed_development

LABEL = "actualDirection"
ARMS = {"A": (0.0, False), "D1": (0.0, True), "D2": (0.1, True),
        "D3": (0.2, True), "D4": (0.3, True), "D5": (0.2, False)}


def stamp(row: dict) -> datetime:
    value = datetime.fromisoformat(row["publishedAt"])
    if value.utcoffset() is None:
        raise ValueError("Naive publication timestamp")
    return value.astimezone(UTC)


def replay(rows: list[dict], *, arms: dict | None = None, neutral_margin: float = 0.0) -> dict:
    arms = ARMS if arms is None else arms
    if not 0 <= neutral_margin <= 0.2:
        raise ValueError("Invalid neutral margin")
    eligible = sorted(
        (r for r in rows if r["horizonSessions"] == 1 and r[LABEL] in LABELS),
        key=lambda r: (stamp(r), r["articleId"], r["market"], r["symbol"]),
    )
    keys = [(r["articleId"], r["market"], r["symbol"]) for r in eligible]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate replay identity")
    dates = sorted({stamp(r).date() for r in eligible})
    # First half of publication days is the fixed seed. All subsequent days
    # are prequential replay; outcomes only enter memory after maturity.
    if len(dates) < 4:
        raise ValueError("Insufficient historical dates")
    split = dates[len(dates) // 2]
    seed = [r for r in eligible if stamp(r).date() < split]
    targets = [r for r in eligible if stamp(r).date() >= split]
    results = []
    skipped = Counter()
    cache = {}
    fits = Counter()
    for target in targets:
        old = matured_training(seed, target, LABEL)
        new = matured_training(targets, target, LABEL)
        if len({r["articleId"] for r in old}) < 20 or len({r[LABEL] for r in old}) < 2:
            skipped["INSUFFICIENT_SEED"] += 1
            continue
        if not new:
            skipped["NO_MATURE_REPLAY_EXPERIENCE"] += 1
            continue
        if {r["bodySha256"] for r in old} & {r["bodySha256"] for r in new}:
            raise ValueError("Seed/replay overlap")
        predictions = {}
        for arm, (cap, balance) in arms.items():
            experience = new if cap else []
            train = old + experience
            key = (arm, digest(train))
            if key not in cache:
                w, info = weights(old, experience, cap=cap or 0.2, balance=balance)
                cache[key] = fit_softmax_predictor(train, LABEL, row_weights=w), info
                fits[arm] += 1
            predictor, info = cache[key]
            prediction = predictor(target)
            probs = prediction["probabilities"]
            if (arm != "A" and neutral_margin and probs is not None
                    and max(probs.values()) - probs["NEUTRAL"] <= neutral_margin):
                prediction = {**prediction, "prediction": "NEUTRAL"}
            predictions[arm] = {**prediction, "training": info}
        results.append({
            **{k: target[k] for k in (
                "articleId", "market", "symbol", "publishedAt", "entryDay", "exitDay",
                "actualDirection", "stockReturn", "benchmarkReturn", "excessReturn",
            )}, "predictions": predictions,
        })
    metrics = {}
    for arm in arms:
        metrics[arm] = matched_metrics(
            [{**r, **r["predictions"][arm]} for r in results], LABEL,
        )
    windows = Counter((r["market"], r["symbol"], r["entryDay"], r["exitDay"])
                      for r in results)
    for arm in arms:
        metrics[arm]["windowWeightedAccuracy"] = (
            sum((r["predictions"][arm]["prediction"] == r[LABEL]) /
                windows[(r["market"], r["symbol"], r["entryDay"], r["exitDay"])]
                for r in results) / len(windows) if windows else None
        )
    return {"status": "HISTORICAL_REPLAY_COMPLETE" if results else "NO_ELIGIBLE_REPLAY",
            "splitDay": split.isoformat(), "seedRows": len(seed), "targetRows": len(targets),
            "matchedRows": len(results), "priceWindows": len(windows),
            "skipped": dict(skipped), "fits": dict(fits), "metrics": metrics,
            "rows": results, "promotionAllowed": False,
            "independentlyVerified": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model", default="gemma4:e2b")
    args = parser.parse_args()
    root = args.data_dir.resolve()
    source = root / "hybrid-compute-lease-validation-v1"
    prices = root / "semantic-market-resolution-v2" / "expanded-adjusted-daily.csv"
    identities = read_sealed(root / "autonomous-market-experience-v2" / "cohort.json")["identities"]
    price_hash = sha(prices)
    report, records = completed_development(source, identities, price_hash, args.model)
    rows = materialize_rows(identities, source, prices, args.model, None, require_checkpoints=True)
    if sha(prices) != price_hash:
        raise ValueError("Historical prices changed")
    binding = {"pricesSha256": price_hash, "developmentReportSha256": report["recordSha256"],
               "featureDigest": digest([r["recordSha256"] for r in records]),
               "rowsDigest": digest(rows), "arms": ARMS, "protocol": "historical-replay-v1"}
    out = root / "historical-experience-replay-v1"
    out.mkdir(exist_ok=True)
    path = out / (digest(binding) + ".json")
    if path.exists():
        saved = read_sealed(path)
    else:
        with learning_reservation("historical-experience-replay") as reservation:
            result = replay(rows)
        saved = _sealed(path, {**result, "binding": binding, "computeReservationId": reservation})
    print(json.dumps({k: v for k, v in saved.items() if k != "rows"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
