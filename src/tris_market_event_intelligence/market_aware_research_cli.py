"""Market/event conditional models on the sealed historical replay population."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from tris_market_event_intelligence.autonomous_market_experience_cli import read_sealed
from tris_market_event_intelligence.compute_coordination import learning_reservation
from tris_market_event_intelligence.experience_guided_hybrid_ab_cli import matched_metrics, sha
from tris_market_event_intelligence.experience_memory import digest
from tris_market_event_intelligence.experience_weighted_model import weights
from tris_market_event_intelligence.historical_experience_abc_v2_cli import _sealed
from tris_market_event_intelligence.historical_experience_replay_cli import LABEL, stamp
from tris_market_event_intelligence.hybrid_direction_model import (
    LABELS,
    fit_predict,
    matured_training,
)
from tris_market_event_intelligence.hybrid_market_research_cli import materialize_rows
from tris_market_event_intelligence.hybrid_model_comparison import fit_softmax_predictor
from tris_market_event_intelligence.independent_hybrid_validation_cli import completed_development

POLICY = "market-aware-research-v1"
ARMS = ("A", "D2", "MARKET", "EVENT", "MARKET_EVENT", "NB", "ENSEMBLE")


def group(row: dict, mode: str) -> tuple:
    market = "US" if row["market"] in ("XNYS", "XNAS") else row["market"]
    if mode == "MARKET":
        return (market,)
    if mode == "EVENT":
        return (row["event"],)
    if mode == "MARKET_EVENT":
        return (market, row["event"])
    raise ValueError("Unknown conditional mode")


def eligible(rows: list[dict]) -> bool:
    return len({r["articleId"] for r in rows}) >= 20 and len({r[LABEL] for r in rows}) >= 2


def blend(a: dict, b: dict, fraction: float) -> dict:
    if not 0 <= fraction <= 1:
        raise ValueError("Invalid blend fraction")
    probs = {d: (1 - fraction) * a["probabilities"][d] + fraction * b["probabilities"][d]
             for d in LABELS}
    return {"prediction": max(LABELS, key=probs.__getitem__), "probabilities": probs}


def key(row: dict) -> tuple:
    return row["articleId"], row["market"], row["symbol"]


def evaluate(rows: list[dict], prior: dict) -> dict:
    data = sorted(
        (r for r in rows if r["horizonSessions"] == 1 and r[LABEL] in LABELS),
        key=lambda r: (stamp(r), *key(r)),
    )
    by_key = {key(r): r for r in data}
    if len(by_key) != len(data):
        raise ValueError("Duplicate market research identity")
    seed = [r for r in data if stamp(r).date().isoformat() < prior["splitDay"]]
    targets = [r for r in data if stamp(r).date().isoformat() >= prior["splitDay"]]
    cache = {}
    fits = Counter()
    hits = Counter()
    fallbacks = Counter()
    output = []
    seen = set()

    def local_predict(old: list[dict], new: list[dict], target: dict) -> dict:
        train = old + new
        signature = digest(["weighted-softmax", train, len(old), 0.1, True])
        if signature not in cache:
            w, _ = weights(old, new, cap=0.1, balance=True)
            cache[signature] = fit_softmax_predictor(train, LABEL, row_weights=w)
            fits["LOCAL_SOFTMAX"] += 1
        else:
            hits["LOCAL_SOFTMAX"] += 1
        return cache[signature](target)

    for previous in prior["rows"]:
        identity = key(previous)
        if identity in seen or identity not in by_key:
            raise ValueError("Invalid sealed replay identity")
        seen.add(identity)
        target = by_key[identity]
        if target not in targets or any(
            target[k] != previous[k] for k in (
                "publishedAt", "entryDay", "exitDay", LABEL,
                "stockReturn", "benchmarkReturn", "excessReturn",
            )
        ):
            raise ValueError("Replay outcome mismatch")
        old = matured_training(seed, target, LABEL)
        new = matured_training(targets, target, LABEL)
        if not eligible(old) or not new:
            raise ValueError("Replay eligibility changed")
        if {r["bodySha256"] for r in old} & {r["bodySha256"] for r in new}:
            raise ValueError("Training overlap")
        a = previous["predictions"]["A"]
        d = previous["predictions"]["D2"]
        expected, _ = weights(old, new, cap=0.1, balance=True)
        if d["training"]["weightDigest"] != digest(expected):
            raise ValueError("D2 training weight mismatch")
        predictions = {"A": a, "D2": d}
        evidence = {}
        for mode in ("MARKET", "EVENT", "MARKET_EVENT"):
            lo = [r for r in old if group(r, mode) == group(target, mode)]
            ln = [r for r in new if group(r, mode) == group(target, mode)]
            n = len({r["articleId"] for r in lo + ln})
            if not eligible(lo + ln) or not lo:
                predictions[mode] = d
                fallbacks[mode] += 1
                evidence[mode] = {"status": "GLOBAL_FALLBACK", "articles": n}
                continue
            local = local_predict(lo, ln, target)
            fraction = n / (n + 40)
            predictions[mode] = blend(d, local, fraction)
            evidence[mode] = {"status": "LOCAL_BLEND", "articles": n,
                              "fraction": fraction, "trainingDigest": digest(lo + ln)}
        # NB uses the same matured rows, but unweighted categorical likelihoods.
        nb = fit_predict(old + new, target, LABEL)
        fits["NB_EVALUATIONS"] += 1
        predictions["NB"] = nb
        predictions["ENSEMBLE"] = blend(d, nb, 0.5)
        output.append({**{k: previous[k] for k in previous if k != "predictions"},
                       "event": target["event"], "predictions": predictions,
                       "conditionalEvidence": evidence})
    if len(output) != prior["matchedRows"]:
        raise ValueError("Matched replay count changed")
    windows = Counter((r["market"], r["symbol"], r["entryDay"], r["exitDay"]) for r in output)

    def metrics(subset: list[dict]) -> dict:
        counts = Counter((r["market"], r["symbol"], r["entryDay"], r["exitDay"]) for r in subset)
        result = {}
        for arm in ARMS:
            m = matched_metrics([{**r, **r["predictions"][arm]} for r in subset], LABEL)
            m["windowWeightedAccuracy"] = (
                sum((r["predictions"][arm]["prediction"] == r[LABEL]) /
                    counts[(r["market"], r["symbol"], r["entryDay"], r["exitDay"])]
                    for r in subset) / len(counts) if counts else None
            )
            result[arm] = m
        return result

    return {"status": "MARKET_AWARE_RESEARCH_COMPLETE", "matchedRows": len(output),
            "priceWindows": len(windows), "metrics": metrics(output),
            "byMarket": {m: metrics([r for r in output if r["market"] == m])
                         for m in sorted({r["market"] for r in output})},
            "byEvent": {e: metrics([r for r in output if r["event"] == e])
                        for e in sorted({r["event"] for r in output})},
            "fits": dict(fits), "cacheHits": dict(hits), "fallbacks": dict(fallbacks),
            "reusedSealedPredictionPairs": len(output) * 2,
            "rows": output, "promotionAllowed": False, "independentlyVerified": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--replay-report", type=Path, required=True)
    parser.add_argument("--model", default="gemma4:e2b")
    args = parser.parse_args()
    root = args.data_dir.resolve()
    if args.replay_report.parent.resolve() != (root / "historical-experience-replay-v1").resolve():
        raise ValueError("Historical replay source required")
    prior = read_sealed(args.replay_report)
    if (prior["status"] != "HISTORICAL_REPLAY_COMPLETE"
            or prior["promotionAllowed"] is not False
            or prior["binding"]["protocol"] != "historical-replay-v1"):
        raise ValueError("Completed historical replay required")
    source = root / "hybrid-compute-lease-validation-v1"
    prices = root / "semantic-market-resolution-v2" / "expanded-adjusted-daily.csv"
    identities = read_sealed(root / "autonomous-market-experience-v2" / "cohort.json")["identities"]
    price_hash = sha(prices)
    report, records = completed_development(source, identities, price_hash, args.model)
    rows = materialize_rows(identities, source, prices, args.model, None, require_checkpoints=True)
    binding = prior["binding"]
    if (sha(prices) != price_hash or binding["pricesSha256"] != price_hash
            or binding["developmentReportSha256"] != report["recordSha256"]
            or binding["featureDigest"] != digest([r["recordSha256"] for r in records])
            or binding["rowsDigest"] != digest(rows)):
        raise ValueError("Historical input mismatch")
    out = root / POLICY
    out.mkdir(exist_ok=True)
    path = out / (digest([POLICY, prior["recordSha256"], binding]) + ".json")
    if path.exists():
        saved = read_sealed(path)
    else:
        with learning_reservation("market-aware-historical-research") as reservation:
            result = evaluate(rows, prior)
        saved = _sealed(path, {**result, "sourceSha256": prior["recordSha256"],
                               "policy": POLICY, "computeReservationId": reservation})
    print(json.dumps({k: v for k, v in saved.items() if k not in ("rows", "byMarket", "byEvent")}))
    print(json.dumps({"reportPath": str(path)}))


if __name__ == "__main__":
    main()
