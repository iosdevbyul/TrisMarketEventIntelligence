"""Inspect actual sealed market feedback, not forecast accuracy guesses."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path

from tris_market_event_intelligence import autonomous_continuous_learning_cli as engine
from tris_market_event_intelligence.autonomous_runtime_validation import snapshot


def inspect(root: Path, state: Path) -> dict:
    observed = snapshot(root, state)
    if observed["issues"]:
        raise ValueError("Invalid research inventory")
    rows = {1: [], 5: []}
    pending = []
    for sha, metadata in sorted(observed["forecasts"].items()):
        path = root / metadata["run"]
        plan, forecast = engine.verify_run(path)
        identities = {i["articleId"]: i for i in plan["identities"]}
        reports = {r["recordSha256"]: r for r in (
            engine.read(p) for p in sorted(path.glob("evaluation-*.json"))
        )}
        seen = set()
        source = {}
        for article in forecast["articles"]:
            identity = identities[article["articleId"]]
            for pair in article["forecasts"]:
                inst = pair["instrument"]
                key = (article["articleId"], inst["symbol"], inst["market"])
                if key in source:
                    raise ValueError("Ambiguous forecast pair")
                source[key] = (identity, pair)
        for checkpoint in sorted((state / "feedback" / sha).glob("*.json")):
            record = engine.read(checkpoint)
            horizon = record["horizonSessions"]
            report = reports[record["evaluationSha256"]]
            expected = {engine.feedback_key(r): r
                        for r in engine.experience(forecast, report, horizon)}
            row = record["rows"][0]
            key = engine.feedback_key(row)
            if expected.get(key) != row or (horizon, key) in seen:
                raise ValueError("Feedback observation differs from sealed evaluation")
            seen.add((horizon, key))
            identity, pair = source[(row["articleId"], row["symbol"], row["market"])]
            rows[horizon].append({
                **row, "forecastSha256": sha, "evaluationSha256": record["evaluationSha256"],
                "publishedAt": identity["packet"]["publishedAt"],
                "bodySha256": identity["bodySha256"],
                "mappingKind": pair["instrument"]["mappingKind"],
                "feedbackSha256": record["recordSha256"],
                "sealedAt": forecast["sealedAt"],
                "AFeatures": pair["AFeatures"], "BFeatures": pair["BFeatures"],
            })
        pending.append({"run": path.name, "forecastSha256": sha, "pairs": metadata["pairs"],
                        "h1Scored": sum(h == 1 for h, _ in seen),
                        "h5Scored": sum(h == 5 for h, _ in seen)})
    pairs = sum(f["pairs"] for f in observed["forecasts"].values())
    return summarize(rows, pending, pairs)


def summarize(rows: dict, cohorts: list[dict], pairs: int) -> dict:
    metrics = {}
    for horizon, group in rows.items():
        n = len(group)
        a, b = (sum(r[k] for r in group) for k in ("aCorrect", "bCorrect"))
        metrics[str(horizon)] = {
            "observedPairs": n, "unscoredPairs": pairs - n,
            "articles": len({r["articleId"] for r in group}),
            "aCorrect": a, "bCorrect": b, "aWrong": n - a, "bWrong": n - b,
            "aAccuracy": a / n if n else None, "bAccuracy": b / n if n else None,
            "corrected": sum(r["bCorrect"] and not r["aCorrect"] for r in group),
            "regressed": sum(r["aCorrect"] and not r["bCorrect"] for r in group),
            "cases": group,
        }
    return {
        "status": "OBSERVED_MARKET_FEEDBACK" if any(rows.values()) else "NO_OBSERVED_MARKET_FEEDBACK",
        "forecastPairs": pairs, "cohorts": cohorts, "horizons": metrics,
        "scope": "FIRST_SCORED_V2_ABSOLUTE_LOGISTIC_PAIRS_ONLY",
        "promotionAllowed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_dir.resolve()
    state = root / engine.ENGINE
    with (state / "engine.lock").open("r") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        print(json.dumps(inspect(root, state), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
