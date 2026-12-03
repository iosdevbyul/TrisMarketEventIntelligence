"""Audit bounded real learning cycles without accessing raw evaluation prices."""
from __future__ import annotations

import hashlib
from pathlib import Path

from tris_market_event_intelligence.autonomous_market_experience_cli import read_sealed
from tris_market_event_intelligence.experience_memory import digest


def snapshot(root: Path, state: Path) -> dict:
    """Observe only sealed research artifacts while the engine lock is held."""
    artifacts = {}
    identities = {}
    request_ids = {}
    forecasts = {}
    evaluations = {}
    memories = {}
    feedback = {}
    reservations = []
    checkpoints = []
    issues = []

    def load(path: Path) -> dict:
        if path.is_symlink() or not path.is_file():
            raise ValueError("Invalid runtime artifact: " + path.name)
        record = read_sealed(path)
        artifacts[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return record

    def provenance(record: dict, key: str, owner: str) -> None:
        for item in record.get(key, []):
            request = item.get("request_id")
            if not isinstance(request, str) or not request:
                issues.append("MISSING_REQUEST_ID")
                continue
            if request in request_ids:
                issues.append("DUPLICATE_CHECKPOINT_REQUEST_ID")
            request_ids[request] = {
                "owner": owner, "queueMs": item.get("queue_duration_ms"),
                "inferenceMs": item.get("inference_duration_ms"),
                "promptTokens": item.get("prompt_tokens"),
                "completionTokens": item.get("completion_tokens"),
            }

    load(state / "config.json")
    seed = root / "prospective-channel-validation-v1"
    batches = sorted((state / "batches").glob("batch-*"))
    if any(p.is_symlink() or not p.is_dir() for p in batches):
        raise ValueError("Invalid batch directory")
    active = []
    article_ids = set()
    body_hashes = set()
    for run in [seed, *batches]:
        name = str(run.relative_to(root))
        if run.is_symlink():
            raise ValueError("Symlink run prohibited")
        if run != seed:
            load(run / "batch.json")
        plan_path = run / "cohort.json"
        forecast_path = run / "forecast.json"
        feature_paths = sorted(run.glob("*.channel-features.json"))
        stage_paths = sorted(run.glob("*.baseline-stage.json"))
        if not plan_path.exists():
            if run == seed or forecast_path.exists() or feature_paths or stage_paths:
                raise ValueError("Missing cohort for existing run")
            active.append(name)
            continue
        plan = load(plan_path)
        rows = plan["identities"]
        identities[name] = len(rows)
        expected = {}
        for identity in rows:
            aid, body = identity["articleId"], identity["bodySha256"]
            if aid in article_ids or body in body_hashes:
                issues.append("DUPLICATE_COHORT_IDENTITY")
            article_ids.add(aid)
            body_hashes.add(body)
            expected[digest(identity) + ".channel-features.json"] = identity
        features = {}
        stages = {}
        for path in stage_paths:
            stage = load(path)
            filename = path.name.replace(".baseline-stage.json", ".channel-features.json")
            identity = expected.get(filename)
            if identity is None or stage["identity"] != identity:
                raise ValueError("Baseline stage identity mismatch")
            stages[filename] = stage
            if not (run / filename).exists():
                provenance(stage, "baselineProvenance", str(path.relative_to(root)))
        for path in feature_paths:
            record = load(path)
            identity = expected.get(path.name)
            if identity is None or record["identity"] != identity:
                raise ValueError("Feature identity mismatch")
            stage = stages.get(path.name)
            if stage is not None and any(stage[k] != record[k] for k in (
                "binding", "identity", "baseline", "baselineStatus", "baselineError",
                "baselineProvenance",
            )):
                raise ValueError("Final checkpoint does not preserve baseline stage")
            features[identity["articleId"]] = record["recordSha256"]
            owner = str(path.relative_to(root))
            checkpoints.append(owner)
            provenance(record, "baselineProvenance", owner)
            provenance(record, "channelProvenance", owner)
        if not forecast_path.exists():
            if run == seed:
                raise ValueError("Missing original seed forecast")
            active.append(name)
            continue
        forecast = load(forecast_path)
        if (forecast["cohortSha256"] != plan["recordSha256"]
                or forecast["evaluationPricesRead"] is not False
                or forecast["promotionAllowed"] is not False):
            raise ValueError("Invalid runtime forecast binding")
        observed = {r["articleId"]: r["featureRecordSha256"] for r in forecast["articles"]}
        if (len(observed) != len(forecast["articles"]) or observed != features
                or len(observed) != len(rows)):
            raise ValueError("Forecast checkpoint coverage mismatch")
        sha = forecast["recordSha256"]
        if sha in forecasts:
            raise ValueError("Duplicate forecast hash")
        forecasts[sha] = {
            "run": name, "articles": len(rows),
            "pairs": sum(len(r["forecasts"]) for r in forecast["articles"]),
            "sealedAt": forecast["sealedAt"],
        }
        reservation = forecast.get("computeReservationId")
        if not reservation or reservation in reservations:
            issues.append("MISSING_OR_REUSED_COMPUTE_RESERVATION")
        reservations.append(reservation)
        if (run / "candidate.json").exists():
            candidate = load(run / "candidate.json")
            if candidate["forecastSha256"] != sha:
                raise ValueError("Candidate forecast mismatch")
        for path in sorted(run.glob("evaluation-*.json")):
            report = load(path)
            if report["forecastSha256"] != sha:
                raise ValueError("Evaluation forecast mismatch")
            evaluations[report["recordSha256"]] = {
                "forecastSha256": sha, "status": report["status"],
            }
    for path in sorted((state / "experiences").glob("*.json")):
        memory = load(path)
        sha = memory["forecastSha256"]
        evaluation = evaluations.get(memory["evaluationSha256"])
        if (sha not in forecasts or path.stem != sha or not evaluation
                or evaluation["forecastSha256"] != sha
                or evaluation["status"] == "FORWARD_EVALUATION_PENDING"
                or memory["promotionAllowed"] is not False):
            raise ValueError("Experience evaluation mismatch")
        memories[sha] = len(memory["rows"])
    for path in sorted((state / "feedback").glob("*/*.json")):
        record = load(path)
        sha = record["forecastSha256"]
        evaluation = evaluations.get(record["evaluationSha256"])
        horizon = record["horizonSessions"]
        if (sha not in forecasts or path.parent.name != sha or not evaluation
                or evaluation["forecastSha256"] != sha or horizon not in (1, 5)
                or len(record["rows"]) != 1 or record["promotionAllowed"] is not False):
            raise ValueError("Horizon feedback binding mismatch")
        row = record["rows"][0]
        key = digest([row["articleId"], row["symbol"], row["market"]])
        if path.name != f"h{horizon}-{key}.json":
            raise ValueError("Horizon feedback identity mismatch")
        feedback[str(path.relative_to(root))] = horizon
    for path in sorted((state / "feedback-prices").glob("*/attempt.json")):
        load(path)
    for path in sorted((state / "hypotheses").glob("*.json")):
        record = load(path)
        provenance(record, "inferenceProvenance", str(path.relative_to(root)))
    for path in sorted((state / "cycles").glob("*.json")):
        load(path)
    if len(active) > 1:
        issues.append("MULTIPLE_ACTIVE_BATCHES")
    return {
        "artifacts": artifacts, "identities": identities, "requestIds": request_ids,
        "forecasts": forecasts, "evaluations": evaluations, "memories": memories,
        "reservations": reservations, "checkpoints": checkpoints, "activeBatches": active,
        "feedback": feedback,
        "issues": sorted(set(issues)),
    }


def compare(before: dict, after: dict, result: dict) -> dict:
    """Report actual new sealed evidence, never infer calls from feature log lines."""
    issues = set(before["issues"]) | set(after["issues"])
    changed = sorted(
        name for name, sha in before["artifacts"].items()
        if after["artifacts"].get(name) != sha
    )
    if changed:
        issues.add("EXISTING_ARTIFACT_CHANGED")
    new_requests = sorted(set(after["requestIds"]) - set(before["requestIds"]))
    new_forecasts = sorted(set(after["forecasts"]) - set(before["forecasts"]))
    new_checkpoints = sorted(set(after["checkpoints"]) - set(before["checkpoints"]))
    new_memories = sorted(set(after["memories"]) - set(before["memories"]))
    new_feedback = set(after["feedback"]) - set(before["feedback"])
    if len(new_forecasts) > 1:
        issues.add("MULTIPLE_NEW_FORECASTS")
    if (result["forecast"]["status"] == "NO_RECENT_ELIGIBLE_ARTICLES"
            and (new_forecasts or new_checkpoints)):
        issues.add("UNEXPECTED_EMPTY_CYCLE_WORK")
    if (result["forecast"]["status"] == "LOCAL_FORWARD_FORECASTS_SEALED"
            and result["forecast"]["recordSha256"] not in after["forecasts"]):
        issues.add("UNBOUND_CYCLE_FORECAST")
    if result["promotionAllowed"] or result["continuousServiceActivated"]:
        issues.add("UNAUTHORIZED_ACTIVATION")
    return {
        "status": "RUNTIME_CHECKS_PASSED" if not issues else "RUNTIME_CHECKS_FAILED",
        "issues": sorted(issues), "changedExistingArtifacts": changed,
        "preservedArtifacts": len(before["artifacts"]) - len(changed),
        "newArtifacts": len(set(after["artifacts"]) - set(before["artifacts"])),
        "newFeatureCheckpoints": len(new_checkpoints),
        "preservedFeatureCheckpoints": len(set(before["checkpoints"]) & set(after["checkpoints"])),
        "newSealedInferenceRequests": len(new_requests),
        "newInferenceEvidence": {r: after["requestIds"][r] for r in new_requests},
        "newForecasts": {sha: after["forecasts"][sha] for sha in new_forecasts},
        "totalForecastArticles": sum(f["articles"] for f in after["forecasts"].values()),
        "totalForecastPairs": sum(f["pairs"] for f in after["forecasts"].values()),
        "newComputeReservations": [
            r for r in after["reservations"] if r not in before["reservations"]
        ],
        "newExperienceCohorts": len(new_memories),
        "newExperienceRows": sum(after["memories"][sha] for sha in new_memories),
        "pendingForecastCohorts": len(set(after["forecasts"]) - set(after["memories"])),
        "newHorizonFeedbackRows": {str(h): sum(after["feedback"][p] == h for p in new_feedback)
                                   for h in (1, 5)},
        "totalHorizonFeedbackRows": {str(h): sum(v == h for v in after["feedback"].values())
                                     for h in (1, 5)},
        "activeBatches": after["activeBatches"],
        "collection": result["collection"]["jobs"], "evaluation": result["evaluation"],
        "forecastStatus": result["forecast"]["status"],
        "inferenceEvidenceScope": "SEALED_CHECKPOINTS_ONLY_NOT_COORDINATOR_JOURNAL",
        "promotionAllowed": False, "continuousServiceActivated": False,
    }
