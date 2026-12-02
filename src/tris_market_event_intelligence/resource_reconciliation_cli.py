"""Read-only reconciliation with retained TrisLocalAI coordinator diagnostics."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path

from tris_local_ai import Configuration
from tris_local_ai.coordinator import CoordinatorClient

from tris_market_event_intelligence.autonomous_runtime_validation import snapshot
from tris_market_event_intelligence.local_ai_adapter import CLIENT_ID


def journal_records(directory: Path, backups: int, ids: set[str]) -> dict:
    """Read only requested IDs from retained terminal records; fail on unstable reads."""
    paths = [directory / "diagnostics.jsonl"]
    paths.extend(directory / f"diagnostics.jsonl.{i}" for i in range(1, backups + 1))

    def inventory():
        result = {}
        for path in paths:
            if path.is_symlink():
                raise ValueError("Unsafe coordinator journal")
            if path.is_file():
                stat = path.stat()
                result[path] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        return result

    before = inventory()
    records = {}
    for path in before:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                request = row.get("request_id")
                if request not in ids:
                    continue
                if request in records and records[request] != row:
                    raise ValueError("Conflicting coordinator terminal records")
                records[request] = row
    if inventory() != before:
        raise ValueError("Coordinator journal changed during read; retry read-only audit")
    return records


def reconcile(inventory: dict, records: dict, status: dict) -> dict:
    live = {row["request_id"] for row in status["live"]}
    inference = set(inventory["requestIds"])
    compute = set(inventory["reservations"])
    if inference & compute:
        raise ValueError("Inference and compute IDs overlap")
    outcomes = {}
    for request in sorted(inference | compute):
        row = records.get(request)
        kind = "inference" if request in inference else "external_compute"
        if request in live:
            outcome = "STILL_LIVE"
        elif row is None:
            outcome = "NOT_IN_RETAINED_JOURNAL"
        elif (row.get("client") != CLIENT_ID or row.get("kind") != kind
              or (kind == "external_compute"
                  and row.get("workload") != "prospective-channel-forecast")):
            outcome = "IDENTITY_MISMATCH"
        elif row.get("state") != "completed" or row.get("error") is not None:
            outcome = "TERMINAL_NOT_SUCCESSFUL"
        elif row.get("finished") is None:
            outcome = "TERMINAL_EVIDENCE_INCOMPLETE"
        else:
            outcome = "COMPLETED" if kind == "inference" else "RELEASED"
        outcomes[request] = {"kind": kind, "status": outcome}
    healthy = not status["halted"] and not status["journal_error"]
    passed = (healthy and not inventory["issues"] and bool(compute)
              and all(r["status"] in {"COMPLETED", "RELEASED"} for r in outcomes.values()))
    return {
        "status": "RESOURCE_RECONCILIATION_PASSED" if passed else "RESOURCE_RECONCILIATION_INCOMPLETE",
        "coordinatorHealthy": healthy,
        "inferenceExpected": len(inference),
        "inferenceCompleted": sum(r["status"] == "COMPLETED" for r in outcomes.values()),
        "computeExpected": len(compute),
        "computeReleased": sum(r["status"] == "RELEASED" for r in outcomes.values()),
        "unresolved": {k: v for k, v in outcomes.items()
                       if v["status"] not in {"COMPLETED", "RELEASED"}},
        "inventoryIssues": inventory["issues"],
        "coordinatorLiveCount": len(live),
        "evidenceScope": "RETAINED_TERMINAL_JOURNAL_AND_CURRENT_STATUS",
        "promotionAllowed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_dir.resolve()
    state = root / "autonomous-continuous-learning-v1"
    # Read-only shared lock: do not create an engine or interrupt its owner.
    with (state / "engine.lock").open("r") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        observed = snapshot(root, state)
        config = Configuration.load()
        client = CoordinatorClient(config, client=CLIENT_ID)
        status = client.status()
        records = journal_records(
            config.state_dir, config.journal_backups,
            set(observed["requestIds"]) | set(observed["reservations"]),
        )
        report = reconcile(observed, records, status)
        print(json.dumps(report, ensure_ascii=False), flush=True)
        if report["status"] != "RESOURCE_RECONCILIATION_PASSED":
            raise SystemExit(2)


if __name__ == "__main__":
    main()
