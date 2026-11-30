"""Independent validation must never learn from its own outcomes."""
import argparse
import hashlib
from contextlib import contextmanager
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from tris_market_event_intelligence import independent_hybrid_validation_cli as independent
from tris_market_event_intelligence.experience_memory import digest
from tris_market_event_intelligence.historical_experience_abc_v2_cli import _sealed
from tris_market_event_intelligence.hybrid_direction_model import FIELDS
from tris_market_event_intelligence.hybrid_market_research_cli import MODELS, SYSTEM, evaluate
from tris_market_event_intelligence.independent_hybrid_validation_cli import (
    check_exposed,
    freeze_training,
    selection_coverage,
    split_check,
)
from tris_market_event_intelligence.local_ai_adapter import (
    APPROVED_OLLAMA_VERSION,
    approved_digest,
)


def identity(i, day):
    return {"articleId": i, "bodySha256": str(i),
            "packet": {"publishedAt": f"2025-01-{day:02d}T10:00:00+00:00"}}


def row(i, day, label):
    return {
        "articleId": i, "bodySha256": str(i),
        "publishedAt": f"2025-01-{day:02d}T10:00:00+00:00",
        "exitDay": f"2025-01-{day + 2:02d}", "horizonSessions": 1,
        "actualDirection": label, "relativeActualDirection": label,
        "event": "EARNINGS", "channel": "CASH_FLOW", "change": "INCREASE",
        "surprise": "UNKNOWN", "economicPressure": "POSITIVE",
        "mappingKind": "DIRECT_EQUITY", "market": "XNYS", "symbol": "ABC",
    }


def test_split_rejects_overlap_and_nonlater_articles():
    dev = [identity(1, 5)]
    split_check(dev, [identity(2, 6)])
    with pytest.raises(ValueError, match="overlapping"):
        split_check(dev, [identity(1, 6)])
    with pytest.raises(ValueError, match="overlapping"):
        split_check(dev, [{**identity(2, 6), "bodySha256": "1"}])
    with pytest.raises(ValueError, match="follow"):
        split_check(dev, [identity(2, 5)])


def test_validation_labels_never_enter_training():
    dev = [row(i, 1, "UP" if i % 2 else "DOWN") for i in range(20)]
    first = row(100, 10, "UP")
    second = row(101, 20, "UP")
    changed = {**first, "actualDirection": "DOWN", "relativeActualDirection": "DOWN"}
    original = evaluate(dev, targets=[first, second])
    altered = evaluate(dev, targets=[changed, second])
    for model in MODELS:
        for label in ("actualDirection", "relativeActualDirection"):
            a = [r for r in original["predictions"] if r["model"] == model and r["label"] == label]
            b = [r for r in altered["predictions"] if r["model"] == model and r["label"] == label]
            assert len(a) == len(b) == 2
            assert [r["probabilities"] for r in a] == [r["probabilities"] for r in b]
            assert all(r["trainingArticles"] == 20 for r in a + b)


def test_previously_exposed_ids_and_bodies_cannot_enter_holdout():
    exposed = [identity(367, 7), identity(21, 8), identity(49, 9)]
    with pytest.raises(ValueError, match="previously exposed"):
        check_exposed([identity(367, 10)], exposed)
    with pytest.raises(ValueError, match="bodySha256"):
        check_exposed([{**identity(999, 10), "bodySha256": "21"}], exposed)
    check_exposed([identity(999, 10)], exposed)


def test_fixed_maturity_does_not_expand_during_holdout():
    early = row(1, 1, "UP")
    late = row(2, 4, "DOWN")
    frozen = freeze_training([early, late], datetime(2025, 1, 7, tzinfo=UTC))
    assert frozen == [early]
    # The later row would mature on Jan 8, but it is not admitted mid-holdout.
    assert freeze_training([early, late], datetime(2025, 1, 10, tzinfo=UTC)) == [early, late]


def test_selection_coverage_includes_unselected_and_empty_articles():
    a = identity(1, 1)
    b = identity(2, 2)
    a["packet"]["instruments"] = [{"market": "XNYS", "symbol": "ABC"},
                                  {"market": "XNYS", "symbol": "DEF"}]
    b["packet"]["instruments"] = [{"market": "XNYS", "symbol": "ABC"}]
    result = selection_coverage([a, b], [row(1, 1, "UP"), row(1, 1, "UP")])
    assert result["candidateArticleInstrumentPairs"] == 3
    assert result["selectedPairs"] == 1
    assert result["unselectedPairs"] == 2
    assert result["articlesWithoutSelectedTargets"] == 1
    with pytest.raises(ValueError, match="outside frozen"):
        selection_coverage([a, b], [{**row(1, 1, "UP"), "symbol": "BAD"}])


def test_run_reuses_completed_baseline_and_freezes_new_cohort(tmp_path, monkeypatch):
    dev = [identity(i, 1) for i in range(1, 21)]
    validation = [identity(500, 10)]
    instrument = {"market": "XNYS", "symbol": "ABC"}
    model = "gemma4:e2b"
    for item in [*dev, *validation]:
        item["packet"]["instruments"] = [instrument]
    root = tmp_path
    mapping = root / "semantic-market-resolution-v2"
    mapping.mkdir()
    prices = mapping / "expanded-adjusted-daily.csv"
    prices.write_bytes(b"fixture prices")
    (mapping / "reviewed-alias-mappings.csv").write_bytes(b"fixture mappings")
    price_hash = hashlib.sha256(prices.read_bytes()).hexdigest()
    for name, items in (
        ("autonomous-market-experience-v1", [identity(600, 1)]),
        ("autonomous-market-experience-v2", dev),
        ("market-research-campaign-v1/validation", [identity(601, 2)]),
        ("tris-local-ai-compute-validation-v1", [identity(367, 3)]),
    ):
        directory = root / name
        directory.mkdir(parents=True)
        _sealed(directory / "cohort.json", {
            "config": {"pricesSha256": price_hash}, "identities": items,
        })
    source = root / "hybrid-compute-lease-validation-v1"
    source.mkdir()
    _sealed(source / "cohort.json", {
        "identities": dev, "model": model, "pricesSha256": price_hash,
        "featurePolicy": digest({"system": SYSTEM, "fields": FIELDS}),
    })
    provenance = [{
        "model": model, "model_digest": approved_digest(model),
        "ollama_version": APPROVED_OLLAMA_VERSION, "request_id": "fixture",
    }]
    hashes = []
    for item in dev:
        feature = _sealed(source / (digest(item) + ".features.json"), {
            "identity": item, "features": [{}], "inferenceProvenance": provenance,
        })
        hashes.append(feature["recordSha256"])
    _sealed(source / "report.json", {
        "status": "DEVELOPMENT_WALK_FORWARD_ONLY", "articles": len(dev),
        "trainingPerformed": True, "promotionAllowed": False, "featureRows": len(dev),
        "featureExtraction": {"failedArticles": 0}, "metrics": {},
        "predictions": [{"forecastSha256": value} for value in hashes],
    })
    monkeypatch.setattr(independent, "load_forecasts", Mock(return_value=[]))
    monkeypatch.setattr(independent, "load_experiences", Mock(return_value=[]))
    select = Mock(return_value=validation)
    monkeypatch.setattr(independent, "cohort", select)
    calls = []

    def materialize(items, out, price_path, requested_model, client):
        assert price_path == prices and requested_model == model
        calls.append(out.name)
        if items == dev:
            assert all((out / (digest(i) + ".features.json")).exists() for i in dev)
            return [row(i, 1, "UP" if i % 2 else "DOWN") for i in range(1, 21)]
        assert items == validation
        out.mkdir()
        _sealed(out / (digest(items[0]) + ".features.json"), {
            "identity": items[0], "features": [{}],
        })
        return [row(500, 10, "UP")]

    monkeypatch.setattr(independent, "materialize_rows", materialize)

    @contextmanager
    def reservation(workload):
        yield workload

    monkeypatch.setattr(independent, "learning_reservation", reservation)
    args = argparse.Namespace(
        data_dir=root, output_dir=root / "independent", limit=30, model=model,
        preflight=True, exclude_run=[],
    )
    client = Mock()
    result = independent.run(args, client)
    assert result["status"] == "PREFLIGHT_ONLY"
    assert not calls
    assert select.call_args.args[0].published_after == independent.published(dev[0])
    assert root / "tris-local-ai-compute-validation-v1" in select.call_args.args[0].exclude_run
    args.preflight = False
    result = independent.run(args, client)
    assert result["trainingPerformed"]
    assert result["fixedMaturedArticles"] == 20
    assert result["validationArticles"] == 1
    assert result["validationSelectionCoverage"]["selectedPairs"] == 1
    assert result["computeReservationIds"] == ["hybrid-validation", "hybrid-learning-curve"]
    assert calls == ["development", "validation"]
    assert select.call_count == 1
    repeated = independent.run(args, client)
    assert repeated["validationMetrics"] == result["validationMetrics"]
    assert calls == ["development", "validation"]
    assert select.call_count == 1
