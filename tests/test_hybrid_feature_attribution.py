"""Attribution must replay fixed models and conserve the observed A-to-B changes."""
from pathlib import Path

import pytest

from tris_market_event_intelligence import hybrid_feature_attribution_cli as attr
from tris_market_event_intelligence.hybrid_direction_model import FIELDS, LABELS
from tris_market_event_intelligence.hybrid_market_research_cli import materialize_rows
from tris_market_event_intelligence.hybrid_model_comparison import (
    fit_softmax,
    fit_softmax_predictor,
)


def row(article=1, **kwargs):
    return {
        "articleId": article, "bodySha256": str(article), "market": "XNYS", "symbol": "ABC",
        "mappingKind": "DIRECT_EQUITY", "horizonSessions": 1, "label": "actualDirection",
        "model": "LOGISTIC_REGRESSION", "actualDirection": "UP", "relativeActualDirection": "UP",
        "publishedAt": "2025-02-01T12:00:00+00:00", "entryDay": "2025-01-31",
        "exitDay": "2025-02-03", "stockReturn": .02, "benchmarkReturn": .01,
        "excessReturn": .01, "forecastSha256": "sealed", "trainingArticles": 20,
        **{f: allowed[0] for f, allowed in FIELDS.items()}, **kwargs,
    }


def interaction_predict(target):
    changed = target["event"] == "GROWTH" and target["economicPressure"] == "NEGATIVE"
    return {"prediction": "UP" if changed else "DOWN", "trainingRows": 20,
            "probabilities": {"UP": .8 if changed else .2, "DOWN": .1 if changed else .7,
                              "NEUTRAL": .1}}


def test_exact_interaction_split_and_conservation():
    a = row()
    b = row(event="GROWTH", economicPressure="NEGATIVE")
    a.update(interaction_predict(a))
    b.update(interaction_predict(b))
    case = attr.transition(a, b, interaction_predict)
    assert case["subsetEvaluations"] == 4
    assert case["correctDelta"] == 1
    for field in ("event", "economicPressure"):
        stats = case["fields"][field]
        assert stats["correctness"] == .5
        assert stats["aloneCorrectness"] == 0
        assert stats["lastCorrectness"] == 1
        assert stats["trueProbability"] == pytest.approx(.3)
    assert attr.aggregate([case])["fields"]["event"]["accuracyContribution"] == .5


def test_unchanged_endpoint_and_replay_failure():
    a = row()
    a.update(interaction_predict(a))
    case = attr.transition(a, dict(a), interaction_predict)
    assert case["fields"] == {} and case["subsetEvaluations"] == 1
    with pytest.raises(ValueError, match="did not reproduce"):
        attr.transition(a, {**a, "prediction": "UP"}, interaction_predict)


def test_separate_selection_effect():
    a = row()
    a.update(interaction_predict(a))
    b = row(event="GROWTH", economicPressure="NEGATIVE")
    b.update(interaction_predict(b))
    extra_a = {**b, "symbol": "OTHER"}
    result = attr.selection_decomposition([a, extra_a], [b])[attr.PRIMARY]
    assert result["matchedCorrectDelta"] == 1
    assert result["selectionCorrectDelta"] == -1
    assert result["allSelectedCorrectDelta"] == 0


def test_missing_checkpoint_never_infers(tmp_path: Path):
    identity = {"articleId": 1, "bodySha256": "body", "packet": {}}
    with pytest.raises(ValueError, match="inference prohibited"):
        materialize_rows([identity], tmp_path, tmp_path / "prices.csv", "gemma4:e2b", None,
                         require_checkpoints=True)
    assert list(tmp_path.iterdir()) == []


def test_reusable_fit_and_full_attribution_replay():
    from tris_market_event_intelligence.hybrid_market_research_cli import evaluate

    train = []
    for i in range(20):
        label = "UP" if i % 2 else "DOWN"
        train.append(row(
            i + 10, actualDirection=label, relativeActualDirection=label,
            economicPressure="POSITIVE" if i % 2 else "NEGATIVE",
            publishedAt="2025-01-01T12:00:00+00:00", exitDay="2025-01-03",
        ))
    a, b = row(), row(economicPressure="NEGATIVE")
    predictor = fit_softmax_predictor(train, "actualDirection")
    assert predictor(a) == fit_softmax(train, a, "actualDirection")
    assert predictor(b) == fit_softmax(train, b, "actualDirection")
    original_a = evaluate(train, targets=[a])["predictions"]
    original_b = evaluate(train, targets=[b])["predictions"]
    result = attr.attribution(train, original_a, original_b)
    assert result["compute"]["logisticFits"] == 2
    for model in attr.LEARNED:
        key = f"1d:actualDirection:{model}"
        assert result["comparisons"][key]["matchedCount"] == 1
        assert result["comparisons"][key]["fields"]["economicPressure"]["changedPairs"] == 1
    assert sum(predictor(a)["probabilities"][d] for d in LABELS) == pytest.approx(1)


def test_research_screen_does_not_count_repeated_article_as_independent():
    a = row()
    b = row(event="GROWTH", economicPressure="NEGATIVE")
    a.update(interaction_predict(a))
    b.update(interaction_predict(b))
    case = attr.transition(a, b, interaction_predict)
    aggregate = attr.aggregate([case] * 10)
    result = attr.research_experience(
        {"comparisons": {attr.PRIMARY: aggregate}},
        {attr.PRIMARY: {"allSelectedCorrectDelta": 10}},
        [{"articleId": 1, "bodySha256": "1"}],
    )
    assert all(e["researchStatus"] == "INSUFFICIENT_OR_MIXED" for e in result["evidence"])
    assert result["promotionAllowed"] is False and result["executablePolicy"] is False


def test_reconstructed_rows_reject_missing_prediction_or_changed_outcome():
    from tris_market_event_intelligence.hybrid_market_research_cli import evaluate

    target = {k: v for k, v in row().items() if k not in {"label", "model", "trainingArticles"}}
    predictions = evaluate([], targets=[target])["predictions"]
    attr.verify_rows([target], predictions)
    with pytest.raises(ValueError, match="population"):
        attr.verify_rows([target], predictions[:-1])
    altered = [{**r, "stockReturn": .03} for r in predictions]
    with pytest.raises(ValueError, match="source/outcome"):
        attr.verify_rows([target], altered)


def test_actual_report_reconstruction_and_read_only_replay(tmp_path, monkeypatch):
    """Exercise the CLI with sealed fixture artifacts and real price/model arithmetic."""
    import argparse
    import csv
    import json
    from contextlib import contextmanager

    from tris_market_event_intelligence.autonomous_market_experience_cli import read_sealed
    from tris_market_event_intelligence.experience_guided_hybrid_ab_cli import BASE
    from tris_market_event_intelligence.experience_memory import digest
    from tris_market_event_intelligence.historical_experience_abc_v2_cli import _sealed
    from tris_market_event_intelligence.hybrid_market_research_cli import (
        evaluate,
        extraction_coverage,
    )

    model = "gemma4:e2b"
    root = tmp_path
    mapping = root / "semantic-market-resolution-v2"
    mapping.mkdir()
    mappings = mapping / "reviewed-alias-mappings.csv"
    mappings.write_text("target,market,symbol,benchmark,verified_at\n"
                        "Issuer A,XNYS,ABC,SPY,2025-01-01T00:00:00+00:00\n"
                        "Issuer B,XNYS,DEF,SPY,2025-01-01T00:00:00+00:00\n")
    prices = mapping / "expanded-adjusted-daily.csv"
    eval_prices = root / "evaluation.csv"

    def write_prices(path, days):
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["symbol", "date", "adjusted_close", "source"])
            for symbol, change in (("ABC", 1), ("DEF", -1), ("SPY", 0)):
                for i, day in enumerate(days):
                    writer.writerow([symbol, f"2025-01-{day:02d}", 100 + i * change,
                                     "Yahoo Finance via yfinance; daily auto_adjust=True"])

    write_prices(prices, [3, 7, 8, 9, 10, 13])
    write_prices(eval_prices, [17, 21, 22, 23, 24, 27])
    symbols = {"ABC", "DEF", "SPY"} | {
        s for _, symbol, benchmark, _ in BASE.values() for s in (symbol, benchmark)
    }
    eval_manifest = eval_prices.with_name(eval_prices.name + ".manifest.json")
    eval_manifest.write_text(json.dumps({
        "schemaVersion": "market_price_collection_v1", "provider": "Yahoo Finance via yfinance",
        "adjustment": "yfinance history(auto_adjust=True) Close", "pointInTimeArchive": False,
        "includesResearchUniverse": True, "outputSha256": attr.sha(eval_prices),
        "mappingsSha256": attr.sha(mappings), "requestedSymbols": sorted(symbols),
        "missingSymbols": sorted(symbols - {"ABC", "DEF", "SPY"}), "priceRows": 18,
        "periodStartInclusive": "2025-01-15", "periodEndExclusive": "2025-02-01",
        "retrievedAt": "2025-02-01T12:00:00+00:00",
    }))
    provenance = [{"model": model, "model_digest": attr.approved_digest(model),
                   "ollama_version": attr.APPROVED_OLLAMA_VERSION, "request_id": "fixture"}]

    def identity(i, day, symbol):
        return {
            "articleId": i, "bodySha256": str(i), "model": model, "version": 1,
            "packet": {
                "title": "Economic article", "publishedAt": f"2025-01-{day:02d}T12:00:00+00:00",
                "sourcePassages": [{"id": "E1", "text": "Economic facts."}],
                "instruments": [{"id": "M1", "name": "Issuer", "market": "XNYS",
                                 "symbol": symbol, "benchmark": "SPY", "mappingKind": "DIRECT_EQUITY"}],
            },
        }

    def artifact(directory, item, pressure, **extra):
        return _sealed(directory / (digest(item) + ".features.json"), {
            "identity": item, "generatedAt": "2025-02-01T12:00:00+00:00",
            "repairPolicy": "keyed-instrument-v1", "inferenceProvenance": provenance,
            "features": [{**{f: allowed[0] for f, allowed in FIELDS.items()},
                          "economicPressure": pressure, "instrument": item["packet"]["instruments"][0],
                          "evidenceQuote": "Economic facts."}], **extra,
        })

    dev = [identity(i, 6, "ABC" if i % 2 else "DEF") for i in range(1, 21)]
    dev_dir = root / "autonomous-market-experience-v2"
    dev_dir.mkdir()
    _sealed(dev_dir / "cohort.json", {"identities": dev})
    completed = root / "hybrid-compute-lease-validation-v1"
    completed.mkdir()
    feature_policy = digest({"system": attr.SYSTEM, "fields": FIELDS})
    _sealed(completed / "cohort.json", {
        "identities": dev, "pricesSha256": attr.sha(prices),
        "model": model, "featurePolicy": feature_policy,
    })
    records = [artifact(completed, item, "POSITIVE" if item["articleId"] % 2 else "NEGATIVE")
               for item in dev]
    dev_report = _sealed(completed / "report.json", {
        "status": "DEVELOPMENT_WALK_FORWARD_ONLY", "articles": 20, "trainingPerformed": True,
        "featureExtraction": {"failedArticles": 0}, "promotionAllowed": False, "featureRows": 20,
        "predictions": [{"forecastSha256": r["recordSha256"]} for r in records],
    })
    source = root / "ab"
    source.mkdir()
    target = identity(100, 20, "ABC")
    guidance = "Assess pressure for the particular instrument, not generic sentiment."
    manifest = _sealed(source / "cohort.json", {
        "identities": [target], "config": {
            "evaluationPolicy": attr.AB_POLICY, "model": model,
            "modelDigest": attr.approved_digest(model), "ollamaVersion": attr.APPROVED_OLLAMA_VERSION,
            "featurePolicy": feature_policy, "candidatePolicySha256": "candidate",
            "developmentPricesSha256": attr.sha(prices), "mappingsSha256": attr.sha(mappings),
            "pricesSha256": attr.sha(eval_prices),
            "evaluationPriceManifestSha256": attr.sha(eval_manifest),
            "developmentReportSha256": dev_report["recordSha256"],
            "developmentFeatureDigest": digest([r["recordSha256"] for r in records]),
        },
    })
    fixed = attr.freeze_training(
        materialize_rows(dev, completed, prices, model, None, require_checkpoints=True),
        attr.published(target),
    )
    arms, coverage = {}, {}
    for arm, pressure in (("A", "NEGATIVE"), ("B", "POSITIVE")):
        directory = source / arm
        directory.mkdir()
        artifact(directory, target, pressure, arm=arm, candidatePolicySha256="candidate",
                 experimentBinding=digest([manifest["recordSha256"], arm,
                                           guidance if arm == "B" else "", digest(target), model]))
        rows = materialize_rows([target], directory, eval_prices, model, None, require_checkpoints=True)
        arms[arm] = evaluate(fixed, targets=rows)
        coverage[arm] = extraction_coverage([target], directory)
    matched = attr.compare([target], arms["A"]["predictions"], arms["B"]["predictions"])
    report = _sealed(source / "report.json", {
        "status": "HISTORICAL_AB_COMPARISON", "promotionAllowed": False,
        "cohortSha256": manifest["recordSha256"], "candidatePolicySha256": "candidate",
        "primaryComparison": attr.PRIMARY, "guidance": [guidance],
        "trainingCutoff": attr.published(target).isoformat(), "fixedTrainingDigest": digest(fixed),
        "fixedMaturedRows": len(fixed), "fixedMaturedArticles": 20,
        "arms": arms, "featureExtraction": coverage, "matchedComparisons": matched,
    })

    @contextmanager
    def reservation(_workload):
        yield "fixture-reservation"

    monkeypatch.setattr(attr, "learning_reservation", reservation)
    args = argparse.Namespace(data_dir=root, run=source, evaluation_prices=eval_prices,
                              output_dir=root / "attribution")
    before = {p: p.read_bytes() for p in [*source.rglob("*.json"), *completed.rglob("*.json"), prices, eval_prices]}
    result = attr.run(args)
    assert result["status"] == "RETROSPECTIVE_ATTRIBUTION_COMPLETE"
    assert result["gemmaRequests"] == 0
    assert result["compute"]["logisticFits"] == 4
    assert result["sourceReportSha256"] == report["recordSha256"]
    assert result["comparisons"][attr.PRIMARY]["matchedCount"] == 1
    assert read_sealed(args.output_dir / "attribution-experience.json")["executablePolicy"] is False
    assert attr.run(args) == result
    assert all(p.read_bytes() == content for p, content in before.items())
