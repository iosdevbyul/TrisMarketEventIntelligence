"""Attribution must replay fixed models and conserve the observed A-to-B changes."""
from pathlib import Path

import pytest

from tris_market_event_intelligence import hybrid_feature_attribution_cli as attr
from tris_market_event_intelligence.hybrid_direction_model import FIELDS, LABELS
from tris_market_event_intelligence.hybrid_market_research_cli import materialize_rows
from tris_market_event_intelligence.hybrid_model_comparison import fit_softmax, fit_softmax_predictor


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

    target = row()
    predictions = evaluate([], targets=[target])["predictions"]
    attr.verify_rows([target], predictions)
    with pytest.raises(ValueError, match="population"):
        attr.verify_rows([target], predictions[:-1])
    altered = [{**r, "stockReturn": .03} for r in predictions]
    with pytest.raises(ValueError, match="source/outcome"):
        attr.verify_rows([target], altered)
