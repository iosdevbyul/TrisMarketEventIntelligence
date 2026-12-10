import hashlib
import json

import pytest
from pydantic import ValidationError

from tris_market_event_intelligence.economic_impact import Assessment, Reference, score


def assessment() -> Assessment:
    return Assessment(
        target="Equities", has_impact=True, magnitude="MEDIUM",
        direction="NEGATIVE", mechanism="Funding costs", evidence_id="E1",
    )


def reference() -> Reference:
    return Reference(
        article_id=1, body_sha256="a" * 64, assessment=assessment(),
        status="VERIFIED", reviewer="Independent reviewer",
        rationale="Reviewed economic mechanism", rubric_version="economic-v1",
    )


def test_exact_match() -> None:
    assert all(score(assessment(), reference()).values())


def test_missing_prediction_is_failure() -> None:
    assert not any(score(None, reference()).values())


def test_draft_cannot_be_scored() -> None:
    ref = reference().model_copy(update={"status": "DRAFT"})
    with pytest.raises(ValueError, match="Independent review"):
        score(assessment(), ref)


def test_unknown_is_not_no_impact() -> None:
    prediction = Assessment(
        target="Equities", has_impact=None, magnitude=None,
        direction=None, mechanism="Insufficient evidence", evidence_id="E1",
    )
    assert score(prediction, reference())["impact"] is False


def test_no_impact_cannot_have_direction() -> None:
    with pytest.raises(ValidationError):
        Assessment(
            target="Equities", has_impact=False, magnitude=None,
            direction="NEGATIVE", mechanism="None", evidence_id="E1",
        )


def test_select_draft_articles_pins_article_and_hash(tmp_path) -> None:
    from tris_market_event_intelligence.economic_impact_cli import select_draft_articles

    body = "The Committee decided to raise the target range for the federal funds rate."
    source_hash = hashlib.sha256(body.encode()).hexdigest()
    article = {"articleId": 42, "bodySha256": source_hash, "body": body}
    draft = reference().model_copy(update={
        "article_id": 42, "body_sha256": source_hash, "status": "DRAFT",
        "reviewer": "",
    })
    path = tmp_path / "drafts.json"
    path.write_text(json.dumps([draft.model_dump()]), encoding="utf-8")
    assert select_draft_articles([article], path) == [article]
    path.write_text(json.dumps([draft.model_copy(update={
        "body_sha256": "b" * 64,
    }).model_dump()]), encoding="utf-8")
    with pytest.raises(ValueError, match="hash changed"):
        select_draft_articles([article], path)


def test_empty_drafts_prevent_wasted_inference(tmp_path) -> None:
    from tris_market_event_intelligence.economic_impact_cli import select_draft_articles

    path = tmp_path / "drafts.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="No draft candidates"):
        select_draft_articles([], path)


def test_inspect_distinguishes_sealing_from_validity(tmp_path) -> None:
    from tris_market_event_intelligence.economic_impact_cli import digest, inspection

    a = {"article_id": 1, "assessments": [], "error": "ValidationError"}
    b = {"article_id": 2, "assessments": []}
    raw_a = json.dumps(a).encode()
    raw_b = json.dumps(b).encode()
    (tmp_path / "1.json").write_bytes(raw_a)
    (tmp_path / "2.json").write_bytes(raw_b)
    (tmp_path / "manifest.json").write_text(json.dumps({
        "1.json": digest(raw_a), "2.json": digest(raw_b),
    }), encoding="utf-8")
    report = inspection(tmp_path)
    assert report["sealed_records"] == 2
    assert report["valid_analyses"] == 1
    assert report["invalid_analyses"] == 1
    assert report["no_target_articles"] == 1
    (tmp_path / "2.json").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        inspection(tmp_path)
