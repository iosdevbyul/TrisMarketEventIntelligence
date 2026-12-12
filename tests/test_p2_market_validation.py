import json

import pytest

from tris_market_event_intelligence.p2_market_validation_cli import evaluate, packet_for


def test_market_packet_separates_economic_assessment() -> None:
    article = {
        "articleId": 1, "bodySha256": "a", "title": "Rates", "body": "Rates rise",
        "publishedAt": "2026-01-01T12:00:00+00:00",
    }
    record = {
        "body_sha256": "a", "published_at": article["publishedAt"],
        "summary_coverage": "COMPLETE", "summary": "Rates rise",
        "assessments": [{"target": "Banks", "direction": "NEGATIVE"}],
    }
    packet = packet_for(record, article, {})
    assert packet["economicAssessments"] == record["assessments"]
    assert packet["sourcePassages"] == [{"id": "SUMMARY", "text": "Rates rise"}]
    assert packet["instruments"]
    assert "prices" not in packet
    with pytest.raises(ValueError, match="Source identity"):
        packet_for(record, {**article, "bodySha256": "b"}, {})
    with pytest.raises(ValueError, match="Incomplete"):
        packet_for({**record, "summary_coverage": "PARTIAL"}, article, {})


def test_invalid_seal_rejected_before_price_read(tmp_path) -> None:
    seal = tmp_path / "sealed.json"
    seal.write_text(json.dumps({"records": [], "sha256": "invalid"}))
    with pytest.raises(ValueError, match="Seal integrity"):
        evaluate(seal, tmp_path / "missing.csv", tmp_path / "report.json")
