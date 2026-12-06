import pytest

from tris_market_event_intelligence.adaptive_historical_research_cli import validate


def test_candidate_validation():
    assert validate({"candidate": "ABSTAIN"}, {}) == "ABSTAIN"
    assert validate({"candidate": "LOW_WEIGHT"}, {"LOW_WEIGHT": {}}) == "LOW_WEIGHT"
    with pytest.raises(ValueError):
        validate({"candidate": "LOW_WEIGHT"}, {})
    with pytest.raises(ValueError):
        validate({"candidate": "ABSTAIN", "code": "anything"}, {})
