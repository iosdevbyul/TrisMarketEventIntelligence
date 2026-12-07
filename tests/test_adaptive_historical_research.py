import pytest

from tris_market_event_intelligence.adaptive_historical_research_cli import (
    select_experiment,
    validate,
)


def test_candidate_validation():
    assert validate({"candidate": "ABSTAIN"}, {}) == "ABSTAIN"
    assert validate({"candidate": "LOW_WEIGHT"}, {"LOW_WEIGHT": {}}) == "LOW_WEIGHT"
    with pytest.raises(ValueError):
        validate({"candidate": "LOW_WEIGHT"}, {})
    with pytest.raises(ValueError):
        validate({"candidate": "ABSTAIN", "code": "anything"}, {})


def test_abstain_explores_without_misattribution():
    available = {"LOW_WEIGHT": {}, "NEUTRAL_20": {}}
    assert select_experiment("ABSTAIN", available) == ("NEUTRAL_20", "SYSTEM_EXPLORATION")
    assert select_experiment("LOW_WEIGHT", available) == ("LOW_WEIGHT", "GEMMA")
    assert select_experiment("ABSTAIN", {"LOW_WEIGHT": {}}) == (
        "LOW_WEIGHT", "SYSTEM_EXPLORATION",
    )
    with pytest.raises(ValueError):
        select_experiment("ABSTAIN", {})
