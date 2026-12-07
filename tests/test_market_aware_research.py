import pytest

from tris_market_event_intelligence.market_aware_research_cli import blend, eligible, group


def test_market_group_and_minimum_support():
    assert group({"market": "XNAS"}, "MARKET") == ("US",)
    assert group({"market": "XNYS"}, "MARKET") == ("US",)
    assert group({"market": "XKRX", "event": "TRADE"}, "MARKET_EVENT") == ("XKRX", "TRADE")
    assert not eligible([{"articleId": 1, "actualDirection": "UP"}] * 30)
    rows = [{"articleId": i, "actualDirection": "UP" if i % 2 else "DOWN"} for i in range(20)]
    assert eligible(rows)


def test_blend_probabilities():
    a = {"probabilities": {"UP": 0.6, "DOWN": 0.3, "NEUTRAL": 0.1}}
    b = {"probabilities": {"UP": 0.1, "DOWN": 0.8, "NEUTRAL": 0.1}}
    result = blend(a, b, 0.5)
    assert result["prediction"] == "DOWN"
    assert sum(result["probabilities"].values()) == pytest.approx(1)
    with pytest.raises(ValueError):
        blend(a, b, 1.1)
