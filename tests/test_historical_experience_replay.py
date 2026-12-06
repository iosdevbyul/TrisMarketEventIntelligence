from tris_market_event_intelligence.experience_weighted_model import weights


def test_replay_weight_variants():
    old = [{"articleId": i, "actualDirection": "UP"} for i in range(20)]
    new = [{"articleId": 100 + i, "actualDirection": "DOWN", "market": "XNYS",
            "symbol": str(i), "entryDay": "2026-01-01", "exitDay": "2026-01-02"}
           for i in range(30)]
    for cap in (0.1, 0.2, 0.3):
        w, info = weights(old, new, cap=cap, balance=False)
        assert abs(sum(w[20:]) - cap * sum(w[:20])) < 1e-9
        assert info["classFactors"] == {"UP": 1.0, "DOWN": 1.0}
    w, _ = weights(old, [], balance=False)
    assert w == [1.0] * 20
