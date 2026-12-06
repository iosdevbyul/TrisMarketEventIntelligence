from datetime import UTC, datetime

import pytest

from tris_market_event_intelligence.experience_weighted_model import freeze, weights


def row(i, symbol="XLF", label="DOWN"):
    return {"articleId": i, "market": "XNYS", "symbol": symbol,
            "entryDay": "2026-12-03", "exitDay": "2026-12-04",
            "actualDirection": label}


def test_duplicate_windows_and_experience_mass_cap():
    old = [row(i, label="UP") for i in range(20)]
    new = [row(i + 100) for i in range(100)]
    w, info = weights(old, new)
    assert info["experiencePriceWindows"] == 1
    assert sum(w[20:]) <= 0.2 * sum(w[:20]) + 1e-10
    assert w[20] == pytest.approx(w[-1])
    assert len(w) == 120


def test_freeze_rejects_duplicate_experience():
    case = row(1)
    with pytest.raises(ValueError, match="Duplicate"):
        freeze([case, case], datetime(2026, 12, 3, tzinfo=UTC))


def test_freeze_excludes_unmatured_outcome():
    assert freeze([row(1)], datetime(2026, 12, 5, tzinfo=UTC))["rows"] == []
