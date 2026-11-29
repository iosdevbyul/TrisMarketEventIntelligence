"""CPU reservation boundary and no false completion on failure."""
from contextlib import contextmanager

import pytest

from tris_market_event_intelligence import compute_coordination


def test_reservation_covers_only_work(monkeypatch):
    events = []

    class FakeClient:
        @contextmanager
        def reserve_compute(self, workload):
            events.append(("grant", workload))
            yield "reservation-id"
            events.append(("release", workload))

    monkeypatch.setattr(compute_coordination, "compute_client", FakeClient)
    events.append(("inference", "before"))
    with compute_coordination.learning_reservation("hybrid") as identifier:
        assert identifier == "reservation-id"
        events.append(("training", "hybrid"))
    events.append(("inference", "after"))
    assert events == [
        ("inference", "before"), ("grant", "hybrid"), ("training", "hybrid"),
        ("release", "hybrid"), ("inference", "after"),
    ]


def test_reservation_does_not_assert_completion_on_exception(monkeypatch):
    events = []

    class FakeClient:
        @contextmanager
        def reserve_compute(self, workload):
            events.append("grant")
            yield "reservation-id"
            events.append("release")

    monkeypatch.setattr(compute_coordination, "compute_client", FakeClient)
    with pytest.raises(ValueError), compute_coordination.learning_reservation("hybrid"):
        raise ValueError("fixture")
    assert events == ["grant"]
