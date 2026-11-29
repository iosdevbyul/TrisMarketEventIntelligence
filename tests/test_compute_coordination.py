"""Lease contract, cooperative budget and release behavior without a service."""
from contextlib import contextmanager
from time import monotonic

import pytest
from tris_local_ai import ComputeLease, CoordinatorUnavailable, InvalidRequest

from tris_market_event_intelligence import compute_coordination


def test_reservation_covers_only_work(monkeypatch):
    events = []

    class FakeClient:
        @contextmanager
        def reserve_compute_lease(self, workload):
            events.append(("grant", workload))
            yield ComputeLease("reservation-id", workload, 120, monotonic() + 120)
            events.append(("release", workload))

    monkeypatch.setattr(compute_coordination, "compute_client", FakeClient)
    events.append(("inference", "before"))
    with compute_coordination.learning_reservation("hybrid") as identifier:
        assert identifier == "reservation-id"
        compute_coordination.check_learning_budget(10)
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
        def reserve_compute_lease(self, workload):
            events.append("grant")
            yield ComputeLease("reservation-id", workload, 120, monotonic() + 120)
            events.append("release")

    monkeypatch.setattr(compute_coordination, "compute_client", FakeClient)
    with pytest.raises(ValueError), compute_coordination.learning_reservation("hybrid"):
        raise ValueError("fixture")
    assert events == ["grant"]


def test_insufficient_grant_never_starts_work_and_releases(monkeypatch):
    events = []

    class FakeClient:
        @contextmanager
        def reserve_compute_lease(self, workload):
            events.append("grant")
            yield ComputeLease("short", workload, 10, monotonic() + 10)
            events.append("release")

    monkeypatch.setattr(compute_coordination, "compute_client", FakeClient)
    with (
        pytest.raises(compute_coordination.ComputeBudgetExceeded),
        compute_coordination.learning_reservation("hybrid"),
    ):
        events.append("work")
    assert events == ["grant", "release"]


@pytest.mark.parametrize("remaining, expected", [(5, ["grant", "release"]), (0, ["grant"])])
def test_budget_stop_distinguishes_valid_and_expired_lease(monkeypatch, remaining, expected):
    events = []

    class FakeLease:
        request_id = "lease"
        seconds = 120

        def remaining_seconds(self):
            return self.seconds

        @property
        def expired(self):
            return self.seconds <= 0

    lease = FakeLease()

    class FakeClient:
        @contextmanager
        def reserve_compute_lease(self, workload):
            events.append("grant")
            yield lease
            events.append("release")

    monkeypatch.setattr(compute_coordination, "compute_client", FakeClient)
    with (
        pytest.raises(compute_coordination.ComputeBudgetExceeded),
        compute_coordination.learning_reservation("hybrid"),
    ):
        lease.seconds = remaining
        compute_coordination.check_learning_budget()
    assert events == expected
    # The scope must reset even after a failed release or expiry.
    compute_coordination.check_learning_budget(1000)


def test_fit_estimate_cannot_start_without_budget(monkeypatch):
    from tris_market_event_intelligence.hybrid_model_comparison import fit_softmax

    class FakeClient:
        @contextmanager
        def reserve_compute_lease(self, workload):
            yield ComputeLease("lease", workload, 16, monotonic() + 16)

    monkeypatch.setattr(compute_coordination, "compute_client", FakeClient)
    # Invalid feature payload deliberately proves the budget check occurs before encoding.
    training = [{"articleId": i, "actual": "UP" if i % 2 else "DOWN"} for i in range(300)]
    with (
        pytest.raises(compute_coordination.ComputeBudgetExceeded),
        compute_coordination.learning_reservation("hybrid"),
    ):
        fit_softmax(training, {}, "actual")


@pytest.mark.parametrize("error", [InvalidRequest("no capability"), CoordinatorUnavailable("unknown")])
def test_grant_error_never_retries_or_falls_back(monkeypatch, error):
    calls = []

    class FakeClient:
        @contextmanager
        def reserve_compute_lease(self, workload):
            calls.append(workload)
            raise error
            yield  # pragma: no cover

    monkeypatch.setattr(compute_coordination, "compute_client", FakeClient)
    with pytest.raises(type(error)), compute_coordination.learning_reservation("hybrid"):
        pytest.fail("No grant")
    assert calls == ["hybrid"]


def test_release_error_is_propagated_without_retry(monkeypatch):
    calls = []

    class FakeClient:
        @contextmanager
        def reserve_compute_lease(self, workload):
            calls.append("grant")
            yield ComputeLease("lease", workload, 120, monotonic() + 120)
            calls.append("release")
            raise CoordinatorUnavailable("release unknown")

    monkeypatch.setattr(compute_coordination, "compute_client", FakeClient)
    with pytest.raises(CoordinatorUnavailable), compute_coordination.learning_reservation("hybrid"):
        calls.append("work")
    assert calls == ["grant", "work", "release"]
