"""Cooperative lease budget for synchronous hybrid learning, not AI inference."""
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from math import isfinite

from tris_local_ai import ComputeLease, Configuration
from tris_local_ai.coordinator import CoordinatorClient

from tris_market_event_intelligence.local_ai_adapter import CLIENT_ID

# Reserve time for unwinding synchronous work and the upstream release handshake
# (which has its own 10-second socket timeout). These are conservative initial
# budgeting policies, not measured runtime bounds or a guarantee of ownership.
RELEASE_MARGIN_SECONDS = 15.0
FIT_ROW_EPOCH_SECONDS = 0.0001
_ACTIVE_LEASE: ContextVar[ComputeLease | None] = ContextVar("learning_lease", default=None)


class ComputeBudgetExceeded(RuntimeError):
    """The learning operation stopped without a publishable result."""


def compute_client() -> CoordinatorClient:
    return CoordinatorClient(Configuration.load(), client=CLIENT_ID)


def check_learning_budget(required_seconds: float = 0.0) -> None:
    if not isfinite(required_seconds) or required_seconds < 0:
        raise ValueError("Invalid learning time budget")
    lease = _ACTIVE_LEASE.get()
    if lease is None:
        # Keep pure model functions usable independently and in unit tests.
        return
    remaining = lease.remaining_seconds()
    if lease.expired or not isfinite(remaining) or remaining <= RELEASE_MARGIN_SECONDS + required_seconds:
        raise ComputeBudgetExceeded("COMPUTE_LEASE_INSUFFICIENT_TIME")


@contextmanager
def learning_reservation(workload: str) -> Iterator[str]:
    """Use the server-issued deadline; never retry a grant or uncertain release."""
    if _ACTIVE_LEASE.get() is not None:
        raise RuntimeError("Nested learning reservation")
    aborted: ComputeBudgetExceeded | None = None
    with compute_client().reserve_compute_lease(workload) as lease:
        token = _ACTIVE_LEASE.set(lease)
        try:
            try:
                check_learning_budget()
                yield lease.request_id
                check_learning_budget()
            except ComputeBudgetExceeded as exc:
                # The current implementation has no child workers. A cooperative
                # budget stop is known quiescent, so release while still valid.
                # An expired lease or other exception instead uses the upstream
                # exceptional/uncertain-exit policy. Never publish partial results.
                if lease.expired:
                    raise
                aborted = exc
        finally:
            _ACTIVE_LEASE.reset(token)
    if aborted is not None:
        raise aborted
