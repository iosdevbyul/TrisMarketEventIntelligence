"""Reserve only the synchronous CPU-bound learning phase, never collection or inference."""
from collections.abc import Iterator
from contextlib import contextmanager

from tris_local_ai import Configuration
from tris_local_ai.coordinator import CoordinatorClient

from tris_market_event_intelligence.local_ai_adapter import CLIENT_ID


def compute_client() -> CoordinatorClient:
    return CoordinatorClient(Configuration.load(), client=CLIENT_ID)


@contextmanager
def learning_reservation(workload: str) -> Iterator[str]:
    # No child workers are launched by the current pure-Python learning functions.
    # An exceptional exit must not falsely assert successful completion.
    with compute_client().reserve_compute(workload) as reservation_id:
        yield reservation_id
