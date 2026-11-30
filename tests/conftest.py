"""Offline coordinator fixtures for existing source/validator regression tests."""
from contextlib import contextmanager
from time import monotonic

import httpx
import pytest
from tris_local_ai import (
    ComputeLease,
    CoordinatorUnavailable,
    InferenceResponse,
    InvalidRequest,
)

from tris_market_event_intelligence import compute_coordination, local_ai_adapter


class MockTransportCoordinator:
    """Adapt historical mock response fixtures, never a real HTTP transport."""

    def __init__(self, client):
        self.client = client

    def infer(self, request, *, require_response_metadata=False):
        assert require_response_metadata
        payload = {
            "model": request.model, "stream": False, "format": request.format,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
        }
        if request.options is not None:
            payload["options"] = dict(request.options)
        if request.think is not None:
            payload["think"] = request.think
        # Only the in-memory mock handler is invoked. This synthetic URL preserves
        # existing fixture assertions; it is never sent over a network.
        wire = self.client.build_request(
            "POST", "http://127.0.0.1:11434/api/chat", json=payload,
        )
        transport = self.client._transport
        assert isinstance(transport, httpx.MockTransport)
        try:
            reply = transport.handle_request(wire)
        except httpx.HTTPError as exc:
            raise CoordinatorUnavailable("fixture transport error") from exc
        if reply.status_code in {400, 422}:
            raise InvalidRequest("fixture request rejection")
        if reply.status_code >= 400:
            raise CoordinatorUnavailable("fixture transport failure")
        data = reply.json()
        return InferenceResponse(
            request.model, data["message"]["content"],
            data.get("prompt_eval_count"), data.get("eval_count"),
            # Legacy fixtures predating v2 represent completed inference.
            data.get("done_reason", "stop"), "fixture-request", 0.0, 0.0,
            request.expected_model_digest, local_ai_adapter.APPROVED_OLLAMA_VERSION,
        )


@pytest.fixture(autouse=True)
def offline_coordinator(monkeypatch):
    def select(client):
        if isinstance(client, local_ai_adapter.LocalAIAdapter):
            return client
        if isinstance(getattr(client, "_transport", None), httpx.MockTransport):
            return local_ai_adapter.LocalAIAdapter(MockTransportCoordinator(client))
        raise AssertionError("Test inference requires an explicit Fake Coordinator or MockTransport")

    monkeypatch.setattr(local_ai_adapter, "adapter_for", select)

    class FakeCompute:
        @contextmanager
        def reserve_compute_lease(self, workload):
            yield ComputeLease("fixture-reservation:" + workload, workload, 3600, monotonic() + 3600)

    monkeypatch.setattr(compute_coordination, "compute_client", FakeCompute)
    # Synthetic historical model IDs are explicitly approved only in legacy fixtures.
    original_digest = local_ai_adapter.approved_digest

    def fixture_digest(model):
        if model == "gemma4:e2b":
            return original_digest(model)
        return "a" * 64

    monkeypatch.setattr(local_ai_adapter, "approved_digest", fixture_digest)
