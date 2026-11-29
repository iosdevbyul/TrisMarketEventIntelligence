"""Protocol v2 contract and replay safety without an installed coordinator."""

import pytest
from tris_local_ai import (
    CoordinatorUnavailable,
    ExecutionTimedOut,
    InferenceResponse,
    InvalidRequest,
    LocalAIError,
    ModelIdentityRejected,
    ModelIdentityUnverified,
    QueueExpired,
    QueueFull,
)

from tris_market_event_intelligence.local_ai_adapter import (
    APPROVED_MODEL_DIGESTS,
    APPROVED_OLLAMA_VERSION,
    LocalAIAdapter,
    LocalInferenceFailure,
    local_chat,
)


class FakeCoordinator:
    def __init__(self, *, error=None, done_reason="stop"):
        self.error = error
        self.done_reason = done_reason
        self.calls = []

    def infer(self, request, *, require_response_metadata=False):
        self.calls.append((request, require_response_metadata))
        if self.error:
            raise self.error
        return InferenceResponse(
            model=request.model, content='{"direction":"UP"}',
            prompt_tokens=120, completion_tokens=8,
            done_reason=self.done_reason, request_id="request-1",
            queue_duration_ms=20.0, inference_duration_ms=30.0,
            model_digest=request.expected_model_digest, ollama_version=APPROVED_OLLAMA_VERSION,
            provider_timings_ns={"eval_duration": 9000},
            resource_telemetry={"scope": "host", "sample_count": 2},
        )

    def status(self):
        return {"scope": "shared-coordinator", "halted": False}


def payload():
    return {
        "model": "gemma4:e2b", "stream": False, "think": False,
        "messages": [
            {"role": "system", "content": "Keep source facts"},
            {"role": "user", "content": "Analyze this event"},
        ],
        "format": {"type": "object", "properties": {"direction": {"type": "string"}}},
        "options": {"temperature": 0, "seed": 20261128, "num_ctx": 8192, "num_predict": 1536},
    }


def test_preserves_request_and_response():
    fake = FakeCoordinator()
    adapter = LocalAIAdapter(fake)
    original = payload()
    result = local_chat(adapter, original)
    request, metadata = fake.calls[0]
    assert metadata is True
    assert request.model == original["model"]
    assert [(m.role, m.content) for m in request.messages] == [
        (m["role"], m["content"]) for m in original["messages"]
    ]
    assert request.format == original["format"]
    assert dict(request.options) == original["options"]
    assert request.think is False
    assert request.require_model_identity is True
    assert request.expected_model_digest == APPROVED_MODEL_DIGESTS["gemma4:e2b"]
    assert request.execution_timeout_seconds == 300
    assert result["model_digest"] == request.expected_model_digest
    assert result["provider_timings_ns"] == {"eval_duration": 9000}
    assert result["resource_telemetry"]["scope"] == "host"
    assert result["message"]["content"] == '{"direction":"UP"}'
    assert result["done_reason"] == "stop"
    assert result["prompt_eval_count"] == 120
    assert result["eval_count"] == 8
    assert result["request_id"] == "request-1"
    assert result["queue_duration_ms"] == 20
    assert result["inference_duration_ms"] == 30
    assert adapter.status()["scope"] == "shared-coordinator"


@pytest.mark.parametrize(
    ("error", "code", "uncertain"),
    [
        (InvalidRequest("invalid"), "LOCAL_AI_INVALID_REQUEST", False),
        (QueueFull("full"), "LOCAL_AI_QUEUE_FULL", False),
        (QueueExpired("expired"), "LOCAL_AI_QUEUE_EXPIRED", False),
        (CoordinatorUnavailable("unknown"), "LOCAL_AI_COORDINATOR_UNAVAILABLE", True),
        (LocalAIError("unknown"), "LOCAL_AI_ERROR", True),
        (ExecutionTimedOut("deadline"), "LOCAL_AI_EXECUTION_TIMEOUT", True),
        (ModelIdentityRejected("rejected"), "LOCAL_AI_MODEL_IDENTITY_REJECTED", False),
        (ModelIdentityUnverified("unverified"), "LOCAL_AI_MODEL_IDENTITY_UNVERIFIED", True),
    ],
)
def test_error_and_persistent_receipt(tmp_path, error, code, uncertain):
    fake = FakeCoordinator(error=error)
    with pytest.raises(LocalInferenceFailure) as first:
        local_chat(LocalAIAdapter(fake, pending_dir=tmp_path), payload())
    assert first.value.code == code
    assert first.value.uncertain is uncertain
    assert len(fake.calls) == 1
    receipts = list(tmp_path.glob("*.pending"))
    assert len(receipts) == int(uncertain)
    next_fake = FakeCoordinator()
    next_adapter = LocalAIAdapter(next_fake, pending_dir=tmp_path)
    if uncertain:
        with pytest.raises(LocalInferenceFailure, match="PENDING_RECONCILIATION"):
            local_chat(next_adapter, payload())
        assert not next_fake.calls
        assert "Analyze this event" not in receipts[0].read_text()
    else:
        assert local_chat(next_adapter, payload())["done_reason"] == "stop"
        assert len(next_fake.calls) == 1


@pytest.mark.parametrize("reason", [None, "unexpected"])
def test_unknown_done_reason_is_not_success(reason):
    with pytest.raises(LocalInferenceFailure, match="UNRECOGNIZED_DONE_REASON"):
        local_chat(LocalAIAdapter(FakeCoordinator(done_reason=reason)), payload())


def test_length_is_preserved_for_existing_validators():
    assert local_chat(
        LocalAIAdapter(FakeCoordinator(done_reason="length")), payload()
    )["done_reason"] == "length"


def test_unsupported_request_never_dispatches():
    fake = FakeCoordinator()
    with pytest.raises(LocalInferenceFailure, match="UNSUPPORTED_REQUEST"):
        local_chat(LocalAIAdapter(fake), {**payload(), "keep_alive": 0})
    assert not fake.calls
