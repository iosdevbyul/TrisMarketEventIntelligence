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
    capture_inference,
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
    assert len(receipts) == 2 * int(uncertain)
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


def test_stage_guard_blocks_changed_payload_after_uncertain_dispatch(tmp_path):
    fake = FakeCoordinator(error=ExecutionTimedOut("deadline"))
    with capture_inference("article", [1, "body-hash"]), pytest.raises(
        LocalInferenceFailure, match="EXECUTION_TIMEOUT",
    ):
        local_chat(LocalAIAdapter(fake, pending_dir=tmp_path), payload())
    assert len(list(tmp_path.glob("*.pending"))) == 2
    next_fake = FakeCoordinator()
    changed = {**payload(), "options": {"temperature": 0, "seed": 2}}
    with capture_inference("article", [1, "body-hash"]), pytest.raises(
        LocalInferenceFailure, match="PENDING_RECONCILIATION",
    ):
        local_chat(LocalAIAdapter(next_fake, pending_dir=tmp_path), changed)
    assert not next_fake.calls


def test_scoped_metadata_does_not_mix_requests():
    with capture_inference("first", 1) as first:
        local_chat(LocalAIAdapter(FakeCoordinator()), payload())
    with capture_inference("second", 2) as second:
        assert not second
        local_chat(LocalAIAdapter(FakeCoordinator()), payload(), execution_timeout_seconds=180)
    assert len(first) == len(second) == 1
    assert first[0]["execution_timeout_seconds"] == 300
    assert second[0]["execution_timeout_seconds"] == 180


def test_postdispatch_wrong_identity_is_not_accepted(tmp_path):
    from dataclasses import replace

    class WrongIdentity(FakeCoordinator):
        def infer(self, request, *, require_response_metadata=False):
            result = super().infer(request, require_response_metadata=require_response_metadata)
            return replace(result, model_digest="0" * 64)

    with pytest.raises(LocalInferenceFailure, match="MODEL_IDENTITY_UNVERIFIED"):
        local_chat(LocalAIAdapter(WrongIdentity(), pending_dir=tmp_path), payload())
    assert len(list(tmp_path.glob("*.pending"))) == 2
    assert not list((tmp_path / "provenance").glob("*.json"))


def test_unsupported_timeout_is_rejected_before_dispatch():
    fake = FakeCoordinator()
    with pytest.raises(LocalInferenceFailure, match="EXECUTION_LIMIT_UNSUPPORTED"):
        local_chat(LocalAIAdapter(fake), payload(), execution_timeout_seconds=301)
    assert not fake.calls


def test_unscoped_unknown_blocks_changed_payload_and_scoped_requests(tmp_path):
    first = FakeCoordinator(error=ExecutionTimedOut("deadline"))
    with pytest.raises(LocalInferenceFailure, match="EXECUTION_TIMEOUT"):
        local_chat(LocalAIAdapter(first, pending_dir=tmp_path), payload())
    other = FakeCoordinator()
    adapter = LocalAIAdapter(other, pending_dir=tmp_path)
    changed = {**payload(), "messages": [{"role": "user", "content": "changed"}]}
    with pytest.raises(LocalInferenceFailure, match="PENDING_RECONCILIATION"):
        local_chat(adapter, changed)
    with capture_inference("article", 42), pytest.raises(
        LocalInferenceFailure, match="PENDING_RECONCILIATION",
    ):
        local_chat(adapter, changed)
    assert not other.calls


def test_legacy_payload_only_receipt_blocks_unknown_identity(tmp_path):
    (tmp_path / ("a" * 64 + ".pending")).write_text("a" * 64 + "\\n")
    fake = FakeCoordinator()
    with capture_inference("article", 42), pytest.raises(
        LocalInferenceFailure, match="PENDING_RECONCILIATION",
    ):
        local_chat(LocalAIAdapter(fake, pending_dir=tmp_path), payload())
    assert not fake.calls


def test_scoped_pending_does_not_block_distinct_scoped_stage(tmp_path):
    first = FakeCoordinator(error=ExecutionTimedOut("deadline"))
    with capture_inference("article", 1), pytest.raises(LocalInferenceFailure):
        local_chat(LocalAIAdapter(first, pending_dir=tmp_path), payload())
    other = FakeCoordinator()
    changed = {**payload(), "messages": [{"role": "user", "content": "different article"}]}
    with capture_inference("article", 2):
        local_chat(LocalAIAdapter(other, pending_dir=tmp_path), changed)
    assert len(other.calls) == 1
    assert len(list(tmp_path.glob("*.pending"))) == 2


def test_nested_capture_keeps_outer_stage_guard(tmp_path):
    first = FakeCoordinator(error=ExecutionTimedOut("deadline"))
    with capture_inference("article", 1), capture_inference(), pytest.raises(LocalInferenceFailure):
        local_chat(LocalAIAdapter(first, pending_dir=tmp_path), payload())
    changed = {**payload(), "options": {"seed": 99}}
    other = FakeCoordinator()
    with capture_inference("article", 1), pytest.raises(
        LocalInferenceFailure, match="PENDING_RECONCILIATION",
    ):
        local_chat(LocalAIAdapter(other, pending_dir=tmp_path), changed)
    assert not other.calls
