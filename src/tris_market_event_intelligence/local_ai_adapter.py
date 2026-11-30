"""Protocol-v2 local inference adapter; no direct HTTP inference or automatic replay."""
from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Protocol

from tris_local_ai import (
    Configuration,
    CoordinatorUnavailable,
    ExecutionTimedOut,
    InferenceRequest,
    InferenceResponse,
    InvalidRequest,
    LocalAIError,
    Message,
    ModelIdentityRejected,
    ModelIdentityUnverified,
    QueueExpired,
    QueueFull,
)
from tris_local_ai.coordinator import CoordinatorClient

CLIENT_ID = "tris-market-event-intelligence"
LOGGER = logging.getLogger(__name__)
APPROVED_MODEL_DIGESTS = {
    "gemma4:e2b": "b37049369adfe3d2b653af0ab301a062ca5cbe96ace6aa0d3f2559ee9b563fc2",
}
APPROVED_OLLAMA_VERSION = "0.32.15"
DEFAULT_EXECUTION_TIMEOUT = 300.0
_UNSCOPED_STAGE = hashlib.sha256(b"legacy-unscoped-v1").hexdigest()
_CAPTURE: ContextVar[list[dict[str, Any]] | None] = ContextVar("inference_provenance", default=None)
_STAGE: ContextVar[str | None] = ContextVar("inference_stage", default=None)


@contextmanager
def capture_inference(
    stage: str | None = None, identity: object = None,
) -> Iterator[list[dict[str, Any]]]:
    """Collect only requests actually executed within this analysis stage."""
    records: list[dict[str, Any]] = []
    token = _CAPTURE.set(records)
    stage_hash = (hashlib.sha256(json.dumps([stage, identity], sort_keys=True).encode()).hexdigest()
                  if stage is not None else None)
    stage_token = _STAGE.set(stage_hash if stage is not None else _STAGE.get())
    try:
        yield records
    finally:
        _STAGE.reset(stage_token)
        _CAPTURE.reset(token)


def response_metadata(result: InferenceResponse) -> dict[str, Any]:
    return {
        "model": result.model, "model_digest": result.model_digest,
        "ollama_version": result.ollama_version, "request_id": result.request_id,
        "done_reason": result.done_reason, "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "queue_duration_ms": result.queue_duration_ms,
        "inference_duration_ms": result.inference_duration_ms,
        "provider_timings_ns": result.provider_timings_ns,
        "resource_telemetry": result.resource_telemetry,
    }


def approved_digest(model: str) -> str:
    if model not in APPROVED_MODEL_DIGESTS:
        raise LocalInferenceFailure("LOCAL_AI_MODEL_NOT_APPROVED", uncertain=False)
    return APPROVED_MODEL_DIGESTS[model]


class Coordinator(Protocol):
    def infer(
        self, request: InferenceRequest, *, require_response_metadata: bool = False,
    ) -> InferenceResponse: ...

    def status(self) -> dict[str, Any]: ...


class LocalInferenceFailure(RuntimeError):
    """Infrastructure failure must escape legacy JSON/HTTP repair loops."""

    def __init__(self, code: str, *, uncertain: bool) -> None:
        self.code = code
        self.uncertain = uncertain
        super().__init__(code)


@contextmanager
def receipt_transaction(directory: Path) -> Iterator[None]:
    """Serialize receipt bookkeeping only, never the coordinator queue or inference."""
    with (directory / ".receipt.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def check_pending_scope(directory: Path, stage: str) -> None:
    """Unscoped work cannot safely be attributed to a different analysis."""
    pending = list(directory.glob("*.pending"))
    if not pending:
        return
    if stage == _UNSCOPED_STAGE or (directory / ("stage-" + _UNSCOPED_STAGE + ".pending")).exists():
        raise LocalInferenceFailure("LOCAL_AI_PENDING_RECONCILIATION", uncertain=True)
    # Pre-upgrade receipts without a stage are ambiguous. Never assume they
    # refer to a different operation. Also fail closed on incomplete pairs.
    stage_payloads = {
        path.read_text(encoding="utf-8").strip()
        for path in pending if path.name.startswith("stage-")
    }
    payloads = {path.stem for path in pending if not path.name.startswith("stage-")}
    if payloads != stage_payloads:
        raise LocalInferenceFailure("LOCAL_AI_PENDING_RECONCILIATION", uncertain=True)


class LocalAIAdapter:
    def __init__(
        self, coordinator: Coordinator | None = None, *, pending_dir: Path | None = None,
    ) -> None:
        self._coordinator = coordinator
        self._pending_dir = pending_dir if pending_dir is not None else (
            Path.home() / ".local/state/tris-market-event-intelligence/pending-inference"
            if coordinator is None else None
        )

    def _client(self) -> Coordinator:
        if self._coordinator is None:
            self._coordinator = CoordinatorClient(Configuration.load(), client=CLIENT_ID)
        return self._coordinator

    def status(self) -> dict[str, Any]:
        """Shared-service statistics, never attributed to an individual article."""
        return self._client().status()

    def infer(
        self, payload: dict[str, Any], *, execution_timeout_seconds: float = DEFAULT_EXECUTION_TIMEOUT,
    ) -> InferenceResponse:
        allowed = {"model", "messages", "format", "options", "think", "stream"}
        if set(payload) - allowed or payload.get("stream", False) is not False:
            raise LocalInferenceFailure("LOCAL_AI_UNSUPPORTED_REQUEST", uncertain=False)
        if not 0 < execution_timeout_seconds <= DEFAULT_EXECUTION_TIMEOUT:
            raise LocalInferenceFailure("LOCAL_AI_EXECUTION_LIMIT_UNSUPPORTED", uncertain=False)
        try:
            request = InferenceRequest(
                model=payload["model"],
                messages=tuple(Message(m["role"], m["content"]) for m in payload["messages"]),
                format=payload.get("format"), options=payload.get("options"),
                think=payload.get("think"),
                expected_model_digest=approved_digest(payload["model"]),
                require_model_identity=True,
                execution_timeout_seconds=execution_timeout_seconds,
            )
            result = self._dispatch(request, payload)
        except InvalidRequest as exc:
            raise LocalInferenceFailure("LOCAL_AI_INVALID_REQUEST", uncertain=False) from exc
        except QueueFull as exc:
            raise LocalInferenceFailure("LOCAL_AI_QUEUE_FULL", uncertain=False) from exc
        except QueueExpired as exc:
            raise LocalInferenceFailure("LOCAL_AI_QUEUE_EXPIRED", uncertain=False) from exc
        except ModelIdentityRejected as exc:
            raise LocalInferenceFailure("LOCAL_AI_MODEL_IDENTITY_REJECTED", uncertain=False) from exc
        except ModelIdentityUnverified as exc:
            raise LocalInferenceFailure("LOCAL_AI_MODEL_IDENTITY_UNVERIFIED", uncertain=True) from exc
        except ExecutionTimedOut as exc:
            raise LocalInferenceFailure("LOCAL_AI_EXECUTION_TIMEOUT", uncertain=True) from exc
        except CoordinatorUnavailable as exc:
            code = {
                "Coordinator halted": "LOCAL_AI_COORDINATOR_HALTED",
                "IPC failed; inference outcome may be unknown": "LOCAL_AI_IPC_FAILURE",
            }.get(str(exc), "LOCAL_AI_COORDINATOR_UNAVAILABLE")
            raise LocalInferenceFailure(code, uncertain=True) from exc
        except LocalAIError as exc:
            raise LocalInferenceFailure("LOCAL_AI_ERROR", uncertain=True) from exc
        except OSError as exc:
            raise LocalInferenceFailure("LOCAL_AI_PROVENANCE_IO_FAILURE", uncertain=True) from exc
        records = _CAPTURE.get()
        if records is not None:
            records.append({**response_metadata(result),
                            "execution_timeout_seconds": request.execution_timeout_seconds})
        LOGGER.info(
            "local_ai client=%s model=%s request_id=%s prompt_tokens=%s completion_tokens=%s "
            "queue_duration_ms=%s inference_duration_ms=%s done_reason=%s",
            CLIENT_ID, result.model, result.request_id, result.prompt_tokens,
            result.completion_tokens, result.queue_duration_ms, result.inference_duration_ms,
            result.done_reason,
        )
        if result.done_reason not in {"stop", "length"}:
            raise LocalInferenceFailure("LOCAL_AI_UNRECOGNIZED_DONE_REASON", uncertain=False)
        return result

    def _dispatch(self, request: InferenceRequest, payload: dict[str, Any]) -> InferenceResponse:
        """Keep a hash-only receipt when dispatch outcome is unknown, even after restart."""
        coordinator = self._client()

        def dispatch() -> InferenceResponse:
            result = coordinator.infer(request, require_response_metadata=True)
            if (result.model != request.model or result.model_digest != request.expected_model_digest
                    or result.ollama_version != APPROVED_OLLAMA_VERSION):
                raise ModelIdentityUnverified("Unapproved response identity")
            if result.resource_telemetry is not None and result.resource_telemetry.get("scope") != "host":
                raise LocalAIError("Invalid telemetry scope")
            return result

        if self._pending_dir is None:
            return dispatch()
        directory = self._pending_dir
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        fingerprint = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
        ).hexdigest()
        stage = _STAGE.get() or _UNSCOPED_STAGE
        receipts = [
            directory / (fingerprint + ".pending"),
            directory / ("stage-" + stage + ".pending"),
        ]
        created: list[Path] = []
        with receipt_transaction(directory):
            check_pending_scope(directory, stage)
            try:
                for receipt in receipts:
                    fd = os.open(receipt, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                    created.append(receipt)
                    with os.fdopen(fd, "w") as stream:
                        stream.write(fingerprint + "\\n")
                        stream.flush()
                        os.fsync(stream.fileno())
            except FileExistsError as exc:
                for receipt in created:
                    receipt.unlink()
                raise LocalInferenceFailure("LOCAL_AI_PENDING_RECONCILIATION", uncertain=True) from exc
        try:
            result = dispatch()
        except (InvalidRequest, QueueFull, QueueExpired, ModelIdentityRejected):
            with receipt_transaction(directory):
                for receipt in created:
                    receipt.unlink()
            raise
        # Other exceptions and process termination preserve the pending receipt.
        # Durable metadata-only evidence, keyed by the actual coordinator request ID.
        evidence_dir = directory / "provenance"
        evidence_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        evidence_key = hashlib.sha256(str(result.request_id).encode()).hexdigest()
        with (evidence_dir / (evidence_key + ".json")).open("x", encoding="utf-8") as stream:
            os.fchmod(stream.fileno(), 0o600)
            json.dump({**response_metadata(result), "payloadSha256": fingerprint,
                       "stageSha256": stage,
                       "execution_timeout_seconds": request.execution_timeout_seconds}, stream,
                      ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        with receipt_transaction(directory):
            for receipt in created:
                receipt.unlink()
        return result

    def chat(
        self, payload: dict[str, Any], *, execution_timeout_seconds: float = DEFAULT_EXECUTION_TIMEOUT,
    ) -> dict[str, Any]:
        """Preserve legacy parsing shape without pretending to be an HTTP response."""
        result = self.infer(payload, execution_timeout_seconds=execution_timeout_seconds)
        return {
            **response_metadata(result), "message": {"content": result.content},
            "done_reason": result.done_reason, "prompt_eval_count": result.prompt_tokens,
            "eval_count": result.completion_tokens, "request_id": result.request_id,
            "queue_duration_ms": result.queue_duration_ms,
            "inference_duration_ms": result.inference_duration_ms,
        }


def adapter_for(client: object) -> LocalAIAdapter:
    return client if isinstance(client, LocalAIAdapter) else LocalAIAdapter()


def local_chat(
    client: object, payload: dict[str, Any], *, execution_timeout_seconds: float = DEFAULT_EXECUTION_TIMEOUT,
) -> dict[str, Any]:
    """Legacy HTTP client arguments are retained for API compatibility only.

    Inject LocalAIAdapter(FakeCoordinator()) to test inference without a service.
    No HTTP client is ever used to send a local inference request.
    """
    return adapter_for(client).chat(payload, execution_timeout_seconds=execution_timeout_seconds)
