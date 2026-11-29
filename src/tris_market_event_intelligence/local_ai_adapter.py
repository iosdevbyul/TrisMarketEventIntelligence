"""Protocol-v2 local inference adapter; no direct HTTP inference or automatic replay."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Protocol

from tris_local_ai import (
    Configuration,
    CoordinatorUnavailable,
    InferenceRequest,
    InferenceResponse,
    InvalidRequest,
    LocalAIError,
    Message,
    QueueExpired,
    QueueFull,
)
from tris_local_ai.coordinator import CoordinatorClient

CLIENT_ID = "tris-market-event-intelligence"
LOGGER = logging.getLogger(__name__)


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

    def infer(self, payload: dict[str, Any]) -> InferenceResponse:
        allowed = {"model", "messages", "format", "options", "think", "stream"}
        if set(payload) - allowed or payload.get("stream", False) is not False:
            raise LocalInferenceFailure("LOCAL_AI_UNSUPPORTED_REQUEST", uncertain=False)
        try:
            request = InferenceRequest(
                model=payload["model"],
                messages=tuple(Message(m["role"], m["content"]) for m in payload["messages"]),
                format=payload.get("format"), options=payload.get("options"),
                think=payload.get("think"),
            )
            result = self._dispatch(request, payload)
        except InvalidRequest as exc:
            raise LocalInferenceFailure("LOCAL_AI_INVALID_REQUEST", uncertain=False) from exc
        except QueueFull as exc:
            raise LocalInferenceFailure("LOCAL_AI_QUEUE_FULL", uncertain=False) from exc
        except QueueExpired as exc:
            raise LocalInferenceFailure("LOCAL_AI_QUEUE_EXPIRED", uncertain=False) from exc
        except CoordinatorUnavailable as exc:
            raise LocalInferenceFailure("LOCAL_AI_COORDINATOR_UNAVAILABLE", uncertain=True) from exc
        except LocalAIError as exc:
            raise LocalInferenceFailure("LOCAL_AI_ERROR", uncertain=True) from exc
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
        if self._pending_dir is None:
            return coordinator.infer(request, require_response_metadata=True)
        directory = self._pending_dir
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        fingerprint = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
        ).hexdigest()
        receipt = directory / (fingerprint + ".pending")
        try:
            fd = os.open(receipt, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise LocalInferenceFailure("LOCAL_AI_PENDING_RECONCILIATION", uncertain=True) from exc
        with os.fdopen(fd, "w") as stream:
            stream.write(fingerprint + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            result = coordinator.infer(request, require_response_metadata=True)
        except (InvalidRequest, QueueFull, QueueExpired):
            receipt.unlink()
            raise
        # Other exceptions and process termination preserve the pending receipt.
        receipt.unlink()
        return result

    def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Preserve legacy parsing shape without pretending to be an HTTP response."""
        result = self.infer(payload)
        return {
            "model": result.model, "message": {"content": result.content},
            "done_reason": result.done_reason, "prompt_eval_count": result.prompt_tokens,
            "eval_count": result.completion_tokens, "request_id": result.request_id,
            "queue_duration_ms": result.queue_duration_ms,
            "inference_duration_ms": result.inference_duration_ms,
        }


def adapter_for(client: object) -> LocalAIAdapter:
    return client if isinstance(client, LocalAIAdapter) else LocalAIAdapter()


def local_chat(client: object, payload: dict[str, Any]) -> dict[str, Any]:
    """Legacy HTTP client arguments are retained for API compatibility only.

    Inject LocalAIAdapter(FakeCoordinator()) to test inference without a service.
    No HTTP client is ever used to send a local inference request.
    """
    return adapter_for(client).chat(payload)
