# TrisLocalAI Protocol v2 integration

Pinned dependency: `tris-local-ai` at
`98117b208f6dae04a00f77536e24f36ecb0ec0ad`. Client identifier:
`tris-market-event-intelligence`. The application does not own, restart, or
recover the installed coordinator.

The adapter forwards model, messages, format, options, and think without
changing their values and requires Protocol v2 response metadata. Native
generation uses the shared coordinator; read-only Ollama model inventory
queries are not inference. Explicit remote HTTPS compatible providers remain
separate. Local compatible HTTP endpoints are rejected rather than silently
translated into a different prompt contract.

Legacy local timeout parameters remain accepted for CLI compatibility but the
coordinator owns inference and queue deadlines. A custom local HTTP endpoint is
not a way to choose a coordinator. No generation ceilings are silently changed.
The original 400/422 JSON-format downgrade is replaced by explicit rejection.
Completed length-limited responses continue through the original validators.

An infrastructure failure escapes response-repair loops. The automatic news CLI
exits with AI_INFRASTRUCTURE_BLOCKED instead of writing a failed prediction.
Hash-only pending receipts under
`~/.local/state/tris-market-event-intelligence/pending-inference/` prevent an
uncertain identical payload from being automatically sent again. They are not
an exactly-once guarantee for different payloads or a substitute for coordinator
recovery. Inspect the coordinator journal before any manual reconciliation.
Do not remove receipts automatically.

No database reset, price data change, forecast replay, or research-policy change
is part of this integration. Actual model and market-data acceptance requires
separate user approval; CI uses offline fixtures.
