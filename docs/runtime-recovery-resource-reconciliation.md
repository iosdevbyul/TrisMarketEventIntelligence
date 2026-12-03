# Runtime recovery and resource reconciliation

Read-only resource audit (no new forecasts, model fits, or inference):

    PYTHONPATH="$PWD/src" python -m tris_market_event_intelligence.resource_reconciliation_cli --data-dir "$DATA"

This checks the exact IDs from existing sealed checkpoints and forecast
compute reservations against the configured TrisLocalAI diagnostic journal
and rotated backups plus current live status. An external_compute completed
terminal record means the coordinator observed normal release at the pinned
dependency version. Missing retained evidence is unknown, not success.
The coordinator is not stopped, reset, or restarted. A shared engine lock
prevents reading while a research cycle mutates the inventory. The audit
is read-only and may need repeating if another client rotates the journal.

New forecasts atomically checkpoint a verified completed baseline before
channel inference. A controlled one-cycle --pause-after-baseline stops
after the next newly written baseline and before channel analysis, releasing
the engine lock normally. Run the same config again without the pause flag
to resume. Existing completed feature checkpoints and forecasts are untouched.
Use --runtime-validation on both runs to compare receipt IDs. A controlled
pause is not a process-kill test. If no eligible recent article is available,
no pause occurs. Do not delete checkpoints or unresolved inference receipts.

The recovery boundary is the durable baseline stage, not an arbitrary
instruction or network response. A crash before stage publication or during
channel inference is not guaranteed exactly-once: the existing adapter
protects uncertain requests with pending receipts; no automatic clearing.
The stage records duplicate the baseline evidence in the completed feature
record, and the runtime inventory counts those request IDs only once.
No forecast timestamps are backdated; original stale-at-seal policy applies.
No service activation or model promotion.
