# TrisLocalAI Protocol v2 integration

Pinned dependency: `tris-local-ai` at
`ed22d3c04a3acf31d0d87dc791ea3cc3962c72fe`. Client identifier:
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


## Compute coordination extension

The only approved inference identity currently supplied by the owner is
`gemma4:e2b`, SHA-256
`b37049369adfe3d2b653af0ab301a062ca5cbe96ace6aa0d3f2559ee9b563fc2`,
Ollama `0.32.15`. Unapproved model names (including historical Gemma2/e4b
defaults) are rejected explicitly; specify the approved model rather than
silently substituting it. Each call requires model identity and checks the
returned identity before accepting content. The IPC client negotiates the
required identity and timeout capabilities. CPU/GPU policy remains central.

Default execution deadline is 300 seconds for long original-source,
reflection and recovery tasks. Historical shared _ask uses 180 seconds
consistent with the prior research CLI budget. Configured LLM, impact and
pressure providers pass their explicit existing timeout (up to 300 seconds);
larger values are rejected rather than clamped. Queue deadlines remain central.
Provider timing metadata remains in nanoseconds, host resource summaries
retain their original scope, missing values are null rather than zero.

Request metadata-only receipts are create-only under
`~/.local/state/tris-market-event-intelligence/pending-inference/provenance/`.
New core research JSON includes scoped inferenceProvenance; automatic forecasts
have a separate immutable provenance table linked to the existing commitment
hash. Prior records without identity remain unverified, never backfilled.
A stage hash protects core multi-request analyses against changed-payload replay.
Unscoped legacy requests use a shared conservative fallback stage, not a
payload-only guard. Ambiguous pre-upgrade receipts block new inference until
manual reconciliation; an unresolved unscoped request blocks scoped work too.
Distinct scoped stages can still enter the shared queue concurrently.
The receipts are conservative, not an exactly-once guarantee. No automatic
clearance or recovery is implemented.

CPU reservations cover synchronous hybrid development, validation, and learning
curve computation only, after feature extraction and historical price reads.
Those functions launch no child workers. The small bounded news-only
Naive Bayes pilot is not classified as a CPU-intensive job; collection,
ordinary DB operations and AI inference are never wrapped in reservations.
An exceptional reservation exit does not assert safe completion.
Actual cross-project overlap must be measured from shared coordinator journal
records while the other project performs real reserved work, not a sleep mock.
No production service restart, model update, or automatic promotion is allowed.


## Compute lease (upstream PR #15)

The existing hybrid CPU phases require the `compute_reservation_lease`
capability and call `reserve_compute_lease`. No fallback to the ID-only
reservation is permitted. A server-issued monotonic deadline is used, with a
15-second release margin. Each eligible Softmax fit receives an initial
estimated budget (100 epochs times row count times 0.0001 seconds, minimum
1 second), then checks the actual remaining budget at epoch and 64-row
boundaries. Naive Bayes and evaluation/learning-curve boundaries also check
the budget. These initial budgeting estimates are not measured guarantees;
a complete phase may be interrupted without a research report. Model
hyperparameters, predictions and scoring are unchanged.

A cooperative stop before expiry unwinds the synchronous computation and
returns the lease normally, then raises a budget error outside the context.
No result is sealed on that path. Expiry, other exceptions, or unconfirmed
release are propagated; no automatic restart/replay or coordinator recovery.
No child workers are created. Lease time is not proof of ownership or health.

For an existing installation at package version 0.1.0, explicitly reinstall
the pinned dependency and verify the installed direct_url.json commit_id,
rather than relying on version alone. Do not restart the shared service from
this project. The running coordinator must advertise the lease capability
before any real learning reservation is attempted.

### Completed feature response validation

The first Hybrid extraction request retains the original source-only prompt,
schema and generation options. One known rejected response may be repaired
using a keyed instrument object schema; at most three exact instrument IDs
are allowed. Duplicate raw JSON keys, unknown IDs, invalid categories and
invalid evidence references remain rejected. No conflicting row is arbitrarily
selected. Infrastructure failures are not repaired or converted into missing
features. If the bounded repair fails, a sealed feature-failure checkpoint
records the original article identity, error and request provenance. It is
reused without automatic inference on restart; no invalid feature row enters
training. Reports include full frozen article coverage and distinguish valid
empty responses from validation failures. Performance metrics remain conditional
on the scored population; partial extraction is not a full-cohort result.
Existing valid checkpoints are reused, and new checkpoints identify the repair
policy. This is a bounded response-contract change, not a measured improvement
in model quality. No production data or old prediction is rewritten.


### Final integration hardening

Explicit remote HTTPS providers are retained, but both compatible-provider
paths reject local hostnames, loopback aliases, non-public literal IP addresses,
credentials and redirects. This URL guard is not a network firewall and does
not attest DNS resolution or defend against DNS rebinding. Native Ollama
inference always goes through the coordinator.

Receipt bookkeeping uses a short POSIX file lock, released before inference
and queue waiting. Legacy unscoped work is conservatively mutually exclusive
with other pending work; distinct scoped requests may still queue separately.
Incomplete receipt pairs and old payload-only receipts fail closed. No receipt
is automatically deleted on uncertain outcomes. Existing completed outputs
and the generation contracts remain unchanged.
