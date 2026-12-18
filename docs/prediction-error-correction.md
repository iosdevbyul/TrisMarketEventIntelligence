# P2 Prediction Error Correction

## Baseline and actual failures

P1 PR #339, actual audit 55a1f3b4f22c38662e454781cec87b021a29d7825a3ae87a5611598125c91d81:
12 observed H1/H5 rows, 10 decided, 2 abstained, 2 correct absolute and relative.
20% decided accuracy, 83.33% coverage, 2/12 all-observed hit rate. No UP
predictions. Original forecast and price hashes remain unchanged. PR #340
authorizes P2, not P1 scientific completion.

Actual errors:
- Article 100: "Mixed trade data points to an uncertain near-term direction"
  was returned as NEUTRAL.
- Article 63: "Decreasing output prices (F5, F6)" confused monthly decline
  with annual rise. "no strong directional signal" was returned as NEUTRAL.
- Policy rate tightening did not establish a falling broad market.
  Both directions must remain available.

## P2-1/2 candidate

`prediction_error_correction_cli.infer_corrected_instrument_pilot` is a
separate callable candidate for the forthcoming paired development runner.
The original `infer_instrument_pilot` remains unchanged. A single bounded
TrisLocalAI inference considers the same fixed instrument(s), with explicit
upside/downside conditional transmission channels. A channel binds an
existing fact ID, exact comparison period, sign and currency basis. The
canonical source value and quote are attached by Python; free-text factual
numbers/IDs are rejected rather than copied into a forecast. This does not
verify all natural-language semantics, actual firm exposure, or causal claims.

Economic and market directions have separate basis and reason fields.
NEUTRAL requires an affirmative bounded-reaction hypothesis supported by
both channels; a few narrow contradiction patterns reproduce the actual
uncertainty-as-neutral errors. This is not a guarantee of true neutrality.
Unknown/unresolved is distinct from neutral. A missing, invalid or
abstained target remains an explicit UNCERTAIN market row with its status;
neither sign is automatically reversed. Model identity is retained through
the existing inference receipt mechanism. No magnitude is invented.

The candidate only accepts a source packet with at most three fixed targets
and the unchanged H1/H5 horizons. It does not read prices, access a holdout,
choose new instruments or modify any prior result. All proposed directions
and transmission mechanisms require review. Actual semantic regression
fixtures use the observed P1 rationales and source comparison labels.
Tests use mock inference only, not actual Gemma or new market outcomes.

## P2-3/4 paired development runner

The three explicit commands are prepare, forecast and evaluate. Prepare
uses the existing source-only news_holdout_plan_v1 metadata, specifically
its VALIDATION partition (development use only, never TEST), plus an
operator-reviewed metadata-only index of prior research exposure. This
precondition is intentional: the tool cannot authenticate that arbitrary
local historical experiments are unexposed. No raw protected article or
outcome is read. Only article IDs, story groups, body hashes and canonical
URLs are read across the DB for exclusion; candidate bodies are read by
admitted ID only. Expand protected/exposed duplicate identities
transitively; reject the actual four prior P1 IDs. Exact feed/body/raw
hashes, original text metadata and chronology must match. Select one
article per stored event-family candidate, chronologically by detection.
Unverified cross-publication links and retrospective clocks remain
limitations. Existing supported source facts and target universe only;
directly mapped issuer first, then existing universe order, capped at
three fixed targets. No price-dependent selection.

Required exposure-index schema (illustrative only, NOT an approved
inventory; do not use empty placeholders as a substitute for review):

```json
{
  "schemaVersion": "p2-exposure-index-v1",
  "reviewedHistoricalExposureInventory": false,
  "reviewReference": "reference to actual prior research inventory review",
  "articleIds": [],
  "storyGroupIds": [],
  "bodySha256s": [],
  "canonicalUrls": []
}
```

The index must include all known prior exposed research events and
protected identities not already excluded by the partition. The
operator must review the actual metadata and record the review;
the boolean alone cannot certify independent exposure completeness.
The existing holdout plan has no outcome labels. No new partition
is created or protected data opened by this command. If prerequisites
are absent or the eligible development cohort is empty, report the
blocker rather than substitute exposed events.

```sh
python -m tris_market_event_intelligence.prediction_error_correction_cli prepare \
  --db "$DATA/news.sqlite3" --partition-plan "$PARTITION_PLAN" \
  --exposure-index "$EXPOSURE_INDEX" \
  --mappings "$DATA/semantic-market-resolution-v2/reviewed-alias-mappings.csv" \
  --output-dir "$DATA/p2-paired-development-v1" --limit 12 --model gemma4:e2b
python -m tris_market_event_intelligence.prediction_error_correction_cli forecast \
  --output-dir "$DATA/p2-paired-development-v1"
python -m tris_market_event_intelligence.prediction_error_correction_cli evaluate \
  --output-dir "$DATA/p2-paired-development-v1" \
  --prices "$DATA/semantic-market-resolution-v2/expanded-adjusted-daily.csv"
```

Both arms use identical precommitted source facts, targets and H1/H5
windows. Original P1 inference is unchanged. Separate raw market and
economic artifacts are sealed, with per-article checkpoints. Missing
baseline targets are UNCERTAIN only in a separate scoring view, not
in-place changes. Validate both arm manifests and every record before
reading prices; reuse score_pilot once and compare the other presealed
direction on identical observed windows. The report retains missing
prices, abstentions, confusion, per-horizon paired wins/losses, supported
class balanced accuracy and observed/predicted class macro F1. No claim
of development improvement unless both overall absolute and relative
correct counts increase, with no per-horizon channel degradation or
lower coverage. This conservative gate is a design decision, not a
statistical qualification; overlapping windows are dependent. No
independent improvement, calibrated magnitude, training or promotion
claim. Actual new data and local inference remain pending.

## Actual v1 preparation failure and shared-input repair (2026-12-15)

The operator's sealed v1 preparation selected zero of 26 development
announcements. Actual diagnostic: 20 had zero extracted facts despite
existing instruments; six were REVIEW_REQUIRED PDFs with sparse pages.
The supplied original excerpts include CCSI, CBSI/current versus outlook,
ESI, Korean policy decision, quarterly card spending, FX deposits,
market-valued securities holdings, reported inflation rate changes,
FX reserves, a planned bond issuance and unchanged swap renewal limit.
The bounded P2-only fallback recovers explicit original spans and
typed levels/changes/units when the existing extractor returns no facts.
It uses the same recovered packet for both arms and retains literal
offsets separately. Quarterly comparison is now allowed; no change to
H1/H5, price labels, original inference method or target universe.
Duplicate raw captures are excluded in addition to existing identities.
Incomplete PDFs remain excluded. This does not cover every official
release (Fed discount minutes, regulatory rules, FedNow, non-economic
notices and IT survey remain outside this targeted recovery), nor does
it solve general AI-based extraction. Do not equate slower positive
inflation with falling prices, an outlook with a realized index,
valuation changes with pure capital flows, a planned issue with an
executed issue, or an unchanged swap limit with actual liquidity drawn.

v1 is immutable; use the same precommitted partition/exposure/mappings
with a NEW p2-paired-development-v2 directory. These 26 source-only
development records were inspected for admission repair, not independent
validation. No outcomes accessed or model calls in the failed v1.
Actual recovered counts, inference receipts and subsequent price rows
remain pending. Regression fixtures are drawn from actual excerpts;
no article-ID-specific extraction or direction rule.

## Correction of actual P2 v2 failure (same PR, no new phase)

Actual real-price evaluation 41f060234f0a2fc492024a2561326c54a87030a436f2bbc21229ed689a9d71cc:
40/40 H1/H5 rows scored (32 distinct windows); baseline 36 decisions,
3 absolute and 8 relative hits; candidate all 40 abstentions. At 20
distinct targets, 16 were genuine model abstentions, 3 missing responses,
1 direction/basis mismatch (rejected UNCERTAIN). The original all-uncertain
result is preserved. No realized direction was used to set a new rule.

The correction replaces the redundant direction/basis pair with a single
AI-selected basis, permits supported low-confidence leans without proof
of expectations, and isolates one target per call so omissions cannot
silently remove the second target. Each target checkpoint preserves raw
model response and receipt. Source sign/period/basis and neutral guards
remain. Python does not set direction from an indicator. Genuine
uncertainty remains an abstention. Confidence is subjective, uncalibrated.
New paired plans select the corrected candidate; old v2 plans remain readable.

Replay the exact failed input (no baseline calls, no outcome access during
inference) using regression-forecast --previous <v2> --output-dir <new>.
Then regression-evaluate --previous <v2> --prior-evaluation <v2-recheck>/paired-evaluation.json
--output-dir <new>. This uses already sealed observed rows, no new price
reads, verifies the previous comparison reproduces and reports the same
count/coverage gate. Exposed regression results cannot establish new
development or independent improvement; fresh eligible chronological
development comparison is still required. No automatic promotion.

## Correction of actual v3 economic-meaning failures (same P2)

Regression 39d1421823064ab4a30e16cbc8a8ab934160e6d9e7b5abb0d3ebf2e5cdfdec9f
on the same 40 observed rows improved absolute hits 3 to 9 and relative hits
8 to 13 versus baseline, but coverage fell 90% to 70%, balanced accuracy
fell in both channels, and the gate failed. Twenty retained raw responses
show 14 proposed, three genuine abstentions, three CONFIDENCE_WITHOUT_LEAN
validation failures. Actual false inferences include monetary stabilization
bond issuance as injection, residents' foreign securities holdings as foreign
investment into Korea, residents' FX deposit balance as cross-border inflow,
reserves as appreciation, outbound spending as domestic inflow, and adverse
earnings effects labeled upside. These errors are source/meaning defects,
not proven by whether the later price went up or down.

V4 adds static measurement definitions for existing extracted facts, narrow
explicit contradiction checks based on those actual responses, and one
combined AI-selected market assessment (direction and subjective confidence)
to remove the invalid confidence/basis combination. The model still selects
the hypothesis and may abstain; no deterministic indicator-to-stock sign,
no new market or expectation data, no direction forced for a weak disclosure.
One bounded retry only on invalid output supplies validation feedback and
preserves both raw responses and receipts; genuine abstentions are not retried.
The narrow language checks do not establish general semantic validity.
No target-specific exposure is supplied, and no artificial divergence between
indices is forced. Existing V2/V3 evidence and scoring remain readable;
new paired plans use V4. Reuse the same regression-forecast and
regression-evaluate commands in a NEW output directory. No baseline rerun
or new prices. Actual regression and unseen development performance pending.

## V4 rejection and zero-inference diagnostic

V4 regression 364a988f9810ac6caf463e000df580d6142342e4d8cab86e5f8ede26ebbc5602
was worse than V3: 40 calls, 20 uncertain targets, no decisions or hits.
Across all 40 attempts, 19 had numeric/reference rejection, 19 unsupported
neutral and 16 missing negative channel (overlapping errors). All calls
completed with stop; the format/grounding contract, not interrupted inference,
was the immediate failure. Actual rate responses repeat valid rates but
also omit the source channel or supply an enum label rather than a mechanism.
Wrong currency-scale claims remain invalid. No safe automatic conversion
of absent channels or uncertainty into direction.

V4 is rejected as the default: new paired plans and default regression
inference use V3, the better observed but still insufficient experiment.
Existing V4 artifacts remain readable and explicit historical replay is
available only with --method prediction-error-correction-v4.
The isolated rebind-v4 diagnostic reads the existing final raw response of
each fixed target only, checks exact source-bound percent/index/point values,
retains actual invalid and unresolved responses, and seals a distinct
offline diagnostic before using regression-evaluate on the original
40 actual rows. No new AI calls, no new price reads, no inferred direction
or selected earlier retry. This is not a promoted candidate or a claim of
semantic/market improvement. The narrow numeric check cannot establish
full semantic correctness; it does not validate currency-scale conversions.
