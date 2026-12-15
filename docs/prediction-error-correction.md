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
