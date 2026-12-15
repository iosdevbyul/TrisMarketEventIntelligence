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

## Remaining P2-3/4 work

Construct a source-only chronological development cohort excluding already
exposed event families, using the existing source admission and existing
instrument universe. Precommit common targets and windows; freeze both
baseline and candidate outputs before prices. Reuse existing evaluation
and explicit abstention metrics; include no-prediction and missing-price
rows in coverage, compare correct counts and coverage together. Keep the
independent holdout untouched. Do not run the old four articles as a new
performance experiment. Current commit provides the candidate inference
function and regression tests, not a completed cohort runner or a local
execution command. Actual inference and performance remain unverified.
