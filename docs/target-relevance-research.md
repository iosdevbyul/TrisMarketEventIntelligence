# P1-2: target relevance and market reaction alignment

P1-1 found 49 of 66 errors in broad indices, 17 distinct H1 price windows,
and no Gemma failure hypotheses. This motivates a source-only relevance gate,
not a rule that every broad-index prediction is wrong. Keep the original A
direction/probabilities. Relevance is a separate decision; no target expansion,
model fit, Surprise changes, price-conditioned filtering or promotion.

## Actual exposed development

```sh
DATA="$HOME/Library/Application Support/TrisMarketEventIntelligence"
PYTHONPATH="$PWD/src" python -m tris_market_event_intelligence.target_relevance_research_cli \
  --data-dir "$DATA" \
  --output-dir "$DATA/p1-target-relevance-v1" \
  --p1-dir "$DATA/p1-economic-market-mismatch-v1" \
  --review-limit 20 --model gemma4:e2b
```

Reuse the frozen P1-1 cohort inventory and all original A logistic predictions
(157 targets in the reported local run). Review up to 20 chronological articles
with selected targets, independently of correctness; no prices or predictions
in the relevance prompt. Exact passage IDs are checked; Gemma's judgment is
not proof of relevance. Unknown inference outcomes stop; known invalid
responses have one repair, then unchanged A fallback. Unreviewed targets also
retain A, explicitly counted. Same directory resumes a frozen plan; a larger
sample needs a new output directory. The report includes all original pairs,
including unscored. H1/H5 absolute and relative predictions evaluated separately,
relative companion from the exact evaluation bound to each first-scored
absolute feedback checkpoint. No newer feedback is silently added to the
exposed P1-1 snapshot. Relative coverage is therefore conditional on the
original absolute feedback availability. No H5 claim without H5 data.
Metrics include selective accuracy, coverage, correct per original scored
pair, lost correct calls, withheld errors and equal-weight unique price
windows. A gate cannot increase correct count without changing directions;
higher selective accuracy alone is not improvement. Inspect all reviews,
counterexamples and mapping strata before independent validation.

## Prospective validation protocol

After reviewing development evidence, use the existing
prospective_channel_validation_cli --phase forecast to seal a fresh baseline
in a separate data-root child p1-relevance-baseline-* directory. Pass
--exclude-run for every original P1-1 forecast directory (full paths from the
development relevance-plan.json paths field) and any other exposed cohort.
Use fresh articles published after the development report timestamp. The
existing selector checks article/body/story overlap and original training.
Then immediately run this CLI with --phase forward --baseline-run <baseline>
--development-dir <development> --output-dir <data-root/p1-target-relevance-forward-*>
and no evaluation prices. All selected targets reviewed, same local market
day as the original forecast seal (all markets), no pre-existing evaluation
reports. Gate must be sealed before the original outcome window; stale runs
are rejected. Use the identical command with --evaluation-prices <verified
post-gate-seal snapshot CSV with manifest> after maturity. Reuse the existing
forward evaluator, not synthetic prices or changed anchor windows.
Local timestamp/provenance safeguards do not prove external attestation or
causality. Report each evaluation snapshot separately. No performance claim
until independent observations exist, and never auto-promote.
