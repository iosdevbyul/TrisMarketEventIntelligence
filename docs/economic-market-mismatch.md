# P1-1 — Economic–Market Mismatch Diagnosis

Active scope is P1-1; see AGENTS.md and config/active_research_scope.json. This
research reads verified first-scored v2 A/B absolute logistic feedback (H1/H5
separately), reconstructs original economic features and counts actual direction,
correct/incorrect, corrected/regressed, confusion, distinct articles and price
windows by market, event, channel, surprise, change, pressure and mapping kind.
No pending outcomes are mistakes. Direction agreement is not economic causality.
Existing H1 report had 111 scored pairs (45 A correct, 37 B correct), but this
command uses the current verified inventory, not these hardcoded counts.

Optional bounded Gemma review reuses the source-first review and reflection
functions from hybrid_feature_failure_learning_cli. The source review only sees
frozen source passages and original baseline features; actual prices and outcome
labels are supplied only during the subsequent reflection. Select error-bearing
articles and all-correct controls deterministically, H1 primary. Candidate
omissions are hypotheses, not scored forecast errors. Source review and
retrospective hypotheses are unverified, even when cited. Selection is based on
matured outcomes, so this is diagnosis, not independent validation. Relative
returns are retained as evidence but are not a second paired directional metric.
The original forecasts, price evidence, feedback, and models are read-only.

## Local run after CI passes

```sh
DATA="$HOME/Library/Application Support/TrisMarketEventIntelligence"
PYTHONPATH="$PWD/src" python -m tris_market_event_intelligence.economic_market_mismatch_cli \
  --data-dir "$DATA" \
  --output-dir "$DATA/p1-economic-market-mismatch-v1" \
  --model gemma4:e2b \
  --review-limit 10
```

The limit applies only to source/AI article reviews, not aggregate diagnostics,
which include all verified observed rows. 0 gives metrics only; up to 100 is
allowed. A shared engine lock protects the initial read; release it before
inference. The plan is frozen and bound to the report; same directory resumes
the same plan, use a different suffix for a later/larger sample. Known review
failures are reported, unknown infrastructure outcomes stop; do not clear
pending receipts. Local files contain private source evidence and must not be
committed. Report status is not a claim of improvement. No model fit, new
prediction, price fetch, model promotion or service activation. Review actual
results and counterexamples before choosing P1-2. CI fixtures are not real
market evidence; actual local run pending.

## Runtime path recovery

The first actual run reached source binding but failed before sealing a plan or
starting inference: feedback cohort names are display basenames, whereas engine
batches live under autonomous-continuous-learning-v1/batches/. Resolve by sealed
forecast SHA using the verified runtime inventory while the shared lock is held,
not by guessing a directory from its basename. Preserve the original fail-closed
checks. A regression fixture runs the real inventory, feedback inspection, source
binding and diagnosis for both seed and nested batch; only Gemma is mocked.
