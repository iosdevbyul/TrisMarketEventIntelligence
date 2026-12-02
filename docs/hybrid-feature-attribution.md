# Experience-guided feature attribution

Use the completed historical A/B v2 report (30 articles, 54 common pairs)
as exposed research evidence, never as another holdout. Read the original
sealed feature checkpoints and both pinned price snapshots, reconstruct
outcomes and fixed training rows, and verify the original report's model
probabilities and matched endpoints. Missing checkpoints fail closed;
no new Gemma inference, downloads, or alteration of the original reports.

For each common scored instrument/article/horizon/label/model, enumerate
all subsets of fields that actually differ between A and B. Keep all other
inputs fixed. Compute exact Shapley contributions for correctness, true
class probability, and Brier improvement; record the effect of changing
each field alone and of changing it last. Contributions sum to the actual
A-to-B difference. Synthetic mixed vectors are diagnostic model inputs,
not verified economic statements or causal interventions.

Keep the original model math. Fit the logistic model once per verified
fixed horizon/label population (at most four fits); use exact existing
Naive Bayes on distinct vectors. All CPU research uses a ComputeLease.
A report is sealed only after the reservation exits normally. Verify
saved probabilities with 1e-12 tolerance, not merely predicted labels.

Separately decompose the full selected correct-count change into common
target improvement and changes in selected targets, retaining the one
B extraction failure. No post-outcome repair of the original A/B run.

The structured attribution-experience.json is non-executable retrospective
evidence. A descriptive retest screen needs at least five changed articles,
three positive article contributions, positive aggregate/alone/last
correctness and true-probability contribution, and nonnegative Brier
contribution. These thresholds are research choices, not significance
or a promotion gate. Preserve negative evidence and all source article
IDs/hashes. A later experiment must exclude this exposed cohort and
precommit its intervention on new data.

Run:
```bash
PYTHONPATH="$PWD/src" python -m tris_market_event_intelligence.hybrid_feature_attribution_cli \
  --data-dir "$DATA" \
  --run "$DATA/experience-guided-hybrid-ab-v2" \
  --evaluation-prices "$DATA/experience-ab-evaluation-prices-v1.csv" \
  --output-dir "$DATA/hybrid-feature-attribution-v1"
```
No model promotion, production activation, causal claim, or prospective
accuracy claim. Actual local validation is distinct from CI fixtures.
