# Experience-guided Hybrid A/B validation

Compare the original source-only extractor A with B using the sealed static checklist
from the completed v2 failure review. Both use the same original article packet,
Gemma model/digest, seed, schema, historical price source and frozen 100-article
development training population. The already exposed 30 articles are excluded
and are not added to training. All prior exclusion manifests, forecasts and seed
experience digests must still match. Require new publications strictly after
the latest review publication and two-day maturity of its latest observed exit.
Use calendar coverage only in cohort selection. Both arms seal features before
attaching outcomes. Failed extraction and valid empty results are distinct.

Primary descriptive comparison: 1-day absolute direction Logistic Regression.
Also report all other horizon/label/model combinations; common scored targets,
paired correct-to-wrong and wrong-to-correct, accuracy, balanced accuracy, Brier,
log loss, selection coverage, and correct yield over the full candidate universe.
No unmatched target is silently counted as a correct forecast. Correct yield is
not accuracy. Training Prior and identical feature vectors must be invariant.
Both arms are historical experiments, not causal or prospective proof.

Run experience_guided_hybrid_ab_cli with --data-dir, --review-run pointing to
hybrid-feature-failure-learning-v2, --output-dir (new directory), --model
gemma4:e2b and --limit 30. Use --preflight to freeze the candidate cohort
without any Gemma requests. NO_LATER_ELIGIBLE_ARTICLES means price/source
coverage is insufficient; do not lower the maturity cutoff or reuse observed
articles. A new data-extension protocol would be needed if the pinned price
snapshot is exhausted. The exact prior price and mapping snapshot is retained
in this PR deliberately. No promotion, production change, or live trading.
