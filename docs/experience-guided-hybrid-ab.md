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
articles. Use the separate evaluation snapshot recovery protocol below if the pinned
price snapshot is exhausted. The exact development price and mapping snapshots
remain pinned. No promotion, production change, or live trading.


## Empty cohort recovery (actual v1 result)

The actual first A/B run on Dec 1 returned NO_LATER_ELIGIBLE_ARTICLES (0/30),
cutoff 2026-11-20T00:00:00Z. No model calls or market comparison occurred.
v2 scans all verified complete articles instead of the first 10,000 by ID,
and seals diagnostic counts for publication, exposure, evidence, full daily
price-window coverage and lexical overlap. Counts are for the examined prefix
if the requested sample limit is reached. It does not loosen eligibility.

For fresh prices, explicitly run market_price_collection_cli with the unchanged
reviewed alias mappings, --include-research-universe, --start 2026-11-13,
--end <completed UTC date, exclusive>, and a new CSV path. It collects daily
adjusted closes for mapped instruments and fixed baseline proxies, pins the CSV
and mapping hashes in a companion manifest, and records missing symbols.
Then pass --evaluation-prices <new CSV> to this CLI and a new output directory.
The training snapshot stays exactly pinned to the old development report.
The recent evaluation snapshot is self-contained, used identically by A and B;
no concatenation with the old adjusted closes, no return spanning two snapshots.
Provider provenance is not independently authenticated and the five-session
window still limits late-November eligibility. Use the same snapshot on resume.
If no eligible articles remain, stop, do not weaken the cutoff or reuse exposure.
