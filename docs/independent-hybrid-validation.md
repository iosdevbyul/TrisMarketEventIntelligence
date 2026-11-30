# Independent historical hybrid validation v3

Use the completed Mac development run `hybrid-compute-lease-validation-v1`
(100 articles, 218 instrument features in the observed Nov 30 run) as the
immutable development baseline. Do not re-infer the 100 articles or refit
their already-completed walk-forward comparison. Verify source/price/policy
hashes, sealed feature identity and model provenance before reuse.

The campaign validation cohort and three integration-test articles are
previously exposed, not additional development training data. Exclude both,
both autonomous cohorts, original forecast artifacts and seed experiences.
Supply any other exposed cohort directories through --exclude-run. Choose up
to 30 strictly later, lexically deduplicated articles by publication time,
using calendar availability only. Freeze the cohort before inference.
Use the existing model definitions and a training pool matured at the first
holdout publication; no holdout outcome enters training. The 130-article
learning curve budget is expected to be unsupported with only 100 development
articles; do not replace it with a smaller budget. Report actual eligible
coverage, extraction failures, selection coverage and full prediction rows.

Run on the real Mac data with the installed shared coordinator. --preflight
freezes the manifest without inference or model training. Omit it to execute
the same frozen cohort. Reuse a separate output directory for each new cohort.
A completed report is immutable and reused on rerun. No prospective
accuracy claim, model promotion, production DB change or automatic activation.
Historical price availability, pretrained knowledge and lexical-only story
deduplication remain limitations. The configured exclusions cannot prove
absence of all prior exposure. CI uses fixtures; real execution is separate.
