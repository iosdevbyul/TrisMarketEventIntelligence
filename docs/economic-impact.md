# Economic impact research

Intrinsic economic effects are conditional mechanisms, not realized stock returns.
Keep market expectations and actual returns in the existing separate research channel.

## Initial rubric (provisional)

Relevance: require a documented transmission channel to a specific equity exposure.
Direction: conditional positive, negative or neutral; unknown is null.
Magnitude: small, medium or large only with independently supported exposure,
event scale, directness and persistence. No universal basis-point threshold.
Leave magnitude null when evidence is insufficient. This rubric is not calibrated.

## Local research

Run from the repository root with the existing environment and coordinator.

```sh
DATA="$HOME/Library/Application Support/TrisMarketEventIntelligence"
OUT="$DATA/economic-impact-v2"
mkdir -p "$OUT"
export PYTHONPATH="$PWD/src"
python -m tris_market_event_intelligence.economic_reference_builder \
  --db "$DATA/news.sqlite3" --output "$OUT/drafts.json" \
  --scan-all --limit 100
python -m tris_market_event_intelligence.economic_impact_cli analyze \
  --db "$DATA/news.sqlite3" --output-dir "$OUT/predictions" \
  --drafts-file "$OUT/drafts.json" \
  --model gemma4:e2b --limit 100
python -m tris_market_event_intelligence.economic_impact_cli inspect \
  --output-dir "$OUT/predictions"
```

The original first-100 scan found no eligible official-rate-action references.
The --scan-all option now scans the verified archive and collects up to 100
conservative policy-action candidates. It does not claim 100 matches exist.
If the result still has zero candidates, do not rerun inference; inspect
fed_source_examined and articles_examined and report the actual source gap.
The --drafts-file option pins inference to that candidate cohort by article ID
and exact body hash. It never passes expected reference direction to the model.
This is a rate-action positive-case pilot, **not** a representative evaluation
of relevance across all news or an independent holdout.

The previous pilot wrote 96 sealed JSON files from 100 selected articles.
"Sealed" does **not** imply valid model responses. Inspect that existing output:

```sh
python -m tris_market_event_intelligence.economic_impact_cli inspect \
  --output-dir "$DATA/economic-impact-v1/predictions"
```

Use a **new** output directory (e.g. economic-impact-v2) for every new
analysis; never replace an earlier manifest. A failed/unknown coordinator
dispatch must be reconciled, not silently retried.

An independent reviewer must inspect the original article without seeing the
model prediction. Create reviews.json as an array of objects containing
article_id, body_sha256, reviewer, rationale and assessment (same schema as the
draft assessment). Preserve the original source evidence ID. A reviewer may change the proposed target with a rationale; the original and reviewed targets remain in the audit rationale. Do not invent reviewers or
fill unknown magnitude labels. Drafts are not ground truth.

```sh
python -m tris_market_event_intelligence.economic_reference_builder \
  --drafts "$OUT/drafts.json" --reviews "$OUT/reviews.json" \
  --output "$OUT/references.json"
python -m tris_market_event_intelligence.economic_impact_cli evaluate \
  --output-dir "$OUT/predictions" --references "$OUT/references.json"
```

Report reference coverage, matched targets, field denominators, accuracy and
confusion counts. Zero verified references means no measured accuracy.
Exact target matching is conservative and can undercount equivalent wording.
The manifest detects accidental changes but is not an independently timestamped seal.
No actual inference, independent review or learning result is claimed by this document.

## Observed pilot diagnostics and response repair (2026-12-10)

Local first-100 cohort: 96 persisted records, only 30 valid analyses,
66 invalid (56 Pydantic ValidationError and 10 ValueError). The first 30
valid records contain 116 target assessments; this is not accuracy.
Full-archive official-rate pilot: 32,887 valid articles examined; just
16 fed_monetary articles, one conservative rate-action draft; this
single article produced one ValidationError before the response repair.
No independent reviewer has verified a reference, and no measured
economic-impact accuracy exists.

The new model response format restricts analysis to at most three equity
targets, with an explicit flat JSON schema and strictly checked six
fields per target. Only malformed or contradictory model answers trigger
one additional generation with schema feedback. LocalAI infrastructure
errors fail closed and must **not** be retried as model-format failures.
A model-returned empty assessments array is a valid abstention, whereas
failed JSON/schema/semantic validation is an invalid analysis. Reports
show validation field paths and retry recovery counts without retaining
the raw model response. The old 96 records do not contain those fields;
do not claim their root causes are known.

To repeat ONLY the single preselected pilot article without altering the
existing v1 or v2 outputs, use the exact draft source hashes:

```sh
DATA="$HOME/Library/Application Support/TrisMarketEventIntelligence"
OUT="$DATA/economic-impact-v3"
mkdir -p "$OUT"
export PYTHONPATH="$PWD/src"
python -m tris_market_event_intelligence.economic_impact_cli analyze \
  --db "$DATA/news.sqlite3" \
  --drafts-file "$DATA/economic-impact-v2/drafts.json" \
  --output-dir "$OUT/predictions" --model gemma4:e2b --limit 1
python -m tris_market_event_intelligence.economic_impact_cli inspect \
  --output-dir "$OUT/predictions"
```

A valid result for this one article is a pipeline sanity check only,
not independent truth validation. Do not mark DRAFT as VERIFIED to make
an accuracy metric. Avoid rerunning 100 model requests until format and
coverage have been audited on real source cohorts.

## Read-only source coverage audit

The one draft from 32,887 verified articles does not support meaningful
classification accuracy. Before broadening the reference rules, inspect
the actual source mix and the 16 Fed article titles locally:

```sh
DATA="$HOME/Library/Application Support/TrisMarketEventIntelligence"
export PYTHONPATH="$PWD/src"
python -m tris_market_event_intelligence.economic_reference_builder \
  --db "$DATA/news.sqlite3" --audit-sources \
  --output "$DATA/economic-impact-v3/source-audit.json"
```

The audit counts all captured source types, lists each fed_monetary article
title and whether the existing conservative rule matched. It produces
no additional economic ground-truth labels, does not send data to Gemma,
and does not modify the production DB. Use the source evidence to choose
which official event families can responsibly yield independently
reviewed reference candidates.

## Official event family expansion after real v3 pilot (2026-12-11)

The v3 local pilot verified 34,069 usable original articles. Its single
December 9 FOMC candidate generated **one valid response after a single
schema retry** (one target, no invalid analysis); this verifies response
format recovery, **not** economic accuracy. The news archive contains
16 fed_monetary records, 30 fed_all, 103 bok_all, 91 bok_statistics
and 100 bok_corrections. Do not treat source counts as eligible event counts.

New candidate generation recognizes only the following original official
release families:

- FOMC *statement* from fed_monetary or fed_all. Minutes, schedules and
  recaps are excluded. An explicit raise/lower/reduce decision yields a
  provisional conditional financing-cost direction. Statements without
  supported action are DRAFT with unknown impact/size/direction.
- BOK policy and rate-decision titles from bok_all. An explicit decision
  to raise/lower the policy rate yields only a provisional
  financing-cost direction; a hold, ambiguous text or missing evidence
  remains unknown.
- BOK economic statistics with source-supported event terms in both
  title and original excerpt from bok_all or bok_statistics. These
  candidates are entirely unlabeled and require an independent
  relevance/size/direction judgment.
- bok_corrections, newspaper recaps, Fed minutes and administrative
  announcements are not automatically admitted as official reference
  events.

Every candidate is DRAFT. No market returns, Gemma output or investment
assumptions enter a reference label. No magnitude category is inferred from
an isolated policy-rate level or statistical headline. A conditional
borrowing-cost direction is not an overall equity price forecast.

### Balanced original-source research cohort

Use a fresh output directory and inspect candidate counts before inference.
`--balanced` samples deterministically across eligible event families
instead of letting the first news IDs dominate. Sample selection uses
source families, not model predictions or observed prices.

```sh
conda activate tris-market-event
DATA="$HOME/Library/Application Support/TrisMarketEventIntelligence"
cd "$DATA/market-experience-learning"
export PYTHONPATH="$PWD/src"
OUT="$DATA/economic-impact-v4"
mkdir -p "$OUT"

python -m tris_market_event_intelligence.economic_reference_builder \
  --db "$DATA/news.sqlite3" --audit-sources \
  --output "$OUT/source-audit.json"

python -m tris_market_event_intelligence.economic_reference_builder \
  --db "$DATA/news.sqlite3" --scan-all --balanced --limit 24 \
  --output "$OUT/drafts.json"

# Only when draft_candidates > 0; inference does NOT see reference labels.
python -m tris_market_event_intelligence.economic_impact_cli analyze \
  --db "$DATA/news.sqlite3" --drafts-file "$OUT/drafts.json" \
  --output-dir "$OUT/predictions" --model gemma4:e2b --limit 24

python -m tris_market_event_intelligence.economic_impact_cli inspect \
  --output-dir "$OUT/predictions"
```

The builder reports event-family counts, selected directional DRAFTs,
review-only unknown DRAFTs, and unmatched articles. **None of these
is VERIFIED ground truth.** A human or independently governed
reference review must assess the original economic event without seeing
Gemma's answer. Do not report accuracy from this run until eligible
references are verified. This cohort is development evidence, not
a blind future holdout, and observed price returns remain separately
available in the existing market evaluation pipeline.

## v4 actual execution and independent review correction (2026-12-11)

Actual v4 local run: 34,672 COMPLETE source rows, 34,558 usable, 114
excluded. Of 34 eligible article records, 24 were selected
(17 BOK statistics and 7 FOMC policy), with only 2 directional DRAFTs
and 22 review-only unknown DRAFTs. During Gemma inference, 8 selected
article bodies repeated other selected bodies, producing **16 sealed
distinct analyses**, all format-valid, with 30 target assessments.
One invalid initial target response was repaired with one retry.
No reference has yet been independently VERIFIED. The 16/16 statistic
measures output validity, not factual or economic accuracy.

Candidate selection now deduplicates original body SHA-256 **before**
balanced selection and before the candidate limit. This keeps the
reference cohort, inference inputs and coverage denominators aligned.
Selection reports duplicate_candidate_bodies explicitly. A single
body appearing under several article IDs must not increase accuracy
denominators. The historical v4 files remain unchanged.

A source-only review packet can be exported from a new unique cohort.
It contains source title, URL, original publication field, content
SHA-256, numbered verbatim source excerpts, and the preliminary DRAFT,
without any model predictions or realized stock returns. No reviewer
identity is authenticated by this tool; independent human review and
source verification remain external obligations.

```sh
DATA="$HOME/Library/Application Support/TrisMarketEventIntelligence"
cd "$DATA/market-experience-learning"
export PYTHONPATH="$PWD/src"
OUT="$DATA/economic-impact-v5"
mkdir -p "$OUT"

python -m tris_market_event_intelligence.economic_reference_builder \
  --db "$DATA/news.sqlite3" --scan-all --balanced --limit 24 \
  --output "$OUT/drafts.json"

python -m tris_market_event_intelligence.economic_reference_builder \
  --db "$DATA/news.sqlite3" --drafts "$OUT/drafts.json" \
  --review-pack --output "$OUT/review-pack.json"
```

Inspect the reported draft count and duplicated-body count **before**
running any additional Gemma requests. The independent reviewer must
check the official primary source and three economic judgments separately,
including target and any unknown fields. The review command takes a
separate reviews.json with source body hash, reviewer identity, rationale
and the revised assessment. It may revise the proposed target (logged)
but must retain the evidence ID. Never copy the model's output as a
review decision or automatically promote DRAFT.

The "joint" metric now counts complete three-field correctness only
when the independent reference includes the relevance decision and,
for positive-impact cases, both magnitude and direction. If one of
those reference fields is unknown, joint is null and **excluded from
its accuracy denominator**, not counted as a win. Non-impact verified
cases have no applicable magnitude/direction and use the relevance
decision for joint. Missing predictions against a fully labeled
reference remain incorrect.

This research remains **development data**, not an independent
holdout or a claim of better economic forecasting performance.

## Issue #337: paired causal reasoning experiment

This experimental path does not replace the existing analysis or magnitude
scoring. The control and candidate receive the exact same title and frozen
summary. For a compatible prior summary-v3 record, the manifest and original
record hashes are checked and saved, and the control is rerun on that same
input. Other selected articles use the unchanged event-analysis summary
and control. Original records are never modified.

The candidate first generates source-quoted pathways with explicit economic
role, exposure, channel, channel change, transmission and assumptions.
Python determines each conditional contribution (cost increases are adverse,
revenue increases favorable, all else equal). A second call receives all
pathways and must account for every target, opposing channels, net direction
and evidence for magnitude. Structural contradictions, missing decisions,
unbound quotes and unsupported magnitude fields are rejected with one bounded
model-only retry. A valid quote can still be factually wrong in the summary
or irrelevant to the economic claim; structural acceptance is NOT accuracy.

Run using the already installed coordinator and existing Mac archive:

```sh
DATA="$HOME/Library/Application Support/TrisMarketEventIntelligence"
export PYTHONPATH="$PWD/src"
python -m tris_market_event_intelligence.economic_impact_cli causal-compare \
  --db "$DATA/news.sqlite3" --baseline-dir "$DATA/economic-impact-v13" \
  --article-id 5 --article-id 63 --article-id 100 --fresh 1 \
  --output-dir "$DATA/economic-causal-v1" --model gemma4:e2b
```

The output must be new. Missing or duplicate explicit sources are reported
rather than synthesized; fresh selection uses the newest eligible official
source ID outside supplied manifests, not outcomes. This does not prove
the model or operator never saw that article; check prior exposure before
calling it independent. Fresh sources can be nonmaterial. Incomplete shared
summaries remain paired failures; coordinator infrastructure exceptions stop
the run and are not retried automatically. Preserve a partial directory as
evidence and reconcile pending coordinator requests before another run.

The output contains separate sealed baseline/candidate manifests, source-only
review material, and a comparison with per-article target, direction, neutral,
unknown, magnitude and failure counts. Inference attempts in the control
include summary calls when generated, unlike the frozen-summary control.
Use source-review.json without viewing predictions to obtain independent
source-verified reference labels; do not relabel draft judgments or assign
a reviewer identity automatically. Then evaluate the identical reference
file against both sealed arms using the existing evaluate command:

```sh
for ARM in baseline candidate; do
  python -m tris_market_event_intelligence.economic_impact_cli evaluate \
    --output-dir "$DATA/economic-causal-v1/$ARM" \
    --references "$DATA/economic-causal-v1/references.json"
done
```

Additionally review both arms against original evidence with case-level
factual error counts, target specificity/exposure, causal mechanism quality,
countereffects, direction correctness and unsupported magnitude. Record
misses and abstentions, not just correct predictions; exact target matching
can undercount equivalent names and requires independently reviewed aliases.
No independently reviewed labels or real market results are generated by
this command. An unchanged or degraded case-level result is a failed
experiment regardless of format validity. The comparison isolates structure
within the approved Gemma model; if both arms fail it does not prove a model
capacity ceiling. A separately approved model/digest and matched experiment
would be needed to isolate that variable. Market forecasts, precommitted
horizons and actual market returns remain a distinct subsequent validation
using the existing pipeline, never input to these economic assessments.

### Independent case review

After committing source-only reference labels, open blind-pairs.json. Its
A/B order is assigned from the paired input hash, not the quality of
either answer. This reduces method-label bias but cannot guarantee full
blinding (a reviewer might recognize writing style). Prepare a separate
case-reviews.json array, one object per reviewed article, with article_id,
body_sha256, input_sha256, reviewer and a/b objects. Each a/b object has
factual_errors (array of concrete descriptions), target_quality,
mechanism_quality, direction_quality, magnitude_quality and rationale.
Grades are CORRECT, PARTIAL, INCORRECT or UNASSESSABLE. Missing expected
targets, false targets, unsupported directional conclusions and avoidable
abstentions should not be scored correct. Failed model responses should
be graded as misses for source-supported expected judgments, not omitted.
Use UNASSESSABLE only when an independent economic judgment truly cannot
be made. The source-only reference evaluation remains separate.

```sh
python -m tris_market_event_intelligence.economic_impact_cli causal-review \
  --output-dir "$DATA/economic-causal-v1" \
  --reviews "$DATA/economic-causal-v1/case-reviews.json"
```

The report checks both sealed manifests and per-case identities, reveals
the method mapping, reports grade distributions, factual error counts,
paired wins/ties/losses and unreviewed cases. It does not authenticate
reviewers or claim improvement. Compare target and directional coverage
alongside review metrics. Shared-summary failures are reported in
comparison.json but have no reviewable A/B output.


## Issue #337: v1 failure evidence and v2 repair

Actual Mac v1: 4/4 matched inputs, baseline 4 completed / 7 targets,
candidate 0 completed / 0 targets. All nine candidate responses ended
normally (384–704 completion tokens); not a token-budget failure.
Five retries/attempts were rejected for the combined target/quote check,
one for too many distinct targets, and two for inconsistent decision
fields. The accepted article 100 pathway batch also contained commodity
names, keyword-only mechanisms and unsupported financing-cost channels.
Those are actual reasoning failures, not merely formatting failures.
Prior rejected rows were not retained, so the combined diagnostic cannot
distinguish target vs copied quotation retrospectively.

V2 uses Python-numbered evidence, a schema-enforced maximum of three
primary exposures, typed equity targets, a narrow industry-label guard,
placeholder and copied-fact rejection, and a separate countereffect
decision. Python derives conditional net direction from the signed
primary channel and the explicit resolution rather than asking for
redundant potentially contradictory direction fields. Magnitude still
requires evidence and explanation. These are structural guards, not
verified causal reasoning; a model may still misclassify a commodity
as a company, invent a mechanism or incorrectly declare dominance.
The primary-path restriction may miss competing pathways; the second
stage must discuss them and uncertainty. Measure missed targets and
abstentions, not just successful JSON.

Replay the exact four frozen inputs without recomputing summaries or
baseline inference:

```sh
python -m tris_market_event_intelligence.economic_impact_cli causal-replay \
  --db "$DATA/news.sqlite3" --previous "$DATA/economic-causal-v1" \
  --output-dir "$DATA/economic-causal-v2" --model gemma4:e2b
```

V1 summaries themselves contain suspect factual transfers (article 63
intermediate/final goods versus aggregate; article 100 aggregate versus
product-level figures). Frozen-summary replay cannot fix that upstream
problem. A separate matched source-grounded experiment bypasses AI
summary generation, using the existing release-core/fact-packet selection
for BOTH arms. It does not mix results with frozen-summary comparisons:

```sh
python -m tris_market_event_intelligence.economic_impact_cli causal-replay \
  --db "$DATA/news.sqlite3" --previous "$DATA/economic-causal-v1" \
  --output-dir "$DATA/economic-causal-source-v2" --model gemma4:e2b --source-grounded
```

Oversized or unavailable source briefs are explicitly skipped; do not
interpret smaller cohorts as improved accuracy. Existing fact-packet
selection can still omit or mislabel source information; review original
source evidence independently. Both runs preserve earlier artifacts and
use a new output directory. Neither is an independent holdout, market
forecast, price comparison, verified causal improvement or learning.


## Source-first repair v3 — Issue #337

V2 real frozen-summary completion recovered to 4/4, but semantic errors remained.
Source-v2 processed 2/4 articles and completed 1/4: incorrect corporate exposures,
company/fund confusion, transfer of total-output prices to producer prices,
and unsupported financing-cost effects. The prior two versions remain intact.

V3 changes the task instead of adding more free-form causal fields. Gemma selects
observations from original source blocks; Python binds literal subjects, metric
families, comparison periods and changes, then applies generic conditional
economic transmission rules. It does not permit the model to invent named
equity targets or choose arbitrary channels. Regulatory actions against named
employees do not automatically establish new bank losses. Price changes are
unit-revenue or purchase-cost contributions, not net profit. Aggregate indices,
import volumes, mixed horizons, unverified materiality and bank offsets retain
uncertainty. Conditional exposure labels are not verified tradable instruments.
No new target universe, magnitude thresholds, price pipeline or trading changes.

The source core is split into contiguous blocks and bounded requests, with
full selected-text coverage and original source offsets; no article skipped
because its brief exceeds a fixed byte limit. Existing core selection may
exclude appendix pages, as reported. Rejected individual fact rows do not
discard other accepted rows. The supported metric families and source patterns
are deliberately limited; complex statements may still be rejected or missed.
These are testable economic hypotheses, not evidence of correct net direction
or calibrated magnitude. Neither all-unknown output nor structural success
qualifies as economic improvement.

Matched original-core comparison:

```sh
python -m tris_market_event_intelligence.economic_impact_cli causal-source-repair \
  --db "$DATA/news.sqlite3" --previous "$DATA/economic-causal-v1" \
  --output-dir "$DATA/economic-causal-source-v3" --model gemma4:e2b
```

Both arms receive the same normalized original blocks; no AI summary, market
returns or labels are provided to extraction. The baseline may emit duplicates
across chunks, while V3 groups repeated conditional exposure labels; target
counts therefore measure coverage, not comparable accuracy. Separate source
and per-row diagnostics and sealed paired manifests support manual reference
review. Actual Mac execution and independent review are required before merge.


## Source-first v4: remove model-generated metric classifications

Actual v3 at 4c049df: all four articles processed, 18 candidate extraction
calls, zero accepted facts and zero assessments. Baseline 18 calls, 39
raw chunk-level target entries. Failure included incorrect regulatory
classification of price releases, subject/metric mismatches and invalid
changes. The v3 candidate did not solve the economic problem.

V4 replaces model-generated metric classification, number copying and
period assignment with explicit source-pattern extraction. Original
source offsets and exact quotes are stored. Explicit rate changes,
price/volume changes with periods, eligible product narratives and
named-institution prohibition links have separate generic patterns.
Unrecognized prose and raw statistical tables are not silently interpreted.
This limited parser is not a general economic fact extractor; it may miss
valid observations, and its results require source review.

The existing conditional transmission rules generate hypotheses separately
from model-selected results. Gemma makes at most one call per article to
select supplied hypothesis IDs and explain relevance/uncertainty. Invalid
selection leaves facts and hypotheses intact but counts as model failure;
empty selection is reported as abstention. No automatic fallback is
counted as AI success. No arbitrary company names, magnitude guess,
net-impact claim or market prediction is produced by these rules.

Reuse the sealed v3 control and exact original core. No new baseline or
summary inference. Previously exposed examples are development regressions,
not an independent holdout. Run after exact preflight and PR CI:

```sh
python -m tris_market_event_intelligence.economic_impact_cli causal-source-replay \
  --db "$DATA/news.sqlite3" --previous "$DATA/economic-causal-source-v3" \
  --output-dir "$DATA/economic-causal-source-v4" --model gemma4:e2b
```

The output distinguishes rule facts, offered hypotheses, model selections,
abstentions, failures, conditional signs and missing materiality. Target
counts are not accuracy; baseline and candidate see different derived
representations of the same pinned original text. Existing magnitude
thresholds, source database, prior predictions and market outcomes unchanged.


## Basis-aware repair v5 (optional replay mode)

Actual v4 at 9009458: 22 extracted fact rows, 3/4 completed model selections,
9 conditional assessments, 3 signed channels, no magnitudes; three model
calls, zero new baseline calls. One enforcement article had no extracted
facts. Export/import prices in local and contract currencies were merged
under the same subject, aggregate indices appeared as seller/buyer targets,
and a contrast phrase was included in a product name. This is partial
extraction recovery, not verified economic accuracy or market prediction.

The optional basis-aware replay preserves explicit currency qualifications in
fact identity and model input, excludes index-name buyers/sellers, distinguishes
export revenue from import input costs, offers concrete product exposures before
broad ambiguous effects, and recognizes additional explicit employer/caption
and defined-bank patterns. These remain conditional hypotheses. No listed
security or ETF proxy is approved automatically; existing reviewed mapping
workflow is required. Unknown currency basis and contract-currency price
changes do not imply local-currency direction. Missing real enforcement
extraction remains a blocker until the actual original is replayed.

```sh
python -m tris_market_event_intelligence.economic_impact_cli causal-source-replay \
  --db "$DATA/news.sqlite3" --previous "$DATA/economic-causal-source-v4" \
  --output-dir "$DATA/economic-causal-source-v5" --model gemma4:e2b --basis-aware
```

Use unchanged v4 original source and baseline; at most one model call per
article. Existing v4 mode remains reproducible. No market prices accessed,
no magnitude threshold change, no new universe or independent performance claim.


## Source repair v6: prefix currency, source-local regulatory recovery, mapping audit

Actual v5: 22 facts, 3/4 selections, 9 conditional assessments, 8 signed
channels, no magnitude and no market mapping. Contract-currency prefix
was still UNSPECIFIED; enforcement article still had zero facts. All
successful selections were H1/H2/H3, not proof of AI ranking quality.

V6 binds adjacent preceding currency qualifiers as exact source evidence.
For an otherwise unparsed enforcement release it performs one bounded
source-local affiliation extraction call, requires a literal institution
and exact contiguous quote including affiliation language, then reuses
the conditional selection step. Regulatory association is not a known
economic impact. Source quote is review-required, not proof of financial
loss. Reports model explanation and first-three selection diagnostic.
No fabricated institution fallback. Existing reviewed mapping CSV may
optionally be read using the existing parser; only exact label matches
are reported for review, not approved forecasts or prices.

Run with `causal-source-replay --source-repair` and previous v5, new
v6 output directory. Optional `--mappings` accepts an existing reviewed
mapping file. No new source collection, target universe, or magnitude
thresholds. At most five calls for the four existing cases if only one
requires recovery. Real original enforcement text still requires local
validation. No market-return or learning claim.


## Focused actual-source failure repair (no new inference)

Actual v6 results: 22 facts, 3/4 selections, 9 conditional assessments,
8 signed channels, zero magnitude, zero existing exact mapping matches.
The operator then provided the stored 8,069-character original of 60155.
The title mentions three banks but the attached order concerns only Bank
of Hawaii. Its explicit statutory affiliation definition is interrupted
by legal references, PDF line breaks and the parenthetical (the “Bank”).
The previous pattern did not recognize that structure. The new pattern
was executed against the operator-provided full text and recovered only
Bank of Hawaii at source offsets 1115–1292; actual excerpt and negative
cases are regression tests. This identifies an employer, not a new
institutional penalty, a profit loss, or an approved market target.

The actual 63 response selected H1–H3 while its explanation cited H4.
Future source-repair inference rejects unselected hypothesis references,
preserving facts and diagnostics rather than accepting a contradictory
selection. The old sealed output is retained and the repair report
explicitly identifies this prior mismatch.

Run the focused repair after CI, without any Gemma calls:

```sh
python -m tris_market_event_intelligence.economic_impact_cli repair-failed-affiliations \
  --db "$DATA/news.sqlite3" --previous "$DATA/economic-causal-source-v6" \
  --output-dir "$DATA/economic-causal-source-v6-repaired"
```

Only the failed missing-source-association record can change, into a
source association with unresolved impact. All other candidate records
and the baseline are copied byte-for-byte; output is newly sealed.
The existing eight-instrument universe contains no directly matched bank
or agricultural producer in this actual run. Do not force an unrelated
index or treat a proxy as an approved mapping. No market forecasts,
magnitude validation, new instrument universe, or economic accuracy claim.


## Existing-instrument bridge and separate retrospective market pilot

Actual focused repair at 7bcb4b4: 1 recovered employer, 3 unchanged
candidate records, zero new inference calls; baseline manifest unchanged.
The H4 rationale mismatch on article 63 remains flagged. No verified
economic reference, magnitude or mapped market target yet.

The new `causal-instrument-pilot` consumes the sealed repaired records,
checks every fact's original offsets, and uses the existing
fresh-market-forecast universe (no new instruments). The official source
jurisdiction restricts broad proxies; individual enforcement is limited
to directly mapped source-named issuers. The actual four-case universe
had no directly matched Bank of Hawaii issuer, so no financial-sector
proxy is forced. All extracted facts are offered, not the inconsistent
prior H1–H3 selection. One bounded model call per eligible article
produces separately stored economic drafts and market hypotheses.
Economic net direction is unverified, magnitude remains unresolved;
market direction can differ. No automatic economic mapping approval.

Separate commands seal the market hypotheses before any price file is
accepted, then reuse the existing source-integrity H1/H5 validator.
No change to windows, threshold, price source, or target universe.
The pilot is historical/exposed development research, not independent
or matched baseline accuracy, and no training or promotion is allowed.
The original publication clock and historical mapping availability are
not independently authenticated.

```sh
python -m tris_market_event_intelligence.economic_impact_cli causal-instrument-pilot \
  --db "$DATA/news.sqlite3" --previous "$DATA/economic-causal-source-v6-repaired" \
  --output-dir "$DATA/economic-instrument-pilot-v1" --model gemma4:e2b \
  --mappings "$DATA/semantic-market-resolution-v2/reviewed-alias-mappings.csv"
python -m tris_market_event_intelligence.economic_impact_cli evaluate-instrument-pilot \
  --output-dir "$DATA/economic-instrument-pilot-v1" \
  --prices "$DATA/semantic-market-resolution-v2/expanded-adjusted-daily.csv"
```

Do not treat realized price agreement as validation of an economic
draft. Review candidate exposures and coverage, and establish a
matched comparison before claiming performance improvement.


## Actual instrument pilot: poor forecast accuracy and metrics correction

The operator executed the four-case pilot at 6b20477: three inference
calls, six instrument hypotheses, twelve actual H1/H5 price comparisons.
Bank of Hawaii had no existing direct issuer mapping. At each horizon,
five forecasts made an explicit direction and one abstained; one
absolute and one relative direction matched (20% of five; 16.7% of all
six observed windows). Six NEUTRAL rows across horizons had one absolute
match and zero relative matches. Four DOWN rows had one absolute and two
relative matches. There were no UP predictions. These are exposed
historical development cases, not independent improvement evidence.

The existing official-archive metrics aggregator enumerated only
SAME_DAY_CAPTURE and LATER_ARCHIVE_CAPTURE_UNVERIFIED, omitting all
twelve HISTORICAL_STORED_PUBLICATION_UNVERIFIED rows. The instrument
pilot now reports dynamic timing groups, per-horizon and per-prediction
summaries, confusion matrices, explicit abstentions and unavailable price
windows. The shared archive validator and scoring threshold/window remain
unchanged. The actual twelve directional labels are regression fixtures.

The sealed original report can be corrected by an append-only metrics
audit; no model call, price reload, forecast replacement, or relabeling:

```sh
python -m tris_market_event_intelligence.economic_impact_cli audit-instrument-pilot \
  --output-dir "$DATA/economic-instrument-pilot-v1"
```

The source-fact/economic-quality issues remain: uncertainty expressed
as NEUTRAL on trade/producer price cases; article 63 references F5/F6
as falling output prices even though F5 is monthly down and F6 annual up;
rate tightening did not imply a falling broad index. Do not retune
neutral thresholds, relabel exposed forecasts, or claim economic accuracy
from prices. Magnitude and matched baseline remain unresolved. Separate
review and scope approval are required before advancing to new
prediction rules or independent validation.
