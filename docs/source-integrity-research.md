# P1-2a-1 — source integrity census

P1-2 v1 is a rejected research candidate, not an operational policy. Inspect
the entire existing news database before deciding how to recover contaminated
article bodies. This tool makes no network or model calls and does not update
any database row, collector, forecast or training state.

```sh
DATA="$HOME/Library/Application Support/TrisMarketEventIntelligence"
PYTHONPATH="$PWD/src" python -m tris_market_event_intelligence.source_integrity_research_cli \
  --data-dir "$DATA" \
  --output-dir "$DATA/p1-source-integrity-v1"
```

One SQLite read-only transaction covers all discovered articles (including
missing captures), current body and original byte hashes, capture status,
format, publisher, explicit related-content/advertising/UI/footer markers,
and automatic analysis version counts where available. The report contains
per-article metadata, no copied full bodies or raw payloads. It counts stored
media/SEC archive rows and resolves exact body versions for the frozen P1-1/
P1-2 forecast targets, never substituting a newer body. Multiple raw hashes
for an identical body are reported rather than arbitrarily chosen. Existing
sealed evaluation and relevance decisions are reconstructed and matched,
with H1/H5 absolute/relative metrics by body version and marker strata. All
original pairs, including unscored pairs, remain in the denominator.

Markers are investigation signals; legitimate article text can contain
them, and missing markers do not certify clean content. Hash validation
does not prove semantic completeness, source identity or publication-time
availability. This census does not audit every historical training run or
all archive bodies. It does not automatically exclude any prior experience.

Inspect the actual report before extraction comparison. Next P1-2a step:
compare legacy and external extraction candidates on the same preserved
hash-verified HTML sample (flagged and unflagged controls), retain exact
originals and timestamps, and explicitly review article identity and
main-text completeness. PDF and SEC bundles require their own handling.
No blanket text deletion, current-web backfill, live parser replacement or
training admission. P1-2b/c use same target universe and market evidence
to evaluate changes; independent validation is separate.

## P1-2a-2 — offline extraction comparison

The actual census found 18,487 flagged bodies, 18,457 with verified HTML,
and all 80 exact forecast source versions. Five publishers account for
18,056 flags. These are indicators, not confirmed contamination labels.

Use a separate optional research dependency (no production requirements
change); pin Trafilatura 2.0.0. The command invokes only the local extraction
API, never fetching source URLs. Record actual dependency versions in the
sealed plan. On the Mac, install into a separate target directory to avoid
modifying the project's shared Python environment:

```sh
DATA="$HOME/Library/Application Support/TrisMarketEventIntelligence"
EXTRACT_DEPS="$DATA/p1-extraction-deps-v1"
python -m pip install --target "$EXTRACT_DEPS" "trafilatura==2.0.0"
PYTHONPATH="$PWD/src:$EXTRACT_DEPS" python -m tris_market_event_intelligence.source_integrity_research_cli \
  --phase compare --data-dir "$DATA" \
  --census-dir "$DATA/p1-source-integrity-v1" \
  --output-dir "$DATA/p1-source-extraction-v1"
```

Compare the stored body, current legacy extraction, and Trafilatura default
and precision on the identical hash-verified captured HTML. Select every
original forecast source version, including explicitly ineligible records,
plus up to five fixed hash-ordered current records per marker stratum and
publisher (five high-flag sources plus five comparison sources), without
using market outcomes for selection. Preserve original body/raw hashes,
observed time, titles, source and forecast references. Never substitute
current web content or guess among ambiguous archived raw variants. No
source network requests or DB writes. This is not a point-in-time proof
beyond the preserved capture.

The output includes actual candidate bodies and hashes, error/no-text
denominators, marker transitions, relative lengths and numeric token
retention diagnostics. Keep locally. All candidates remain unverified:
removing a marker or numeric token can remove legitimate economic facts.
Inspect candidate body and original HTML for each publisher before any
validator or recovery rollout. CI uses synthetic exact-byte fixtures and
a mock extraction API, not live publisher pages or actual Trafilatura.
The actual pinned library comparison is the Mac research step. Existing
market evaluations remain untouched; no performance improvement asserted.

## P1-2a-3 — publisher structure and independent reference diagnostics

Actual comparison: 164/164 captured HTMLs, 80/80 forecast versions;
both Trafilatura modes left 72/164 marker-flagged versus stored 114.
Publisher differences rule out a universal replacement. Low numeric
retention is not confirmed loss because the stored body was contaminated.

```sh
DATA="$HOME/Library/Application Support/TrisMarketEventIntelligence"
PYTHONPATH="$PWD/src" python -m tris_market_event_intelligence.source_integrity_research_cli \
  --phase validate --data-dir "$DATA" \
  --extraction-dir "$DATA/p1-source-extraction-v1" \
  --output-dir "$DATA/p1-source-validator-v1"
```

No Trafilatura rerun or additional dependencies. Validate the sealed comparison
plan/report and exact original body/raw bytes, then inspect captured HTML using
a bounded standard-library HTML parser. Record page title evidence, semantic
body region selectors, filtered DOM text, title-matched JSON-LD Article
articleBody references, and exact text/number differences for all prior
extractors and DOM candidates. Do not use a different headline's JSON-LD or
choose between multiple conflicting references. Exclude structural UI nodes,
not economic terms or an arbitrary trailing portion of an article; preserve
tables. Existing ZDNet URL-bound selector is reused. No guessed publisher
selector is automatically installed.

Per-publisher profiles report observed selectors and article-level support,
including structural agreement when a unique title-matched body reference
exists. A matching reference is publisher metadata, not independent human
gold; matching text and numeric counts is only structural agreement. All
candidates remain review-required and unapproved for training. The report
contains actual source candidate text for local review; no raw executable
HTML is exported. Missing original versions, parser limits, missing references
and differing text remain visible. Review examples across publishers and
validate source-specific rules on a separate frozen sample before recovery.
No live collector changes, network access, DB writes, new predictions or
price changes. Same forecast identity retained for later matched evaluation.

## P1-2a-3b/c — publisher recovery candidates

Actual detail review: Asiaeconomy photo articles 37268/37271 stored unrelated
headlines, DOM still included news widgets, JSON-LD was truncated.
Hankyung 37353 and Sedaily 37245 show useful narrow body regions.
ZDNet 37594/37595 have related links *inside* the body, with real prose
afterward. Never truncate at the first related-news marker. YNA article
region includes related links and footer. MK title differs by a fixed
publisher suffix; Edaily/ETNews bodies are useful controls. Some source
texts explicitly prohibit AI training/use; source and access notices require
separate rights review and no bypass of access controls.

Candidate rules use observed selectors for eight publishers only. Require
one exact region and exact title (MK fixed suffix normalization), remove
only nested link modules with an exact observed heading and at least two
distinct links and no prose outside links/dates. Preserve subsequent
paragraphs. Report residual UI, short/photo articles, rights/access notices,
and numerical differences against existing arms. All candidates remain
review-required. No automatic source approval.

Run from the same pinned extraction environment:
```sh
DATA="$HOME/Library/Application Support/TrisMarketEventIntelligence"
EXTRACT_DEPS="$DATA/p1-extraction-deps-v1"
PYTHONPATH="$PWD/src:$EXTRACT_DEPS" python -m tris_market_event_intelligence.source_integrity_research_cli \
  --phase recover --data-dir "$DATA" \
  --census-dir "$DATA/p1-source-integrity-v1" \
  --extraction-dir "$DATA/p1-source-extraction-v1" \
  --validator-dir "$DATA/p1-source-validator-v1" \
  --output-dir "$DATA/p1-source-recovery-v1"
```

Freeze previous 164 development identities plus up to three additional
captures per publisher/marker stratum, excluding exact old article IDs,
title keys, body and raw hashes. This is a distinct source sample, not a
prospective market test. Use the same pinned extraction dependencies;
re-extract only local preserved HTML on additional sample. Compare all
arms; no inference or market results used for source selection. Preserve
every unavailable or unresolved record. Review actual candidate quality
before full recovery or any authorized training/forecast usage. No DB
mutation or production parser replacement.

## P1-2a — bounded residual recovery and official-source historical market pilot

Actual report d446a915f7945d9f79cd8cdd66dda8d76780999d5e477adc826c032eea47d1e0:
203 source records, 165 body candidates, 64 residual markers, 142 rights review
signals, 31 removed modules; original forecast subset 74/80 candidates, 32
residual markers and 70 rights signals. No permission or clean-body approval.
User approved parallel residual work and return to market prediction research.

Track A: keep previous results unchanged; use a separate conservative
candidate extractor supporting adjacent heading/link lists and date/time
metadata, preserving following substantive paragraphs. Log remaining marker
DOM ancestry, separate technical issues, generic reuse notices, explicit AI
restrictions and access signals. Absence of notice never grants permission.
No media inference or training, no broad production parser rewrite.

Track B: only narrow dated first-party HTML FOMC statements and archived BLS
releases qualify as official text research candidates. Official policy sources:
https://www.federalreserve.gov/disclaimer.htm and
https://www.bls.gov/opub/copyright-information.htm. Exclude third-party or
restriction signals, mutable BLS release paths, inconsistent times, raw/body
hash mismatch, title or re-extraction disagreement. Policy applies to
first-party text, not all SEC filings, photos, or every website item.
No assertion of legal permission for unrelated material. Review timing:
same-day captures and later archived captures are distinct, later captures
not point-in-time qualified. Both are exposed historical replay, not independent
prospective forecasts.

Freeze source-only selection, mapping hash, exact source packet and model before
inference. Use existing fresh forecast inference and coordinator provenance,
then seal individual and aggregate forecasts before opening actual stored price
CSV. Existing next-session H1/H5 outcome evaluator, absolute and benchmark
relative counts separately by timing. No training, no changed prediction
algorithm, no model promotion. Data coverage and no-forecast cases retained.
A price snapshot is existing stored data; hash it, don't claim independent
verification. Immediate publication reaction not measured by daily close windows.

```sh
DATA="$HOME/Library/Application Support/TrisMarketEventIntelligence"
PYTHONPATH="$PWD/src" python -m tris_market_event_intelligence.source_integrity_research_cli \
  --phase resume --data-dir "$DATA" \
  --recovery-dir "$DATA/p1-source-recovery-v1" \
  --output-dir "$DATA/p1-source-resume-v1" --limit 20 --model gemma4:e2b
```

Requires existing original source database, mappings and actual historical
adjusted daily prices, and installed TrisLocalAI. No new extraction
dependency. If zero eligible captures, report unscored explicitly; don't
silently relax safeguards. Inspect actual report and remaining DOM ancestry
before any further scope transition or bulk source recovery.
