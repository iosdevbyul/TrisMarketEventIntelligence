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
