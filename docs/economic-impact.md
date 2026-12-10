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
draft assessment). Preserve target and evidence ID. Do not invent reviewers or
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
