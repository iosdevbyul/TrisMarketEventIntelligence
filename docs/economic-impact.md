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
OUT="$DATA/economic-impact-v1"
mkdir -p "$OUT"
export PYTHONPATH="$PWD/src"
python -m tris_market_event_intelligence.economic_reference_builder \
  --db "$DATA/news.sqlite3" --output "$OUT/drafts.json" --limit 100
python -m tris_market_event_intelligence.economic_impact_cli analyze \
  --db "$DATA/news.sqlite3" --output-dir "$OUT/predictions" \
  --model gemma4:e2b --limit 100
```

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
