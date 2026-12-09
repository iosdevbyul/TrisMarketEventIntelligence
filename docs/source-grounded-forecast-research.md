# P1-2b source-grounded forecast research

Use the exact exposed PR319 archive artifacts: original plan, forecasts and
report pinned by their reported hashes. Do not overwrite old artifacts.
No source HTTP requests; repair only stored captures from the original 27
rejected releases. Explicit declared encoding, exact BLS embargo clock/date,
release-specific headings and narrow FOMC vote boundaries are required.
The original 14 admitted bodies and 36 instrument pairs stay unchanged.

Python extracts narrowly supported CPI monthly headline/energy, PPI lead
and unemployment facts; missing comparables/expectations remain unknown.
Comparable decimal changes are computed, not treated as equity directions.
FOMC policy passages remain source evidence (no fabricated prior rate).
Gemma4 sees only source passages, typed facts, and fixed targets; each target
has separate economic transmission and H1/H5 decisions. ABSTAIN requires
insufficient evidence; NEUTRAL requires expected small movement. Structured
validation checks references and forbids numeric percentage claims in prose.
Free-text economic mechanisms remain hypotheses, not verified causal facts.

Original 72 observations are read only after V2 seal; report hash, exact
price hash, target and horizon identities, original directions and denominators
are checked. Compare full-denominator accuracy, coverage, conditional
accuracy, corrected/regressed counts, confusion including abstention/failure,
balanced accuracy and macro F1. Relative direction is descriptive secondary.
The 14 original events are exposed development, not an independent holdout.
Optionally analyze repaired events separately with the fixed GSPC/XLK/XLF
target set, never pool with matched results. The original next-session
close windows and ±0.001 neutral band are unchanged.

```sh
DATA="$HOME/Library/Application Support/TrisMarketEventIntelligence"
PYTHONPATH="$PWD/src" python -m tris_market_event_intelligence.source_grounded_forecast_research_cli \
  --data-dir "$DATA" --baseline "$DATA/p1-official-archive-v1" \
  --output-dir "$DATA/p1-grounded-v2" --model gemma4:e2b
```

Add --include-recovered with a new output directory to run the additional
cohort. Local inference through TrisLocalAI only; checkpointed immutable
per-event records and aggregate sealed before evaluation. No operational
DB writes, media inference, training, model promotion, trading, or
independent performance claim. Actual recovery and model quality must be
reviewed using local results; no claim that all 27 originals are repairable.
