# Official archive market replay (P1-2a-archive)

PR317 had zero eligible official sources and zero market outcomes.
Operator confirmed 94 stored price symbols, all eight broad targets and
benchmarks covering Jan 2–Nov 25 2026. The pilot calculates shared date
coverage without using close values for discovery. Four fixed official
index pages, at most 48 dated release requests, one second minimum delay
between new requests, no redirects or access bypass, no general crawling.
Each exact HTML capture is preserved as sealed base64 and SHA-256 in the
separate research output; failures are immutable for that run. A new run
is needed to retry unavailable captures. No operational DB writes.

Use the Fed FOMC calendar and BLS CPI/PPI/employment archive links. Verify
dated URL, original declared date and clock, text boundaries and restriction
signals. FOMC paragraphs include vote; BLS uses a limited-scope release lead,
not full tables. The full raw HTML is retained. No assertion that this is
the first published revision or that text extraction is independently
verified. Agency policies are linked; third-party rights remain excluded
when detected. No media source use.

Freeze chronological cohort, mapping hash, existing forecast packet, model
and H1/H5 window before inference; reuse existing TrisLocalAI-backed forecast
checkpoint and scoring functions. Price values are read for scoring only
after forecast seal. Report all missing/unscored outcomes, confusion matrices
(actual rows, predicted columns), observed-class balanced accuracy and macro
F1, separate absolute/benchmark-relative outcomes. No learning claim,
independent future validation, new algorithm or automatic promotion.
Daily close windows do not capture immediate release reactions.

Run after successful PR CI with existing local environment:

```sh
DATA="$HOME/Library/Application Support/TrisMarketEventIntelligence"
PYTHONPATH="$PWD/src" python -m tris_market_event_intelligence.official_archive_market_cli \
  --acquire --data-dir "$DATA" --output-dir "$DATA/p1-official-archive-v1" \
  --limit 48 --model gemma4:e2b
```

Inspect archive-report.json, official-plan.json and original captures.
A successful software run with zero scored outcomes remains UNSCORED.
No automatic source or model approval.
