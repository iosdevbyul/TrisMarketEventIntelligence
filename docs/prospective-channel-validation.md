# Channel-only forward validation

The actual attribution run selected channel alone as RETEST_HYPOTHESIS
(1d absolute LR: Shapley +2.33 correct, alone +3, last +1; 6 positive
and 6 negative articles). The full previous B changed selection and
lost two correct predictions overall. Freeze the baseline instrument
set and all other fields. Use a separate source-only channel review
with exact evidence IDs. The new checklist is a manually specified
research intervention, not a learned model or proof of semantic accuracy.
Invalid completed revisions get one repair; after two failures B falls
back to A, counted in the paired result. Uncertain infrastructure errors
abort rather than retry. Baseline failures and empty results remain visible.

Forecast phase uses the original fixed 100-article/436-row training population,
all prior exclusion manifests and the sealed attribution experience. Select
only recent verified articles (published within 24h at selection, after
the latest exposed outcome plus two days), with no evaluation price read
or eligibility based on future prices. Freeze the cohort before inference.
Do not re-infer completed feature checkpoints. Actual predictions for both
arms, all 12 horizon/label/model combinations, are sealed after the compute
lease ends. Stale articles (>48h at seal) abstain. Start with 10 articles
for a bounded research pilot; actual available count may be smaller.
If no eligible articles, no cohort is frozen; a later explicit run can
select newly available articles. No collection scheduler is started.

Score phase uses a new hash-bound Yahoo adjusted close snapshot retrieved
after the seal. Entry is the first benchmark session strictly after the
market-local forecast seal date; exits 1/5 benchmark sessions after entry.
Require all corresponding stock dates, two calendar days maturity, and
no stale gap. Benchmark observed sessions are a proxy for exchange calendars.
This forward label intentionally differs from historical publication-window
training labels; no same-day/pre-seal return is used. Report coverage,
pending/unavailable windows and full matched predictions, including fallback.
No evaluation snapshot can be used to refit or revise a sealed forecast.
Local timestamps and hashes are not independently attested; this is
forward research, not live trading or causal event-impact evidence.

```bash
PYTHONPATH="$PWD/src" python -m tris_market_event_intelligence.prospective_channel_validation_cli \
  --phase forecast --data-dir "$DATA" \
  --output-dir "$DATA/prospective-channel-validation-v1" --limit 10
```

Once prices actually exist after the seal, collect a new snapshot using
market_price_collection_cli --include-research-universe and an interval
starting on or before the earliest market-local seal date, ending at
the completed UTC date (exclusive). Then use --phase score with the
same output directory and --evaluation-prices <snapshot>. Every snapshot
produces its own immutable evaluation artifact. Do not change the
original forecasts or use prior exposed articles as independent samples.
No automatic promotion, continuous operation or investment execution.
