# Independent horizon market feedback

The engine now stores each first-scored H1 and H5 absolute logistic paired
observation immediately, independently of the other horizon, in immutable
feedback/<forecast SHA>/h1- or h5- records. Each row binds to a sealed
evaluation report. Later differing observations are counted as revisions,
not silently substituted. Existing final cohort experiences remain compatible;
H1 feedback is the sole new input to the existing primary hypothesis, and H5
is retained independently, not pooled. No new policy is promoted.

Missing quote coverage is pending for up to 30 calendar days after the
market-local seal date; after that an unresolved window is unscored, not
classified as a loss or neutral direction. The existing benchmark-session
proxy and two-day maturity rule remain unchanged. New reports use a distinct
evaluation policy hash, preserving any old evaluation artifacts.
An immutable hourly retrieval attempt permits retry in the next UTC hour
without overwriting partial or failed observations. Successful hourly snapshots
are reused. A full source integrity error still stops the operation.

Run a bounded evaluation-only cycle with the existing config:

    PYTHONPATH="$PWD/src" python -m tris_market_event_intelligence.autonomous_continuous_learning_cli \
      --data-dir "$DATA" --macro-db "$DATA/economic.sqlite3" \
      --seed-sha256 0eecfcb85950682348401c335dac7d33c311f3ae744f579b4b4222b93945b235 \
      --model gemma4:e2b --limit 10 --cycles 1 --evaluation-only --runtime-validation

No new source collection, Gemma proposal, model fit or forecast selection
occurs in evaluation-only mode. It checks already sealed forecasts; if
immature, no prices are requested. Existing active batches stay in place.
Use the same original configuration and exclusions.

Limitations: no real future market outcomes are claimed until the local
run obtains mature quotes. Observed benchmark dates remain a proxy for
exchange sessions, and adjusted prices can be revised. Legacy terminal
experiences remain final. Coordinator release and forced process recovery
are not yet independently audited. No continuous service or model promotion.
