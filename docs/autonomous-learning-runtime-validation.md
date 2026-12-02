# Autonomous learning runtime validation

Run a bounded manual three-cycle observation on the existing real data root.
Use the same model, limit, macro database, seed SHA and exclusions as the
previous engine invocation. No new dataset or alternate seed is needed.

    PYTHONPATH="$PWD/src" python -m tris_market_event_intelligence.autonomous_continuous_learning_cli \
      --data-dir "$DATA" --macro-db "$DATA/economic.sqlite3" \
      --seed-sha256 0eecfcb85950682348401c335dac7d33c311f3ae744f579b4b4222b93945b235 \
      --model gemma4:e2b --limit 10 --cycles 3 --interval 300 --runtime-validation

The runtime mode operates under the same engine lock. It records a sealed
start inventory and a sealed result for each cycle under
autonomous-continuous-learning-v1/runtime-validation. A caught cycle error
records a failure and stops. A hard interruption may leave only the start
record. Re-running the same command resumes existing research checkpoints;
it does not modify previously sealed artifacts. No service is installed.

Reports compare immutable file hashes, cohort article IDs and body hashes,
feature checkpoint bindings, forecast/experience bindings and unique
recorded inference request IDs. They show new vs preserved checkpoints,
new forecasts, new compute reservation IDs, request token/timing evidence,
collection statuses, elapsed time, observed outcome memory and pending
cohorts. The existing engine remains responsible for story-overlap checks,
model identity verification, price integrity and maturity gates.
No raw evaluation prices are read by the runtime inventory itself.

A passed runtime check is not proof of predictive accuracy, successful
collection, coordinator lease release, or a completed restart experiment.
Inference counts are counts of newly sealed receipts, not full coordinator
journal counts; an interrupted unsealed request is not represented. A
no-eligible-articles cycle is valid, and all-busy collection is deferred.
Prior immature forecasts remain pending; no synthetic returns or memory
are added. A failure is never treated as a completed successful cycle.
No automated model promotion, live trading, or continuous activation.
