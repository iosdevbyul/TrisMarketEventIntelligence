# Market feedback case research

Read actual first-scored v2 H1/H5 paired logistic absolute-direction feedback:
    
    PYTHONPATH="$PWD/src" python -m tris_market_event_intelligence.market_feedback_report_cli --data-dir "$DATA"

The read-only report reconstructs each observed row from the original sealed
forecast and its bound evaluation report, rejects mismatches and duplicate
pairs, and shows original A/B features, predicted and actual directions,
stock and benchmark returns, publication and seal times, and paired accuracy.
Unscored includes pending, unavailable, and abstaining pairs; these are not
errors. No inference, price retrieval or model training occurs.

Future hypotheses receive deterministic samples of both successful and failed
cases for each eligible transition, with full aggregate counts and no
causal claims. The prompt change gives new hypotheses a distinct immutable
identity; old hypotheses and predictions remain untouched. The existing
candidate selection, minimum evidence gate and independent validation rules
are unchanged. A case sample is not proof of improvement. Existing primary
H1 only learning and H5 separate reporting remain. Legacy terminal feedback
without v2 pair records is not counted in this report.
Actual mature outcomes have not yet been obtained; tests are fixtures only.
No model promotion or service activation.
