# Experience-weighted model retraining

Opt in to one bounded continuous learning cycle with --experience-retraining.
A new batch freezes verified H1 cases before article selection and persists
them in the batch. The H1 absolute-direction D candidate uses baseline features
and actual historical plus mature feedback rows. A and B are unchanged;
C remains the existing channel selection policy. D is sealed inside the same
forecast and compute reservation. Old forecasts are never backfilled.

New observations are inverse-frequency weighted by market/symbol/entry/exit,
historical rows retain inverse article counts, class multipliers are clipped
to 0.5–2, and new weight mass is capped at 20% of historical weight both before
and after class reweighting. These are fixed research hyperparameters, not
optimized results. No independent data exists yet to prove improvement.
D abstains when no mature experience is eligible at target publication.
H5 and relative directions are unchanged. Evaluation reports A/B/D on the
same scored rows. C evaluation remains separate in the existing engine.
No service activation or promotion. Historical publication-window labels
differ from forward seal-window labels; this distribution shift remains.
No new historical temporal holdout experiment is included in this change.
