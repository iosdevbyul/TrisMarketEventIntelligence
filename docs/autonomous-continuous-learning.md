# Autonomous continuous learning — bounded research engine

Builds on the prospective channel experiment. This is a research
CLI, not a scheduler or a production service. It uses the existing unified
news/SEC/economic collector, existing Gemma extraction and TrisLocalAI
coordination, fixed historical training, source-only cohort selection,
immutable A/B forecast, actual Yahoo adjusted daily price collector, and
forward evaluator. No prior sealed forecast is rewritten.

Each cycle collects, resumes unfinished feature checkpoints, evaluates
mature prior cohorts, records terminal observed success/failure rows,
proposes an evidence-bounded channel hypothesis through Gemma, and seals
the next source-only cohort. An existing completed cohort is excluded by
article/body/story; external exposures not covered by the existing historical
manifests must be supplied with --exclude-run on the first invocation.
A local immutable config fixes those exclusions. No new data means no new
cohort. Unfinished batches resume in the same directory. No early scoring:
the earliest possible 1-session observation is four calendar days after the
market-local seal day; the existing scorer checks actual sessions and maturity.
A shared daily price snapshot serves pending cohorts. Incomplete coverage
is retained, never synthesized. Only terminal reports contribute to memory.

A candidate C accepts B for one evidenced channel transition and otherwise
uses A. A transition must have positive observed paired correctness gain
across at least two distinct articles; at least five observed articles
overall are required before the proposal. Gemma may abstain. The candidate
policy is fixed before new cohort selection and applied mechanically to
sealed A/B predictions without new inference. Candidate comparison uses
the same actual primary rows as A and B. This is a narrow adaptive policy
experiment, not online weight updates, independent external attestation,
or proof of causal news effects. Unseen cohorts are not assumed independent
in the statistical sense. No promotion occurs regardless of results.

Run once explicitly (no service activation):

    PYTHONPATH="$PWD/src" python -m tris_market_event_intelligence.autonomous_continuous_learning_cli \
      --data-dir "$DATA" --macro-db "$MACRO_DB" \
      --seed-sha256 0eecfcb85950682348401c335dac7d33c311f3ae744f579b4b4222b93945b235

Use the existing macro database path, and append any other exposure
directories with --exclude-run. The original forecast must reside in
prospective-channel-validation-v1 under DATA. The engine writes to
autonomous-continuous-learning-v1 and score artifacts in prior run
directories. A bounded manual --cycles 2 (maximum 10) is supported with
--interval >= 300 seconds. No launchd or automatic activation. Existing
optional yfinance dependency is needed for prices. SEC collection requires
its existing contact user-agent; partial collection is visible.
Each collection job is invoked separately through the existing supervisor.
A held per-job lock is reported as DEFERRED_LOCK_BUSY; other jobs still run.
Other exit errors and timeouts are recorded as FAILED; old reports are not
used to mark a failed or deferred invocation successful. Existing collectors
are not stopped, and their locks are never removed or bypassed. The cycle
continues using verified articles already present in the database.

Fixed historical training is reconstructed by the existing forecast CLI;
existing completed features are not re-inferred. Model fitting is not yet
cached across new cohorts. Prices are daily and benchmark observed sessions
proxy market calendars. Local checksums are not external attestation.
Candidate search is deliberately restricted to channel transitions; other
feature interventions and model refits require separate research protocols.
No main merge, model promotion, or investment execution.
