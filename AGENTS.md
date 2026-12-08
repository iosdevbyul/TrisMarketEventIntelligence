# Development instructions — TrisMarketEventIntelligence

Read [PROJECT_CHARTER.md](PROJECT_CHARTER.md) and [config/active_research_scope.json](config/active_research_scope.json) before planning, editing, or reviewing any code. The charter remains authoritative; this scope lock narrows the current research work, not the mission or historical acceptance gates.

## Mission lock
The only primary goal is to improve AI event-based market direction prediction through real subsequent stock, sector, index and ETF prices and independently evaluated learning. Economic interpretation, collection, audit, documentation and infrastructure are supporting means, not substitute outcomes. News/source-only prediction remains the default; no indiscriminate context expansion.

## Active research lock
- Work on exactly the active problem in the scope JSON. Read its acceptance criteria and non-goals. Identify existing functionality first; reuse it. Every change must directly serve an acceptance criterion or an evidenced minimum blocker.
- Preserve immutable forecasts, prices, experiences, source provenance, time cutoffs, TrisLocalAI coordination and protected validation data. Never read future outcomes during extraction, overwrite prior predictions, or infer causality from realized prices.
- Before each PR, state scope ID, hypothesis/question, actual evidence (or PENDING with precise local run), acceptance and non-goals in the PR description. Report actual article/target/window counts, matched metrics, counterexamples, uncertainty and remaining blockers; tests and CI are software evidence only.
- No automatic model promotion, trading, service activation or unauthorized main changes. Do not declare a problem solved because a report or PR exists.
- If a proposed change is unrelated or next-phase work, STOP and defer. A scope exception or transition requires explicit user authorization recorded in a separate governance-only PR. Do not self-authorize or silently expand the allowed paths. A genuine blocker gets a minimal, evidence-linked approved exception.
- R1–R7 are supporting research directions; P1–P5 problem order is the active execution plan. P5 validation rules apply throughout. P1-1 must report real findings before choosing P1-2 or another problem.
- CI scope check enforces changed-path boundaries; it does not certify scientific merit or user authorization. Reviewer must verify purpose, evidence, authorization, CI and local results before merging/advancing. Do not bypass or disable the guard to pass CI.

## Pre-PR validation gate
- Before opening a PR or updating an open PR with a candidate commit, run the actual Ruff check (`ruff check .`), pytest suite (`pytest -q`), source-linked benchmark, and distribution build using the repository's dev dependencies. Fix and recheck failures before publishing the candidate. Do not substitute reading the code for executing these checks.
- When the editing environment cannot execute the repository tests, use a separate `preflight/<work-branch>` branch pointing to the exact candidate commit. The CI workflow on preflight pushes runs the same lint, tests, benchmark, and build on Python 3.11. Verify the completed successful push run and job results for that exact SHA before creating/updating the work PR. A failed or unavailable preflight is a blocker; fix and rerun on the preflight branch, not on the PR branch. Do not claim checks passed without execution evidence.
- Keep the ordinary PR CI (Python 3.11/3.12/3.13 and active research scope gate) unchanged. Preflight is additional early validation, not a substitute for PR CI, actual Mac-data research, or scope approval. Record the matching preflight run/commands and SHA in the PR. Never run live collection, inference, or trading to satisfy preflight. Use one preflight branch per work branch and reuse it; no unrelated ref or main updates.
