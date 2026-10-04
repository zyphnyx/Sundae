# PLAN5 implementation experiments

## Integration baseline — 2026-10-04

- Source: `445b7eb` plus six files preserved privately before edits; four task commits followed by merge `6b3a1cf` of `200f312`.
- Merge is source-equivalent to the preserved working tree. The evaluator conflicts retain source provenance, cached-judge validation, and holdout disclosure restrictions.
- Full offline baseline: 2,453 passed, eight failed; zero real HTTP requests. Private XML and transport logs: `scratch/plan5-implementation-20261004/`.
- Existing failures: readiness locked runtime, LINE section followup, two migration lineage assertions, production-route fixture, and three scalar qualification-boundary tests.
- These failures remain correctness risks, especially scalar qualification preservation; they are not quality qualification evidence.

## Outcome reporting

- Failure class: final operational failure misclassified as factual refusal; delivered partial/degraded facts excluded from answered-negative accounting.
- Reproduction: the harness infers refusal from strategy/messages and requires acceptance `pass` for answered; lean finalization maps generation/review failures to insufficient evidence.
- Disproof: a successful automatic retry must retain ANSWERED/REFUSED; a degraded factual answer must still count as answered.
- Experiment: synthetic harbor and laboratory responses, final protocol errors, recovered attempts, partial scope, and all contract outcomes. Test the shared classifier through finalization and benchmark scoring.
- Expected effect: corrected accounting, no claim of model accuracy improvement.

## Qualification preparation

- Failure class: absent provenance/adjudication or repeated holdout use can authorize a release without independent evidence.
- Experiment: aggregate-only synthetic paired runs with missing, mismatched, failed, and complete evidence. Never read private holdout case text.
- Missing external prerequisites leave qualification pending; deterministic tests cannot qualify lean.
