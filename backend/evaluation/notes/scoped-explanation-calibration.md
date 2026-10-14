# Scoped explanation calibration — 2026-10-14

Failure class: `STRUCTURAL_SCOPE_DRIFT`. Quality qualification remains pending.

## Observed mechanism

Captured web metadata classified an explanation of a single structural scope as
`DOCUMENT_SUMMARY`, with document-level bounded-summary obligations. The successful
content request took deterministic section extraction. Both original web requests
used Legacy; the Master 33 candidate used Lean. No raw rejected web draft was
persisted, so the final internal cause of the original rejection is unresolved.

Independently, Lean selected its document-summary prompt from answer shape before
considering locator scope. That deterministic selection contradicted a scoped
explanation even with a correct planner decision.

## Implementation

- The semantic planner now classifies intent by scope independently of operation.
  Structural content explanations and summaries use section lookup; comparisons
  and whole-document overviews with section emphasis retain their own intents.
- `_generation_prompt` is shared by context budgeting and generation. Scoped
  section/fact requests do not select the document-summary prompt merely because
  their output shape is summary. Table row/unit support stays required; scoped
  table prompts additionally require locator heading/body support.
- Locator prompts distinguish filenames and structural reference labels from
  substantive answer content and named entities. This addresses a synthetic
  draft that named its source filename as an unsupported entity. Verification
  gates, entity aliases, expected existing test values and benchmark data are
  unchanged.

## Development evidence

Two newly authored documents: chamber cleaning instructions (Article 241) and
equipment return instructions (Article 318). They contain unrelated next articles.
They are independent synthetic development sources, not holdout evidence.

- Actual local `qwen3.5:9b` planner: 12/12 decisions passed, covering extraction,
  explanation, scoped summary, comparison, whole-document overview with section
  emphasis, and requests for unavailable ordinals. The latter checks planner
  classification only; it does not prove answer abstention.
- Initial scoped generation: 1/2 accepted. One draft included the filename and
  translated locator label as named entities; deterministic verification rejected
  it before semantic review (`lean_unsupported_entity`). Artifact:
  `scratch/step2-scoped-explanations-live.json`.
- After the generic metadata instruction, scoped generation plus actual semantic
  review accepted 2/2. The 12 unchanged planner decisions were replayed from the
  initial artifact, not regenerated. Artifact:
  `scratch/step2-scoped-explanations-final.json`.
- Local structural resolution/navigation used synthetic parents. Database-backed
  retrieval and the original web workload were not exercised. One accepted answer
  retained an English quotation alongside Thai explanation; prose quality has not
  been independently scored.

## Verification

- Affected Lean, semantic planner and orchestration regression suite:
  708 passed, 7 live tests deselected (before the final metadata instruction).
- Final focused scope, locator and count-calibration suite: 46 passed, including
  two negative tests proving source filenames are still rejected as unsupported
  entities before review.
- Final AST evaluation leakage scanner: CLEAN. `git diff --check`: passed.
- The first sandbox test invocation stalled during Windows asyncio initialization;
  it was stopped. Completed tests ran with the offline transport plugin outside
  that sandbox. The stalled invocation is not product failure evidence.

Reproduce from repository root, with `PYTHONPATH=backend`:

```powershell
backend\venv\Scripts\python.exe backend/evaluation/check_scoped_explanations.py
backend\venv\Scripts\python.exe backend/evaluation/check_scoped_explanations.py --cached-plans scratch/step2-scoped-explanations-live.json --output scratch/step2-scoped-explanations-final.json
backend\venv\Scripts\python.exe backend/scripts/check_eval_leakage.py
```

No Full Master 33 or independent holdout run was performed for this change.
Do not infer aggregate quality gains or successful original-web reproduction from
these development checks. Original-workload validation remains outstanding.
