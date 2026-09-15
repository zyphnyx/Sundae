# LINE correctness batch — working ledger

Baseline: `727ed67`, inspected 2026-09-13. Unrelated working-tree edits preserved.
Status: investigation in progress; neither offline nor controlled end-to-end verified.

## Resumed 2026-09-15

- Prior broad run was rejected by automatic approval review because account
  usage was exhausted; no bypass attempted. User resumed after the reset.
- `85f5f37`: preserve safe short explicit Markdown overview titles. Four
  positive regressions failed before the correction; all ten title controls
  pass. Summary generation/retrieval/vector-search affected suites: 180 passed.
- `049facc`: committed 20 passing rejection delivery/persistence checks.
- Coverage ownership implementation remains under review, not committed.
  Its nine current tests pass, including real coverage selection with external
  fetch mocked; missing/reconstructed topic state and structural-boundary
  interpretation are still being reviewed.
- `2a5a98d`: recovered section navigation now emits canonical slices and exact
  offsets after sufficiency proof. Binding retains narrowly proven kind
  relaxation with actual ordinal, title, and active-run checks. Real Section 3
  follow-up answers; neighboring section, different ordinal, Chapter 3 and
  title mismatch controls reject. Root final review: 65 passed. Generic
  semantic locator matching remains unchanged.
- History ownership checks independently reject organization, bot, session,
  and user mismatches (five loader tests passed including metadata control).
- Fresh independent scenarios are being authored without access to the
  implementation or prior fixtures; none has been executed yet.

Live budget remains diagnostic 0/8, final 0/24. No deployment or push.

Coverage generation integration remains open: pass topic requirements through
the generator's existing required-ID groups for both streaming and nonstreaming.
LINE/widget user-message metadata is an initial planning snapshot, saved before
retrieval. Its unchanged standalone query supports history continuity; it must
not be mistaken for complete final retrieval/replay state. Controlled capture
must retain the returned PlannedRetrieval, including source bindings.

Coverage generation integration is now implemented in `f582d27`. It derives
per-topic groups from authoritative bindings and passes them through the
existing summary selection contract in both nonstreaming and streaming paths;
missing groups return the existing no-evidence response. Nineteen focused
coverage controls pass, including both generator modes and supplied/rebuilt
summary drafts. The change does not add public fields or a second engine.

The fresh frozen manifest is
`backend/evaluation/answer_acceptance/20260915/line_quality_independent.json`
with 24 cases (8 relevance, 8 conversation scope, 8 document overview), SHA256
`ca49bfcb94b9978c90911ce15f261f89c1c3489c54ea605abba43ac56da22cab`.
The synthetic stage capture ran all 24, but its disposition column is marked
development-only: injected sources and candidate wording do not prove model
quality, tenant isolation, OCR, delivery, or live parity. Several supported
answers correctly appear as source-backed output even though the mechanical
abstention label cannot represent the full acceptance semantics. No acceptance
score is claimed from that capture.

Offline regression matrix after the three corrections: **136 passed, 1 existing
expected failure** in the combined coverage, scalar, context, navigation,
scope, conflict, and five-channel delivery suites. The affected summary,
retrieval, and vector-search suites add **180 passed**. This establishes offline
regression health only; controlled end-to-end verification has not run.

## Resumed 2026-09-14

Implemented locally, without push/deployment:
- `574cebd`: separate Thai demonstratives from document titles. Production
  coverage-route regression plus title/explicit-topic controls; 159 affected
  tests passed before subsequent corrections.
- `19432f9`: scalar binding and canonical revalidation reuse existing query
  satisfaction policy rather than weak structural-topic fragment overlap.
  Mixed-topic source reproduction rejects; supplied/serialized draft controls
  reject. Broad scalar/canonical/channel selection: 180 passed.
- `abb3320`: retain Thai explicit topics in ownership and ignore conversational
  particles in relevance. Restores a qualified warranty answer that the
  stricter policy initially rejected. Exact original leave wording with a
  synthetic source also answers while preserving its condition. 120 passed,
  one strict expected failure for an existing capacity-unit gap.
- `39f4fc3`: reject different numbers in otherwise identical scalar statements
  across source bindings; identical repeats remain answerable. Conditions and
  units remain in the compared statement. Different wording/unit conversion
  conflicts are not proved by this bounded check. 59 passed/one expected
  failure in the affected selection; six dedicated controls passed including
  supplied/serialized drafts. Initial reconstructed test had invalid duplicate
  source indices; fixed the test indices to match actual multi-source state.

These counts overlap and must not be added together.

Further reviewed corrections:
- `1fa500b`: route English document-topic inventory questions into existing
  overview acquisition. Three routing failures reproduced before correction;
  90 routing/orchestration controls passed afterward.
- `ab0b1fb`: accept source-owned relative temporal windows and explicit boolean
  vocabulary; reject neighboring boolean leakage. Markdown headings delimit
  scalar bodies and cannot themselves satisfy ordinary scalar questions,
  including supplied/serialized heading-only authority. Eleven new controls
  passed; adjacent selection 165 passed/one existing expected failure; root
  review selection 63 passed. No live quality claim follows from these counts.

Delivery persistence extension: 20 passed across five channel paths with
external services mocked. Saved assistant text equals delivered rejection and
Web/widget persistence contains no sources. Initial Web assertions omitted a
session, so production intentionally did not persist; corrected the fixture
to supply a synthetic session. No production change was needed.

H05 now has a real-navigation reproduction in
`test_line_quality_section_followup.py`; the recovered Section 3 slice is
source-owned and finalization accepts its receipt body. Adjacent section,
wrong ordinal, chapter-kind, and title-mismatch controls remain rejected.

### Independent evidence status

Frozen 24-case manifest:
`backend/evaluation/answer_acceptance/20260913/line_quality_frozen.json`, SHA256
`60aac08e633336c693960c32f9f58047f4f1c37ed6c7a1f198890a4b0a3afbbc`.
First boundary evaluation: **14/24**, not passed. It injects source/candidate
text and omits retrieval, navigation, OCR and transport. It cannot establish
cross-channel/live quality. Historical expectations/results are unchanged.

An isolated counterfactual replacing only the two ownership functions with
their baseline definitions scored 15/24. Only H08 changed pass-to-fail under
stricter relevance; the Thai particle correction fixes that regression.
This counterfactual is not a complete baseline replay.

Development rerun after Thai correction: **16/24**, remaining failures R06,
R07, R08, H05, O01, O02, O06, O07. Cases used for diagnosis/fixes are now
regression evidence and require fresh independent replacements. R06 was
subsequently corrected with dedicated tests; no updated aggregate score yet.
Results: `tmp/line-quality/acceptance-first.json`,
`ownership-counterfactual.json`, `development-after-context.json`.

Cross-channel rejection selection: **20 passed** in 65.05 seconds, including
Web, active/legacy streaming, widget and LINE with all external I/O mocked.
This checks rejected visible text/citations; actual LINE delivery is unverified.

An offline rerun was blocked by automatic approval review due to exhausted
usage. After user resumed it succeeded. A separate shell process creation
error was resolved by disabling login-shell initialization. No alternate
execution was used to bypass the approval rejection.

### Remaining work

- Run the committed diagnostic fixtures and independently review the frozen
  24-case source contracts. The synthetic capture is development evidence,
  not an acceptance score.
- Confirm the exact test organization, bot, document version, model/runtime,
  accounts, and LINE recipient for the controlled gate. No live execution is
  authorized by this batch yet; budget remains 0/8 + 0/24.
Rollback is by correction commit, newest dependency first: `f582d27` (coverage
ownership/generator), `2a5a98d` (recovered section provenance), `ab0b1fb`
(qualified scalar binding), `39f4fc3` (scalar conflicts), `abb3320`
(follow-up ownership), `19432f9` (scalar relevance), `85f5f37` (explicit short
headings), `1fa500b` (English overview routing), and `574cebd` (named-document
scope). `049facc` and `25f3fdb` are test/handoff artifacts. Roll back only the
relevant correction commit and preserve unrelated working-tree changes.
Never reset the dirty working tree or revert the merged baseline wholesale.

## Evidence recovered

Read-only Supabase browser inspection recovered the original 2026-09-12 HR
conversation and stored planning/acceptance metadata. No generation or LINE send
was executed. Raw conversation remains private; do not commit source documents.

- Overview was already DOCUMENT_OUTLINE, unchanged standalone question, followed
  by `no_evidence`. Classification failure is not established.
- Unsupported office opening-time question was FACT_QA with a required time slot
  and office-opening topic constraint. An unrelated resignation passage was
  persisted with `validated_model` and acceptance marked passed.
- Explicit annual-leave follow-up was FACT_QA and retained its own standalone
  question. Its immediate predecessor was the office-hours question, contrary
  to the earlier prose handoff. It returned `no_evidence`.
- Persisted metadata lacks retrieved parents, model input/output, historical
  active ingestion run, implementation/model fingerprint and stage timings.
  Stored assistant content does not independently prove actual LINE delivery.

## Experiments

1. Baseline verified; local artifacts directory has no September LINE captures.
2. SELECT against `platform` failed (nonexistent column); verified production
   schema uses `platform_source`, then recovered scoped session messages.
3. Synthetic office-hours question against an unrelated resignation source
   already abstains through planning/binding/finalization. Printing the result
   hit Windows encoding failure after the check returned true. This is a
   synthetic probe, not a faithful replay or proof the historical bug is fixed.

## Next work

Recover document/run identity without treating current parents as historical
retrieval. Reproduce named-document scope parsing and acquisition with offline
mocks; inspect relevance bypasses only against reproducible states. Freeze 24
fresh acceptance scenarios before candidate execution. Complete regression,
independent acceptance, and all channel checks before presenting the concrete
live gate. Live budget used: diagnostic 0/8, final 0/24.
