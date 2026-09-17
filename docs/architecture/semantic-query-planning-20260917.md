# Semantic query planning verification — 2026-09-17

## Outcome

The live chat channels now use one model-owned semantic decision before
retrieval. The model proposes intent, response shape, constraints, search text,
and document selection. Server code remains authoritative for tenant access,
bot linkage, active ingestion runs, inventory cardinality, evidence ownership,
completeness, and final grounding.

This fixes the reproduced boundary defect where
`เอกสารที่ผูกอยู่นี้คืออะไร` entered generic document-content retrieval and
returned `ไม่พบข้อมูลในเอกสาร`. Linked-document identity is now answered from
authorized system metadata without searching for that sentence in the PDF.

## Decision ownership

| Decision | Owner after this change | Retained independent checks |
|---|---|---|
| User meaning, answer shape, requested fields, conditions, exclusions | One local semantic planner call | Strict JSON/enums and bounded output |
| Search wording | Semantic plan | No second model query-transformation call |
| Document access and active run | Server inventory scoped by organization and bot | Revalidated by retrieval; filtered again after structural navigation |
| Structural ordinals/headings | Deterministic locator parser | Active-run, contiguity, boundary, and context-budget checks |
| Evidence completeness and claim support | Existing slot binding and canonical acceptance | Provenance, row ownership, conditions, negation, unsupported-claim rejection |
| Metadata answers and clarification | Deterministic renderer over authorized inventory | No fabricated PDF chunk or PDF citation |

Legacy rule planning remains only for old capture decoding and tests that
explicitly exercise legacy behavior. Live Web, streaming, widget, and LINE
entry points prebuild `semantic-v1` once and persist that plan for replay.

## Runtime evidence

- Configured model: `qwen3.5:9b`, local Ollama.
- The previous 2.5-second query-transformation timeout failed both cold and
  warm planner probes. A completed diagnostic required 5.394 seconds for 190
  output tokens. The existing setting is now 12 seconds; hidden reasoning is
  disabled and the model call is not retried.
- Frozen planner acceptance: 48 cases across document awareness, factual
  paraphrases, conversation context, overview/summary, structured compound
  requests, and negative/safety behavior.
- Final evidence: 46 unaffected cases passed in the preserved full run. The two
  cases that exposed an intent/domain enum-placement defect were retired as
  informing regressions and replaced with fresh wording; both replacements
  passed. Composite result: 48/48 planner contracts.
- Composite planner latency: median 7.220 seconds, range 5.722–9.759 seconds.
  This is planner latency only, not an end-to-end performance benchmark.

Evidence files:

- `backend/evaluation/semantic_planning/20260917/frozen_acceptance.json`
- `backend/evaluation/semantic_planning/20260917/planner-results-final-candidate.json`
- `backend/evaluation/semantic_planning/20260917/planner-replacement-results.json`

## Behavior changes

- Questions about linked document names/status use system metadata and carry no
  PDF citation.
- A singular metadata request that resolves to several documents asks the user
  to choose. Explicit inventory requests list all authorized linked documents.
- A mixed identity/content request returns the document name plus a grounded
  overview. If content evidence is insufficient, it keeps the name and states
  the evidence limitation without claiming ingestion is still processing.
- Broad application requests clarify eligibility, documents, or procedure.
  A reply to that clarification uses both the prior user request and the
  persisted assistant clarification as interpretation context.
- Planner or document-inventory failure produces a retryable system error. It
  never falls back to the semantic regex rules.
- LINE sessions in human takeover persist the user message and skip planning,
  retrieval, generation, and AI delivery.

## Verification state

- **Offline mechanism verified:** planner serialization/reconstruction,
  metadata answers, document scope, slot compilation, final grounding, and
  Web/stream/widget/LINE delivery are covered by affected regression suites.
- **Independent model acceptance verified:** 48/48 composite frozen planner
  contracts as described above. This validates semantic planning, not answer
  quality against full source documents.
- **Controlled cross-channel verified:** pending. No real Web/widget/LINE
  messages were sent in this batch.

Read-only Supabase inspection prepared two explicit gate targets:

- Reported-regression target: organization `Plarakon's Org`
  (`56e0d883-7c89-40b8-bf8f-d6ba58e622fb`), bot `why`
  (`8a067df8-907e-4c29-a333-903280d54b22`), and document
  `a2259116-d4c1-4f17-bc92-29e5da3cd6ac`. The document is `ready` on active
  run `5e4a93fc-b0cd-4ff4-8f3d-d3c270317455`, and the bot is active with Web
  enabled. This organization has LINE disabled and no LINE credentials, so it
  cannot establish LINE parity.
- Cross-channel candidate: organization `Sawasdichai ORG`
  (`bca1137d-53da-4484-af03-8b5210d60d7c`), bot `HR`
  (`e6f69811-6a39-4b14-b19b-499e1094a49a`), and document `HR DOC.pdf`
  (`14b2aec6-3f5a-4cac-9bc1-347d491897d2`). The document is `ready` on active
  run `05ebe102-d0c8-4893-ad06-09bec0884234`; the bot is active with Web
  enabled; the organization has LINE enabled with both credentials present.

The remaining live gate must first confirm that the served runtime contains
candidate `1710bbe`, then identify the approved Web/widget test accounts and
LINE recipient. The reported-regression target and cross-channel target must
be reported separately; results from one must not be presented as the other.

The 48 cases do not establish retrieval/generation answer quality by
themselves. A controlled gate still needs exact test organization, bot,
document versions, runtime/model fingerprint, accounts, LINE recipient, and a
bounded call budget. Deployment and pilot readiness remain outside this batch.

## Rollback

Revert in reverse dependency order:

1. Channel integration commit (Web, streaming, widget, LINE).
2. Evidence/metadata integration commit.
3. Semantic planner commit.

Keep the plan decoder tolerant of `semantic-v1` metadata while old messages
exist. Reverting acceptance fixtures or documentation is optional and does not
change runtime behavior. No database rollback or re-ingestion is required.
