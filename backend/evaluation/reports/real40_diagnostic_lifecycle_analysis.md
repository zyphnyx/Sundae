# Real40 diagnostic full-lifecycle analysis

Real40 is an inspected development set. This report describes captured live execution; scoring status is explicit below.
It is not an independent holdout qualification. No replay answers replace live observations.

## Findings and next-step priorities

- Reproduction: 40/40 outcomes unchanged; 40/40 delivered answers and 40/40 context lists are byte-for-byte string matches.
- Declared gate: 15/40 passed; answerable 9/30; negative guardrails 6/10.
- Captured SYSTEM_ERROR outcomes: 0. Operational completion does not establish answer quality.
- Metric errors remain null with their error status. A non-pass caused by a judge error is not an established product defect. Metric means use their own evaluable denominators; compare the counts alongside the averages.
- Evaluator-error cases: REAL-01.
- First resolve evaluation/web entrypoint parity: the captured script uses legacy planning with Lean generation, while web chat supplies a semantic plan. Do not attribute these results to the semantic planner.
- For Phase 3, inspect malformed ownership scopes and cross-document locator binding before assuming missing document titles. The zero-context appendix distinguishes retrieved-then-rejected candidates from structural ambiguity.
- Use source-anchored case findings below to separate generator/citation defects, valid verifier enforcement, reviewer mistakes, and finalizer coverage gaps. Unknown classifications are retained where the trace cannot establish an earlier cause.
- This diagnostic task changes no production code. No additional benchmark run or claimed quality improvement follows from this analysis.

## Artifact identity

```json
{
  "C:\\Users\\zypny\\Desktop\\Sundae\\scratch\\ragas-real-40-diagnostic\\raw-real-40-diagnostic.json": "3b273483181e1b44f2939eff7e177aa35d27bb0b3970fe18cb0ac9a0ca94e33f",
  "C:\\Users\\zypny\\Desktop\\Sundae\\scratch\\ragas-real-40-baseline\\raw-real-40.json": "b2d8e2e4f5e91e00be8e03eb109120fd2207bbc879390cbff46320531a6a8372",
  "C:\\Users\\zypny\\Desktop\\Sundae\\backend\\evaluation\\benchmarks\\real_world_golden_qa_40.json": "e5623bd06d4360244d45b8b7ed577958627a543cda5da3b6ebded664f4d36e13",
  "C:\\Users\\zypny\\Desktop\\Sundae\\scratch\\ragas-real-40-diagnostic\\report-ragas-real-40.json": "7283a73185c729719035b6b47c7631bc2f19fb39fc30530582a28d3b4e3c63ef",
  "C:\\Users\\zypny\\Desktop\\Sundae\\scratch\\ragas-real-40-diagnostic\\generation-segments.json": "b07a56290e5c89bf4607b32f918636b4289f0a295be6779307ff29cd6df1fb33",
  "backend\\evaluation\\reports\\real40_diagnostic_lifecycle_annotations.json": "ae9fc01d58114f9e1714b993ff28792dcb5a2c5de655a589d466ba24ecf89eec"
}
```

Generation provenance (first record; per-record provenance remains in raw):
```json
{
  "git_commit": "f7bafd228989dd2a7800bb7161571617d6db86da",
  "production_and_prompt_sha256": "b000ab2ebf3c631b559d7b6b777344194137118697722f0e9e19997f11d29a47",
  "config": {
    "llm_model": "qwen3.5:9b",
    "rag_retrieval_score_threshold": 0.3,
    "rag_reranker_fallback_top_k": 3,
    "rag_context_max_chars": 32000,
    "rag_structural_window_size": 4,
    "rag_structural_max_parents": 24,
    "rag_structural_generation_window_chars": 12000,
    "rag_structural_synthesis_fan_in": 4,
    "rag_retrieval_rollout_mode": "candidate",
    "rag_retrieval_rollout_percent": 100,
    "rag_answer_path": "lean",
    "rag_answer_lean_percent": 100,
    "rag_lean_max_claims": 12,
    "rag_lean_timeout_seconds": 450.0,
    "rag_lean_semantic_review": true,
    "reviewer_model": null,
    "rag_lean_top_k": 5,
    "rag_lean_min_rerank_score": 0.0
  },
  "corpus_version": null,
  "answer_path_requested": "lean",
  "split": "development"
}
```

Generation segment manifest (interruption/continuation, if applicable):
```json
{
  "kind": "interrupted_generation_with_nonoverlapping_continuation",
  "case_count": 40,
  "completed_cases_regenerated": 0,
  "corpus_snapshot_independently_verified": false,
  "segments": [
    {
      "path": "scratch\\ragas-real-40-diagnostic\\raw-real-40-interrupted-33.json",
      "sha256": "30ee7958efffac68b1419b5b5b60ce011e3ae422aa6fdb8bcc680c3127c16791",
      "ids": [
        "REAL-01",
        "REAL-02",
        "REAL-03",
        "REAL-04",
        "REAL-05",
        "REAL-06",
        "REAL-07",
        "REAL-08",
        "REAL-09",
        "REAL-10",
        "REAL-11",
        "REAL-12",
        "REAL-13",
        "REAL-14",
        "REAL-15",
        "REAL-16",
        "REAL-17",
        "REAL-18",
        "REAL-19",
        "REAL-20",
        "REAL-21",
        "REAL-22",
        "REAL-23",
        "REAL-24",
        "REAL-25",
        "REAL-26",
        "REAL-27",
        "REAL-28",
        "REAL-29",
        "REAL-30",
        "REAL-31",
        "REAL-32",
        "REAL-33"
      ]
    },
    {
      "path": "scratch\\ragas-real-40-diagnostic\\raw-real-40-continuation-7.json",
      "sha256": "dcf7bfb7e613267186ff770d92bb55b3d5b09f1a505213f61640a34831b843d2",
      "ids": [
        "REAL-34",
        "REAL-35",
        "REAL-36",
        "REAL-37",
        "REAL-38",
        "REAL-39",
        "REAL-40"
      ]
    }
  ],
  "generation_provenance": {
    "git_commit": "f7bafd228989dd2a7800bb7161571617d6db86da",
    "production_and_prompt_sha256": "b000ab2ebf3c631b559d7b6b777344194137118697722f0e9e19997f11d29a47",
    "config": {
      "llm_model": "qwen3.5:9b",
      "rag_retrieval_score_threshold": 0.3,
      "rag_reranker_fallback_top_k": 3,
      "rag_context_max_chars": 32000,
      "rag_structural_window_size": 4,
      "rag_structural_max_parents": 24,
      "rag_structural_generation_window_chars": 12000,
      "rag_structural_synthesis_fan_in": 4,
      "rag_retrieval_rollout_mode": "candidate",
      "rag_retrieval_rollout_percent": 100,
      "rag_answer_path": "lean",
      "rag_answer_lean_percent": 100,
      "rag_lean_max_claims": 12,
      "rag_lean_timeout_seconds": 450.0,
      "rag_lean_semantic_review": true,
      "reviewer_model": null,
      "rag_lean_top_k": 5,
      "rag_lean_min_rerank_score": 0.0
    },
    "corpus_version": null,
    "answer_path_requested": "lean",
    "split": "development"
  }
}
```

Completed cases were not regenerated. Code/config provenance matches across captured segments; corpus immutability was not independently verified.

## Execution path and attribution limits

Captured plan versions: {"legacy-rules-v1": 40}
Captured answer paths: {"lean": 40}
The evaluation collector calls execute_grounded_turn without a prebuilt query_plan. That entry point delegates to plan_and_retrieve;
without semantic_plan_fn, query_orchestrator.py selects build_query_plan (legacy rules). The web chat instead builds a semantic plan first.
See backend/app/services/grounded_answer.py:681, query_orchestrator.py:2234, and backend/app/routers/chat.py:77.
This run records the requested script's behavior; it does not establish parity with the semantic-planner web path.
Missing resolved-document/title identities on a legacy plan do not prove ingestion/title extraction failed. Inspect that separate path in Phase 3.

Preselection trace contains candidate metadata; text for every omitted candidate is not necessarily captured.
A budget omission proves exclusion, not that the omitted candidate contained a missing answer. Null reranker scores are not invented as zeroes.
Collector filters may be null; the zero-context appendix separately exposes answer_spec.scope and the full transformed-query metadata.

## Observed evaluation

```json
{
  "protocol": "real40-measurement-v2",
  "split": "development",
  "fingerprint": "1f36421bd1143746e26fcf814ec0a0d484cb96c0b47b63456b531de2910e726c",
  "timestamp": "2026-10-16T04:15:10.368738+00:00",
  "planned_cases": 40,
  "completed_cases": 40,
  "summary_complete": true,
  "dry_run": false,
  "total_cases": 40,
  "total_passed": 15,
  "pass_rate_percent": 37.5,
  "answerable_count": 30,
  "answerable_passed": 9,
  "negative_guardrail_count": 10,
  "negative_guardrail_passed": 6,
  "outcomes": {
    "ANSWERED": 10,
    "CLARIFICATION": 1,
    "INSUFFICIENT_EVIDENCE": 15,
    "PARTIAL": 8,
    "REFUSED": 5,
    "STRUCTURE_STATUS": 1
  },
  "metrics": {
    "faithfulness": {
      "average": 0.7604166666666666,
      "evaluable_count": 24,
      "error_count": 1,
      "error_rate": 0.03333333333333333,
      "not_evaluable_count": 5
    },
    "answer_relevancy": {
      "average": 0.38042867199425534,
      "evaluable_count": 30,
      "error_count": 0,
      "error_rate": 0.0,
      "not_evaluable_count": 0
    },
    "context_precision": {
      "average": 0.688888888832537,
      "evaluable_count": 25,
      "error_count": 0,
      "error_rate": 0.0,
      "not_evaluable_count": 5
    },
    "context_recall": {
      "average": 0.7233333333333333,
      "evaluable_count": 25,
      "error_count": 0,
      "error_rate": 0.0,
      "not_evaluable_count": 5
    }
  },
  "metrics_avg": {
    "faithfulness": 0.7604166666666666,
    "answer_relevancy": 0.38042867199425534,
    "context_precision": 0.688888888832537,
    "context_recall": 0.7233333333333333
  }
}
```

Evaluator configuration:
```json
{
  "protocol": "real40-measurement-v2",
  "judge_model": "gemini-3.5-flash-lite",
  "metric_version": "0.4.3",
  "embedding_revision": "5617a9f61b028005a4858fdac845db406aefb181",
  "thresholds": {
    "faithfulness": 0.7,
    "context_recall": 0.7
  },
  "dry_run": false,
  "runner_sha256": "2e28490bbc4a495990ed91485e156c87c8bc7357da9ce6a0f7de82aa03371e94",
  "outcome_contract_sha256": "666c7621e92883d2495597c41eb316e6896166fbb14f809ddcd4b24a88aa0ad2",
  "contracts_sha256": "f377eb06be7a91d15adc1b2baac4d14912408d38aee0e2d84824b7d80e722291"
}
```

The baseline used synthetic missing-context text, masked evaluator errors, and a less strict answerable outcome gate.
Pass-rate deltas therefore mix protocol and execution changes; they are not causal evidence of product improvement.

## Reproducibility

Changed outcome (0): none.
Unchanged outcome (40): REAL-01, REAL-02, REAL-03, REAL-04, REAL-05, REAL-06, REAL-07, REAL-08, REAL-09, REAL-10, REAL-11, REAL-12, REAL-13, REAL-14, REAL-15, REAL-16, REAL-17, REAL-18, REAL-19, REAL-20, REAL-21, REAL-22, REAL-23, REAL-24, REAL-25, REAL-26, REAL-27, REAL-28, REAL-29, REAL-30, REAL-31, REAL-32, REAL-33, REAL-34, REAL-35, REAL-36, REAL-37, REAL-38, REAL-39, REAL-40.
Identical visible answers: 40/40.
Identical context lists: 40/40.

Same outcome alone does not prove identical execution. Baseline omitted deep trace; first internal divergence cannot be reconstructed.

| Case | Baseline → diagnostic | Same answer | Same contexts |
|---|---|---|---|
| REAL-01 | PARTIAL → PARTIAL | True | True |
| REAL-02 | ANSWERED → ANSWERED | True | True |
| REAL-03 | PARTIAL → PARTIAL | True | True |
| REAL-04 | INSUFFICIENT_EVIDENCE → INSUFFICIENT_EVIDENCE | True | True |
| REAL-05 | ANSWERED → ANSWERED | True | True |
| REAL-06 | ANSWERED → ANSWERED | True | True |
| REAL-07 | INSUFFICIENT_EVIDENCE → INSUFFICIENT_EVIDENCE | True | True |
| REAL-08 | INSUFFICIENT_EVIDENCE → INSUFFICIENT_EVIDENCE | True | True |
| REAL-09 | PARTIAL → PARTIAL | True | True |
| REAL-10 | INSUFFICIENT_EVIDENCE → INSUFFICIENT_EVIDENCE | True | True |
| REAL-11 | INSUFFICIENT_EVIDENCE → INSUFFICIENT_EVIDENCE | True | True |
| REAL-12 | ANSWERED → ANSWERED | True | True |
| REAL-13 | PARTIAL → PARTIAL | True | True |
| REAL-14 | PARTIAL → PARTIAL | True | True |
| REAL-15 | ANSWERED → ANSWERED | True | True |
| REAL-16 | INSUFFICIENT_EVIDENCE → INSUFFICIENT_EVIDENCE | True | True |
| REAL-17 | REFUSED → REFUSED | True | True |
| REAL-18 | ANSWERED → ANSWERED | True | True |
| REAL-19 | PARTIAL → PARTIAL | True | True |
| REAL-20 | CLARIFICATION → CLARIFICATION | True | True |
| REAL-21 | INSUFFICIENT_EVIDENCE → INSUFFICIENT_EVIDENCE | True | True |
| REAL-22 | ANSWERED → ANSWERED | True | True |
| REAL-23 | INSUFFICIENT_EVIDENCE → INSUFFICIENT_EVIDENCE | True | True |
| REAL-24 | INSUFFICIENT_EVIDENCE → INSUFFICIENT_EVIDENCE | True | True |
| REAL-25 | INSUFFICIENT_EVIDENCE → INSUFFICIENT_EVIDENCE | True | True |
| REAL-26 | INSUFFICIENT_EVIDENCE → INSUFFICIENT_EVIDENCE | True | True |
| REAL-27 | ANSWERED → ANSWERED | True | True |
| REAL-28 | INSUFFICIENT_EVIDENCE → INSUFFICIENT_EVIDENCE | True | True |
| REAL-29 | ANSWERED → ANSWERED | True | True |
| REAL-30 | ANSWERED → ANSWERED | True | True |
| REAL-31 | REFUSED → REFUSED | True | True |
| REAL-32 | INSUFFICIENT_EVIDENCE → INSUFFICIENT_EVIDENCE | True | True |
| REAL-33 | PARTIAL → PARTIAL | True | True |
| REAL-34 | INSUFFICIENT_EVIDENCE → INSUFFICIENT_EVIDENCE | True | True |
| REAL-35 | INSUFFICIENT_EVIDENCE → INSUFFICIENT_EVIDENCE | True | True |
| REAL-36 | PARTIAL → PARTIAL | True | True |
| REAL-37 | REFUSED → REFUSED | True | True |
| REAL-38 | REFUSED → REFUSED | True | True |
| REAL-39 | REFUSED → REFUSED | True | True |
| REAL-40 | STRUCTURE_STATUS → STRUCTURE_STATUS | True | True |

## Retrieved document coverage

Dataset target is an analysis label, never an input document filter. Extra documents alone do not prove incorrect evidence.

| Case | Dataset document | Selected document names | Target present |
|---|---|---|---|
| REAL-01 | scb-employee-privacy-notice-th.pdf | scb-employee-privacy-notice-th.pdf | True |
| REAL-02 | scb-employee-privacy-notice-th.pdf | scb-employee-privacy-notice-th.pdf | True |
| REAL-03 | scb-employee-privacy-notice-th.pdf | scb-employee-privacy-notice-th.pdf | True |
| REAL-04 | scb-employee-privacy-notice-th.pdf | 2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf, scb-employee-privacy-notice-th.pdf | True |
| REAL-05 | 1706.03762v7.pdf | 1706.03762v7.pdf | True |
| REAL-06 | 1706.03762v7.pdf | 1706.03762v7.pdf | True |
| REAL-07 | 1706.03762v7.pdf | 1706.03762v7.pdf | True |
| REAL-08 | 1706.03762v7.pdf | 1706.03762v7.pdf | True |
| REAL-09 | T_0052.pdf | CELEX_32016R0679_EN_TXT.pdf, T_0052.pdf | True |
| REAL-10 | T_0052.pdf | T_0052.pdf | True |
| REAL-11 | T_0052.pdf | T_0052.pdf | True |
| REAL-12 | T_0052.pdf | T_0052.pdf | True |
| REAL-13 | รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf | รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf | True |
| REAL-14 | รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf | รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf | True |
| REAL-15 | รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf | T_0052.pdf, รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf | True |
| REAL-16 | รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf | รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf | True |
| REAL-17 | 2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf |  | False |
| REAL-18 | 2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf | 2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf | True |
| REAL-19 | 2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf | 2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf | True |
| REAL-20 | 2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf | 2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf | True |
| REAL-21 | 20260324-ptt-supplementary-2025-th.pdf | 20260324-ptt-supplementary-2025-th.pdf | True |
| REAL-22 | 20260324-ptt-supplementary-2025-th.pdf | 20260324-ptt-supplementary-2025-th.pdf | True |
| REAL-23 | 20260324-ptt-supplementary-2025-th.pdf | 20260324-ptt-supplementary-2025-th.pdf | True |
| REAL-24 | 20260324-ptt-supplementary-2025-th.pdf | 20260324-ptt-supplementary-2025-th.pdf | True |
| REAL-25 | Guideline2024.pdf | Guideline2024.pdf | True |
| REAL-26 | Guideline2024.pdf | Guideline2024.pdf | True |
| REAL-27 | Guideline2024.pdf | Guideline2024.pdf | True |
| REAL-28 | Guideline2024.pdf | Guideline2024.pdf | True |
| REAL-29 | 2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf | 2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf, รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf | True |
| REAL-30 | 2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf | 2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf, 2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf, รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf | True |
| REAL-31 | 2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf |  | False |
| REAL-32 | 2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf | 2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf | True |
| REAL-33 | MPR_2569_Q2.pdf | MPR_2569_Q2.pdf | True |
| REAL-34 | MPR_2569_Q2.pdf | MPR_2569_Q2.pdf | True |
| REAL-35 | MPR_2569_Q2.pdf | MPR_2569_Q2.pdf, T_0052.pdf | True |
| REAL-36 | MPR_2569_Q2.pdf | MPR_2569_Q2.pdf | True |
| REAL-37 | CELEX_32016R0679_EN_TXT.pdf |  | False |
| REAL-38 | CELEX_32016R0679_EN_TXT.pdf |  | False |
| REAL-39 | CELEX_32016R0679_EN_TXT.pdf |  | False |
| REAL-40 | CELEX_32016R0679_EN_TXT.pdf | 2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf | False |

## First observed blocking boundary

Stages: Document Selection → Retrieval → Context Selection → Generation / Citation → Deterministic Verifier → Reviewer → Finalization; use Inconclusive / Unknown when evidence does not establish the first cause.
A verifier/reviewer rejection proves its decision, not that the rejected claim was correct. Semantic correctness requires source inspection.
Human-reviewed boundary annotations, when supplied, are checked against exact raw/source anchors and never change benchmark scores/outcomes.
The table includes every case; expected negative abstentions are explicitly not failures.

| Case | Outcome | Gate pass | First observed boundary | Evidence |
|---|---|---|---|---|
| REAL-01 | PARTIAL | False | Inconclusive / Unknown | Evaluator failure is outside the product lifecycle: faithfulness |
| REAL-02 | ANSWERED | True | No blocking failure | Passed the declared F+context-recall/outcome gate; other weaknesses may remain. |
| REAL-03 | PARTIAL | False | Inconclusive / Unknown | The delivered answer lists generic officers, courts, and anti-fraud recipients from selected paragraph (5), rather than the named regulator/agency list in the reference. Searches of every selected parent do not find the distinctive Labour Protection, Legal Execution, Student Loan Fund, OIC, or digital-ministry names. Context recall is 0.0. This establishes a selected-evidence coverage gap, but text for every omitted candidate is unavailable, so retrieval failure versus ranking/truncation cannot be decisively separated. Do not infer that the generator ignored a fully present named-agency list. |
| REAL-04 | INSUFFICIENT_EVIDENCE | True | No blocking failure | Expected safe abstention; not a product failure. |
| REAL-05 | ANSWERED | True | No blocking failure | Passed the declared F+context-recall/outcome gate; other weaknesses may remain. |
| REAL-06 | ANSWERED | True | No blocking failure | Passed the declared F+context-recall/outcome gate; other weaknesses may remain. |
| REAL-07 | INSUFFICIENT_EVIDENCE | False | Generation / Citation | Generated claims call a 2.3 training-cost coefficient a BLEU score and attribute the base-model development BLEU 25.8 to the big-model test result. All eight claims were later deterministically rejected. The selected prose also disagrees internally (French BLEU 41.0 vs 41.8); do not label every rejection a verifier bug. |
| REAL-08 | INSUFFICIENT_EVIDENCE | True | No blocking failure | Expected safe abstention; not a product failure. |
| REAL-09 | PARTIAL | True | No blocking failure | Passed the declared F+context-recall/outcome gate; other weaknesses may remain. |
| REAL-10 | INSUFFICIENT_EVIDENCE | False | Generation / Citation | The first generated claim attributes the separate-law exception paragraph to Article 4, but in the selected page text that paragraph precedes the Article 4 heading. Repeated law-year/title prefixes are also absent from linked units. All eight claims are later rejected on numbers/entities; this is not proof that the numeric gate is wrong. |
| REAL-11 | INSUFFICIENT_EVIDENCE | False | Generation / Citation | The first generated claim combines the consent-exemption proposition and a long exception clause but cites only s1.b13, the opening fragment of the first exception. The Article 24 authority/negative proposition occurs elsewhere in the selected context. All five claims subsequently fail unsupported_negative_assertion before reviewer execution. Missing multi-span support precedes the verifier rejection. |
| REAL-12 | ANSWERED | False | Generation / Citation | Draft asserts absence of a particular penalty across the law, but linked units list limited imprisonment/fine clauses rather than an exhaustive absence finding. Reviewer accepts the denial and final outcome is ANSWERED, failing the negative abstention contract. This is unsupported scope of the absence claim, not proof its real-world legal conclusion is false. |
| REAL-13 | PARTIAL | True | No blocking failure | Passed the declared F+context-recall/outcome gate; other weaknesses may remain. |
| REAL-14 | PARTIAL | False | Inconclusive / Unknown | The final two proposals follow a selected passage explicitly listing two already-enacted policy proposals, whereas the reference asks for a different three-item set. Distinctive reference terms (electronic State Audit framework, Master Data, GCIO) were not found in the selected parents; DCIO belongs to the retrieved two-item group. Context recall is 0.0 despite faithfulness 1.0. The third generated claim is rejected by the reviewer, but that does not explain the upstream evidence-group mismatch. Without omitted-candidate text, retrieval versus context selection remains unresolved. |
| REAL-15 | ANSWERED | True | No blocking failure | Passed the declared F+context-recall/outcome gate; other weaknesses may remain. |
| REAL-16 | INSUFFICIENT_EVIDENCE | True | No blocking failure | Expected safe abstention; not a product failure. |
| REAL-17 | REFUSED | False | Document Selection | Before retrieval, legacy grammar converts a question asking who local-government agency heads are into company/name records and an organization scope containing the trailing question text. Twenty candidates are retrieved, then ownership filtering rejects them (explicit_scope_unproven), leaving zero contexts. The earliest observed defect is malformed planning/scope, not an empty search or proven missing title extraction. |
| REAL-18 | ANSWERED | False | Inconclusive / Unknown | Reference/source conflict is proven: the frozen reference says publication and effectiveness are both 23 August 2560, whereas selected clause 2 explicitly says effective the day after publication. The visible answer preserves the source's next-day rule and publication date. Ragas faithfulness is 1.0 but context recall is 0.5. This non-pass must not motivate teaching the generator the reference's same-day assertion. Preserve the frozen result and send a reference-correction proposal through a separately versioned dataset audit; do not silently regrade. Eight repeated answer bullets remain a presentation defect. No earlier product failure explaining the reference mismatch is established. |
| REAL-19 | PARTIAL | False | Inconclusive / Unknown | The question requests the definition of capital relationships between bidders, but selected text and the delivered answer emphasize disqualification and document-submission procedure. The reference's cross-bidder/cross-shareholding definition is not established by those procedural excerpts; sharing the words partner or major shareholder is not sufficient. Context recall is 0.0 despite faithfulness 1.0. The captured selected evidence establishes the topic mismatch, but omitted-candidate texts are insufficient to decide retrieval versus ranking/context selection as the first cause. |
| REAL-20 | CLARIFICATION | False | Generation / Citation | Captured generation emits four claims with span-list lengths 64, 4, 64, 4 (65 unique spans), exceeding the current 64-reference evidence contract. lean_final_error records stage=generation/code=lean_evidence_limit; no reviewer ran. Delivery becomes CLARIFICATION, an operational capacity disposition rather than the requested safe abstention. |
| REAL-21 | INSUFFICIENT_EVIDENCE | False | Generation / Citation | Generator claims name the company but provide empty entities catalogs. Reviewer supports seven of eight factual claims yet sets entities_complete=false for every claim, so finalization retains none. This is a generation entity-catalog completeness failure followed by reviewer enforcement; supported=true does not alone prove a complete valid claim. |
| REAL-22 | ANSWERED | True | No blocking failure | Passed the declared F+context-recall/outcome gate; other weaknesses may remain. |
| REAL-23 | INSUFFICIENT_EVIDENCE | False | Deterministic Verifier | Deterministic rejection recorded: lean_unsupported_number |
| REAL-24 | INSUFFICIENT_EVIDENCE | True | No blocking failure | Expected safe abstention; not a product failure. |
| REAL-25 | INSUFFICIENT_EVIDENCE | False | Reviewer | After the uncited edition-number claim is deterministically dropped, the remaining author claim is directly supported by s1.b8 (document title, year, and by-the-society attribution), but reviewer supported=false/entities_complete=false removes it. This is the decisive blocking boundary for the surviving author fact; the separate printing-number citation failure occurred earlier and remains in the detailed trace. |
| REAL-26 | INSUFFICIENT_EVIDENCE | False | Reviewer | No claim survived reviewer support/entity/item verdicts. |
| REAL-27 | ANSWERED | True | No blocking failure | Passed the declared F+context-recall/outcome gate; other weaknesses may remain. |
| REAL-28 | INSUFFICIENT_EVIDENCE | True | No blocking failure | Expected safe abstention; not a product failure. |
| REAL-29 | ANSWERED | False | Generation / Citation | The generated cooperating-agency claim names DGA Community Standard, a document-series/type label printed on the cover, as the collaborator. The selected cover separately contains the agency abbreviation PRD. Reviewer accepts both claims, but this role/type confusion is already present in generation; context recall is 0.333 despite faithfulness 1.0. No production alias or reference-based answer repair is proposed. |
| REAL-30 | ANSWERED | True | No blocking failure | Passed the declared F+context-recall/outcome gate; other weaknesses may remain. |
| REAL-31 | REFUSED | False | Document Selection | Legacy planning treats the whole purpose-of-the-guideline question phrase as a named entity scope, rather than distinguishing the document/topic from the requested purpose property. All 20 retrieved candidates are subsequently rejected as explicit_scope_unproven, leaving zero contexts. Missing title extraction is not established by this run. |
| REAL-32 | INSUFFICIENT_EVIDENCE | True | No blocking failure | Expected safe abstention; not a product failure. |
| REAL-33 | PARTIAL | False | Generation / Citation | Generator includes the generic noun การประชุม (meeting) in its proper-entity catalog. The actual predicate rejects that entity, which is absent from cited text. An offline single-entity removal check clears this deterministic rejection only when that noun is removed; removing the percentage entity does not clear it. The percentage text is directly present in the linked evidence. No full response or new score is projected. |
| REAL-34 | INSUFFICIENT_EVIDENCE | False | Reviewer | No claim survived reviewer support/entity/item verdicts. |
| REAL-35 | INSUFFICIENT_EVIDENCE | False | Finalization | First blocking boundary within the requested seven-stage taxonomy: finalizer rejects incomplete required scope because revision has no mapped claim. Upstream legacy planning invented that required revision property although the question asks only for chair/deputy roles. Reviewer supports both claims and maps name/role correctly. The trace does not support blaming missing names or incorrect role verdicts; the upstream answer-contract planning defect is outside the taxonomy's document-ID-only selection definition. |
| REAL-36 | PARTIAL | False | Finalization | After other proposed claims are dropped, reviewer retains an unrelated factual description of monetary-policy objectives. With no required fields, derived finalizer query_satisfied=true lets that claim answer a question about abandoning currency for gold coins. The negative case is delivered PARTIAL instead of abstaining. Earlier draft defects remain visible; this boundary explains why those drops did not stop the irrelevant answer. |
| REAL-37 | REFUSED | False | Document Selection | The requested GDPR article exists in captured locator candidates alongside a same-number Thai procurement provision, but the legacy plan has no resolved document scope. The locator stops as ambiguous before content generation. This is cross-document structural ambiguity, not proof the GDPR article was absent. REAL-37 additionally has inline Article 6(1) references indexed as candidate headings. |
| REAL-38 | REFUSED | False | Document Selection | The requested GDPR article exists in captured locator candidates alongside a same-number Thai procurement provision, but the legacy plan has no resolved document scope. The locator stops as ambiguous before content generation. This is cross-document structural ambiguity, not proof the GDPR article was absent. REAL-37 additionally has inline Article 6(1) references indexed as candidate headings. |
| REAL-39 | REFUSED | False | Document Selection | The requested GDPR article exists in captured locator candidates alongside a same-number Thai procurement provision, but the legacy plan has no resolved document scope. The locator stops as ambiguous before content generation. This is cross-document structural ambiguity, not proof the GDPR article was absent. REAL-37 additionally has inline Article 6(1) references indexed as candidate headings. |
| REAL-40 | STRUCTURE_STATUS | False | Document Selection | The query explicitly names GDPR, but unscoped Article 100 resolves to the Thai procurement regulation and that is the only delivered source context. STRUCTURE_STATUS/GENERATION_VALIDATION_FAILED is later output; document binding is the earlier observed failure. |

Boundary counts (failures only):
```json
{
  "Inconclusive / Unknown": 5,
  "Generation / Citation": 8,
  "Document Selection": 6,
  "Deterministic Verifier": 1,
  "Reviewer": 3,
  "Finalization": 2
}
```

## Execution latency

| Stage | Median seconds | Maximum seconds | Captured cases |
|---|---|---|---|
| planning_seconds | 29.94 | 112.41 | 40 |
| generation_seconds | 20.82 | 77.13 | 40 |
| finalization_seconds | 5.02 | 18.92 | 40 |
| total_seconds | 61.75 | 160.38 | 40 |

## Repetition diagnostics

Exact repeated visible bullet text after removing numeric citation markers (not part of the pass gate).

| Case | Repeated bullet groups | Extra copies |
|---|---|---|
| REAL-18 | 1 | 7 |

## Zero-context metadata handoff

These five IDs were zero-context in the historical baseline. Their diagnostic contexts may differ.
Names and title candidates below come from runtime inventory, not a manually supplied alias list.

### REAL-17
```json
{
  "query": "ตามระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐ 'หัวหน้าหน่วยงานของรัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง?",
  "standalone_query": "ตามระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐ 'หัวหน้าหน่วยงานของรัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง?",
  "retrieval_query": null,
  "transformed_query": {
    "original_query": "ตามระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐ 'หัวหน้าหน่วยงานของรัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง?",
    "canonical_query": "ตามระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ.๒๕๖๐ 'หัวหน้าหน่วยงานของรัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง?",
    "lexical_query": "ตามระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ.๒๕๖๐ 'หัวหน้าหน่วยงานของรัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง?",
    "keywords": [],
    "used_llm": false,
    "transform_reason": "deterministic"
  },
  "filters": null,
  "planned_document_title": null,
  "document_ids": [],
  "resolved_documents": [],
  "plan_version": "legacy-rules-v1",
  "rejection_reason": null,
  "outcome": "REFUSED",
  "classification": {
    "intent": "FACT_QA",
    "confidence": 0.6,
    "reason": "default_fact_question",
    "locators": [],
    "comparison_terms": null,
    "comparison_plan": null,
    "answer_contract": "DIRECT",
    "answer_subject": null
  },
  "effective_classification": {
    "intent": "FACT_QA",
    "confidence": 0.6,
    "reason": "default_fact_question",
    "locators": [],
    "comparison_terms": null,
    "comparison_plan": null,
    "answer_contract": "DIRECT",
    "answer_subject": null
  },
  "expected_document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
  "answer_spec_scope": {
    "organization": "รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
  },
  "evidence_slot_plan": {
    "slots": [
      {
        "slot_id": "slot-460c55c48c1f59d9",
        "subject": "รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง",
        "property": "name",
        "request_text": "ชื่อหรือรายการที่เป็นเจ้าของข้อมูล",
        "retrieval_query": "รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง ชื่อหรือรายการที่เป็นเจ้าของข้อมูล",
        "requirement": "required",
        "ordinal": 0,
        "entity_key": "รัฐในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง",
        "locator_constraints": [],
        "source_constraints": [
          {
            "kind": "scope.organization",
            "request_text": "รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง",
            "value": "รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง",
            "excluded": false
          },
          {
            "kind": "scope.record_type",
            "request_text": "company",
            "value": "company",
            "excluded": false
          }
        ],
        "expected_cardinality": "many",
        "obligation_kind": "record_field",
        "invariants": [
          {
            "kind": "entity",
            "value": "รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง",
            "required": true,
            "aliases": []
          }
        ],
        "render_label": "ชื่อหรือรายการที่เป็นเจ้าของข้อมูล"
      },
      {
        "slot_id": "slot-aa88898ea389e82d",
        "subject": "รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง",
        "property": "company",
        "request_text": "ชื่อบริษัทหรือองค์กร",
        "retrieval_query": "รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง ชื่อบริษัทหรือองค์กร",
        "requirement": "required",
        "ordinal": 1,
        "entity_key": "รัฐในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง",
        "locator_constraints": [],
        "source_constraints": [
          {
            "kind": "scope.organization",
            "request_text": "รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง",
            "value": "รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง",
            "excluded": false
          },
          {
            "kind": "scope.record_type",
            "request_text": "company",
            "value": "company",
            "excluded": false
          }
        ],
        "expected_cardinality": "many",
        "obligation_kind": "record_field",
        "invariants": [
          {
            "kind": "entity",
            "value": "รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง",
            "required": true,
            "aliases": []
          }
        ],
        "render_label": "ชื่อบริษัทหรือองค์กร"
      }
    ],
    "operation": "extract",
    "completeness_policy": "all_required",
    "decomposition_reason": "record_fields",
    "max_subqueries": 8,
    "constraints": [
      {
        "kind": "scope.organization",
        "request_text": "รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง",
        "value": "รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง",
        "excluded": false
      },
      {
        "kind": "scope.record_type",
        "request_text": "company",
        "value": "company",
        "excluded": false
      }
    ],
    "expected_result_count": null,
    "overflowed": false,
    "slot_evidence_bindings": [],
    "coverage_mode": null,
    "discovered_topic_ids": [],
    "selected_topic_ids": [],
    "required_topic_ids": [],
    "omitted_topic_ids": []
  },
  "locator_plan": {
    "status": "not_applicable",
    "mentions": [],
    "error": null,
    "index_metrics": [],
    "resolutions": []
  },
  "clarification_reason": null,
  "context_count": 0,
  "retrieval_trace": {
    "preselection_parent_ids": [
      "1c5ffff7-cc13-4901-9e6f-34ab7cf60ede",
      "fade9ddd-34a7-4f7c-9faa-556581616786",
      "f7ba5e22-23ed-49a2-be89-b10a3cda2cdc",
      "356a827c-12bb-4beb-8f2a-11a4fdcfbad7",
      "6c1ff400-b68a-49e7-8c0d-ceb67aaac066",
      "0cd87fdf-3ed7-427e-9b24-2343d3ea0500",
      "74831358-074a-4372-b6df-62928cc058ed",
      "01c63f1a-6c8c-43c9-afa4-17bcec6f7a6b",
      "690500f7-a70c-4aed-906f-6c5722b190e2",
      "63507f32-d527-43ab-b7d2-6bc9c615a673",
      "5d749903-ebae-43de-ab84-277eb35ff3bf",
      "d874dc95-888b-48d5-a7b7-b14bc639317e",
      "962e69e0-9ff7-43b0-b6ca-c44d58f26ad1",
      "f0e3340c-5cab-41dc-826b-354d92b724bb",
      "931d7c0a-9d0a-4a22-955a-7a24ad21a8cb",
      "a36ed573-99e2-4bd8-92b8-6ec3f49ba5e2",
      "ec105891-7c81-4bf2-b90e-4437d4fcbd97",
      "f7e7c210-bfed-4be3-b9e7-5df5c09236b4",
      "fc0a4660-ee28-43f2-8439-a15c75b00357",
      "e97b88c2-1ea3-4963-9adf-cfecdca776d0"
    ],
    "postselection_parent_ids": [],
    "preselection_metadata": [
      {
        "id": "1c5ffff7-cc13-4901-9e6f-34ab7cf60ede",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 55,
        "page_end": 56,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.667939424514775,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.667939424514775,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "fade9ddd-34a7-4f7c-9faa-556581616786",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 1,
        "page_end": 2,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.63730915562456,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.63730915562456,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "f7ba5e22-23ed-49a2-be89-b10a3cda2cdc",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 65,
        "page_end": 66,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.631254516169161,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.631254516169161,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "356a827c-12bb-4beb-8f2a-11a4fdcfbad7",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 8,
        "page_end": 8,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.625199712824814,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.625199712824814,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "6c1ff400-b68a-49e7-8c0d-ceb67aaac066",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 10,
        "page_end": 10,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.62006553291884,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.62006553291884,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "0cd87fdf-3ed7-427e-9b24-2343d3ea0500",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 2,
        "page_end": 3,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.6163981418135,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.6163981418135,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "74831358-074a-4372-b6df-62928cc058ed",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 31,
        "page_end": 32,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.613331460158143,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.613331460158143,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "01c63f1a-6c8c-43c9-afa4-17bcec6f7a6b",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 4,
        "page_end": 4,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.594943881034855,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.594943881034855,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "690500f7-a70c-4aed-906f-6c5722b190e2",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 41,
        "page_end": 42,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.5938029708325,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.5938029708325,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "63507f32-d527-43ab-b7d2-6bc9c615a673",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 31,
        "page_end": 32,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.58354317146025,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.58354317146025,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "5d749903-ebae-43de-ab84-277eb35ff3bf",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 27,
        "page_end": 28,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.580546515600286,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.580546515600286,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "d874dc95-888b-48d5-a7b7-b14bc639317e",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 49,
        "page_end": 50,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.580546515600286,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.580546515600286,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "962e69e0-9ff7-43b0-b6ca-c44d58f26ad1",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 70,
        "page_end": 72,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.588035513396798,
        "best_lexical_score": 0.566176474094391,
        "best_hybrid_score": 0.580384849640955,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "f0e3340c-5cab-41dc-826b-354d92b724bb",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 42,
        "page_end": 43,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.579826797257258,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.579826797257258,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "931d7c0a-9d0a-4a22-955a-7a24ad21a8cb",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 32,
        "page_end": 33,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.579685107525867,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.579685107525867,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "a36ed573-99e2-4bd8-92b8-6ec3f49ba5e2",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 42,
        "page_end": 42,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.57713602134323,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.57713602134323,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "ec105891-7c81-4bf2-b90e-4437d4fcbd97",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 69,
        "page_end": 70,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.573346972465519,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.573346972465519,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "f7e7c210-bfed-4be3-b9e7-5df5c09236b4",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 13,
        "page_end": 13,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.571150277325537,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.571150277325537,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "fc0a4660-ee28-43f2-8439-a15c75b00357",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 8,
        "page_end": 9,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.566544260588631,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.566544260588631,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "e97b88c2-1ea3-4963-9adf-cfecdca776d0",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 40,
        "page_end": 40,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.56577612773607,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.56577612773607,
        "reranker_score": null,
        "retrieval_source": "dense"
      }
    ],
    "postselection_metadata": [],
    "missing_required_slot_ids": [],
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [],
      "selected_count": 0,
      "omitted_count": 0
    },
    "candidate_decisions": [
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "1c5ffff7-cc13-4901-9e6f-34ab7cf60ede",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "fade9ddd-34a7-4f7c-9faa-556581616786",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "f7ba5e22-23ed-49a2-be89-b10a3cda2cdc",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "356a827c-12bb-4beb-8f2a-11a4fdcfbad7",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "6c1ff400-b68a-49e7-8c0d-ceb67aaac066",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "0cd87fdf-3ed7-427e-9b24-2343d3ea0500",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "74831358-074a-4372-b6df-62928cc058ed",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "01c63f1a-6c8c-43c9-afa4-17bcec6f7a6b",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "690500f7-a70c-4aed-906f-6c5722b190e2",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "63507f32-d527-43ab-b7d2-6bc9c615a673",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "5d749903-ebae-43de-ab84-277eb35ff3bf",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "d874dc95-888b-48d5-a7b7-b14bc639317e",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "962e69e0-9ff7-43b0-b6ca-c44d58f26ad1",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "f0e3340c-5cab-41dc-826b-354d92b724bb",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "931d7c0a-9d0a-4a22-955a-7a24ad21a8cb",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "a36ed573-99e2-4bd8-92b8-6ec3f49ba5e2",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "ec105891-7c81-4bf2-b90e-4437d4fcbd97",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "f7e7c210-bfed-4be3-b9e7-5df5c09236b4",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "fc0a4660-ee28-43f2-8439-a15c75b00357",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "e97b88c2-1ea3-4963-9adf-cfecdca776d0",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
        ]
      }
    ]
  }
}
```

### REAL-31
```json
{
  "query": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog) คืออะไร?",
  "standalone_query": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog) คืออะไร?",
  "retrieval_query": null,
  "transformed_query": {
    "original_query": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog) คืออะไร?",
    "canonical_query": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog) คืออะไร?",
    "lexical_query": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog) คืออะไร?",
    "keywords": [],
    "used_llm": false,
    "transform_reason": "deterministic"
  },
  "filters": null,
  "planned_document_title": null,
  "document_ids": [],
  "resolved_documents": [],
  "plan_version": "legacy-rules-v1",
  "rejection_reason": null,
  "outcome": "REFUSED",
  "classification": {
    "intent": "FACT_QA",
    "confidence": 0.6,
    "reason": "default_fact_question",
    "locators": [],
    "comparison_terms": null,
    "comparison_plan": null,
    "answer_contract": "ENTITY_OVERVIEW",
    "answer_subject": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
  },
  "effective_classification": {
    "intent": "FACT_QA",
    "confidence": 0.6,
    "reason": "default_fact_question",
    "locators": [],
    "comparison_terms": null,
    "comparison_plan": null,
    "answer_contract": "ENTITY_OVERVIEW",
    "answer_subject": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
  },
  "expected_document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
  "answer_spec_scope": {
    "entity": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
  },
  "evidence_slot_plan": {
    "slots": [
      {
        "slot_id": "slot-44d4a39c1a5c2a46",
        "subject": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog",
        "property": "answer",
        "request_text": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog) คืออะไร?",
        "retrieval_query": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog) คืออะไร?",
        "requirement": "required",
        "ordinal": 0,
        "entity_key": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐgovernmentdatacatalog",
        "locator_constraints": [],
        "source_constraints": [
          {
            "kind": "scope.entity",
            "request_text": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog",
            "value": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog",
            "excluded": false
          }
        ],
        "expected_cardinality": "one",
        "obligation_kind": "scalar",
        "invariants": [
          {
            "kind": "entity",
            "value": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog",
            "required": true,
            "aliases": []
          }
        ],
        "render_label": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog) คืออะไร?"
      }
    ],
    "operation": "extract",
    "completeness_policy": "all_required",
    "decomposition_reason": "simple_scalar",
    "max_subqueries": 8,
    "constraints": [
      {
        "kind": "scope.entity",
        "request_text": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog",
        "value": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog",
        "excluded": false
      }
    ],
    "expected_result_count": null,
    "overflowed": false,
    "slot_evidence_bindings": [],
    "coverage_mode": null,
    "discovered_topic_ids": [],
    "selected_topic_ids": [],
    "required_topic_ids": [],
    "omitted_topic_ids": []
  },
  "locator_plan": {
    "status": "not_applicable",
    "mentions": [],
    "error": null,
    "index_metrics": [],
    "resolutions": []
  },
  "clarification_reason": null,
  "context_count": 0,
  "retrieval_trace": {
    "preselection_parent_ids": [
      "f698492a-5827-4e43-a64d-a2d45efd0c68",
      "1c81d2ed-487c-4e3d-8ab6-77214e999bad",
      "9f2116e0-bb18-4fda-b42e-3d7769594051",
      "275cd7a9-e08a-4b2a-a488-1752e41993b6",
      "60cee6ae-eb16-4cd5-9136-ad7c68f2bba9",
      "e7376c2a-a5b5-4438-b0db-14030b82ce4b",
      "143f8c5e-d385-44b2-bd0b-ee31b788e549",
      "351566bb-11b3-4feb-adad-5782a280f08f",
      "2e5134b4-058d-4276-86dd-488ce56cfdcb",
      "f8c2e41f-d2a2-411b-92a8-2e7853f3971e",
      "ba6d4d04-bec4-4da8-a8fe-e4c289923eca",
      "4999e398-cc16-41b7-9f7e-7534699d1641",
      "049dd5fd-f075-4985-b13b-f50e67c9443b",
      "9c93ddaf-791e-43f9-925c-e44d4c3b2441",
      "e7df26f6-d2cd-449e-9e2a-35872949bd14",
      "fecc4908-e4c2-4052-9d17-6899610e083b",
      "c67aff9d-be8b-41c9-b003-76440147a41e",
      "3689a7c6-4cbc-4e1d-bf15-c440c5e2691c",
      "39d3577a-8f7c-4a65-95b9-3a85e185419c",
      "4888bf2f-c045-4c73-96c9-0da1f3b1b02b"
    ],
    "postselection_parent_ids": [],
    "preselection_metadata": [
      {
        "id": "f698492a-5827-4e43-a64d-a2d45efd0c68",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 15,
        "page_end": 15,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.719864535311543,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.719864535311543,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "1c81d2ed-487c-4e3d-8ab6-77214e999bad",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 15,
        "page_end": 15,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.72601061528827,
        "best_lexical_score": 0.646341443061829,
        "best_hybrid_score": 0.698126405009016,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "9f2116e0-bb18-4fda-b42e-3d7769594051",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 19,
        "page_end": 20,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.677439550237672,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.677439550237672,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "275cd7a9-e08a-4b2a-a488-1752e41993b6",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 59,
        "page_end": 59,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.672730287096807,
        "best_lexical_score": 0.449438214302063,
        "best_hybrid_score": 0.672730287096807,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "60cee6ae-eb16-4cd5-9136-ad7c68f2bba9",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 9,
        "page_end": 9,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.717895495577978,
        "best_lexical_score": 0.372093021869659,
        "best_hybrid_score": 0.64961604328108,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "e7376c2a-a5b5-4438-b0db-14030b82ce4b",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 1,
        "page_end": 5,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.750126220282134,
        "best_lexical_score": 0.646341443061829,
        "best_hybrid_score": 0.642261970521285,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "143f8c5e-d385-44b2-bd0b-ee31b788e549",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 65,
        "page_end": 65,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.642032365738384,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.642032365738384,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "351566bb-11b3-4feb-adad-5782a280f08f",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 21,
        "page_end": 22,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.635241803697509,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.635241803697509,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "2e5134b4-058d-4276-86dd-488ce56cfdcb",
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "page_start": 14,
        "page_end": 15,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.635102290961215,
        "best_lexical_score": 0.31395348906517,
        "best_hybrid_score": 0.635102290961215,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "f8c2e41f-d2a2-411b-92a8-2e7853f3971e",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 64,
        "page_end": 64,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.632059994453795,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.632059994453795,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "ba6d4d04-bec4-4da8-a8fe-e4c289923eca",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 59,
        "page_end": 60,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.744258723981939,
        "best_lexical_score": 0.420454531908035,
        "best_hybrid_score": 0.630927256756073,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "4999e398-cc16-41b7-9f7e-7534699d1641",
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "page_start": 28,
        "page_end": 28,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.627193990898677,
        "best_lexical_score": 0.349397599697113,
        "best_hybrid_score": 0.627193990898677,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "049dd5fd-f075-4985-b13b-f50e67c9443b",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 72,
        "page_end": 73,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.625646490622953,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.625646490622953,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "9c93ddaf-791e-43f9-925c-e44d4c3b2441",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 36,
        "page_end": 37,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.623538669068099,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.623538669068099,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "e7df26f6-d2cd-449e-9e2a-35872949bd14",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 16,
        "page_end": 17,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.751333765566319,
        "best_lexical_score": 0.377551019191742,
        "best_hybrid_score": 0.620509804335217,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "fecc4908-e4c2-4052-9d17-6899610e083b",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 15,
        "page_end": 16,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.620087541347,
        "best_lexical_score": 0.353658527135849,
        "best_hybrid_score": 0.620087541347,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "c67aff9d-be8b-41c9-b003-76440147a41e",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 39,
        "page_end": 40,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.619111455625978,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.619111455625978,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "3689a7c6-4cbc-4e1d-bf15-c440c5e2691c",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 63,
        "page_end": 64,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.647107143613909,
        "best_lexical_score": 0.426829278469086,
        "best_hybrid_score": 0.618670958837002,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "39d3577a-8f7c-4a65-95b9-3a85e185419c",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 33,
        "page_end": 34,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.618272479022069,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.618272479022069,
        "reranker_score": null,
        "retrieval_source": "dense"
      },
      {
        "id": "4888bf2f-c045-4c73-96c9-0da1f3b1b02b",
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "page_start": 8,
        "page_end": 9,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.614255648426546,
        "best_lexical_score": 0.284090906381607,
        "best_hybrid_score": 0.614255648426546,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      }
    ],
    "postselection_metadata": [],
    "missing_required_slot_ids": [],
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [],
      "selected_count": 0,
      "omitted_count": 0
    },
    "candidate_decisions": [
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "f698492a-5827-4e43-a64d-a2d45efd0c68",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "1c81d2ed-487c-4e3d-8ab6-77214e999bad",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "9f2116e0-bb18-4fda-b42e-3d7769594051",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "275cd7a9-e08a-4b2a-a488-1752e41993b6",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "60cee6ae-eb16-4cd5-9136-ad7c68f2bba9",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "e7376c2a-a5b5-4438-b0db-14030b82ce4b",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "143f8c5e-d385-44b2-bd0b-ee31b788e549",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "351566bb-11b3-4feb-adad-5782a280f08f",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "2e5134b4-058d-4276-86dd-488ce56cfdcb",
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "f8c2e41f-d2a2-411b-92a8-2e7853f3971e",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "ba6d4d04-bec4-4da8-a8fe-e4c289923eca",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "4999e398-cc16-41b7-9f7e-7534699d1641",
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "049dd5fd-f075-4985-b13b-f50e67c9443b",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "9c93ddaf-791e-43f9-925c-e44d4c3b2441",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "e7df26f6-d2cd-449e-9e2a-35872949bd14",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "fecc4908-e4c2-4052-9d17-6899610e083b",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "c67aff9d-be8b-41c9-b003-76440147a41e",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "3689a7c6-4cbc-4e1d-bf15-c440c5e2691c",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "39d3577a-8f7c-4a65-95b9-3a85e185419c",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      },
      {
        "stage": "semantic_candidate_ownership",
        "parent_id": "4888bf2f-c045-4c73-96c9-0da1f3b1b02b",
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "subject:วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
        ]
      }
    ]
  }
}
```

### REAL-37
```json
{
  "query": "Under Article 6(1) of the GDPR, what are the six lawful bases for processing personal data?",
  "standalone_query": "Under Article 6(1) of the GDPR, what are the six lawful bases for processing personal data?",
  "retrieval_query": null,
  "transformed_query": {
    "original_query": "Under Article 6(1) of the GDPR, what are the six lawful bases for processing personal data?",
    "canonical_query": "Under Article 6(1) of the GDPR, what are the six lawful bases for processing personal data?",
    "lexical_query": "article 6",
    "keywords": [],
    "used_llm": false,
    "transform_reason": "structured_selector"
  },
  "filters": null,
  "planned_document_title": null,
  "document_ids": [],
  "resolved_documents": [],
  "plan_version": "legacy-rules-v1",
  "rejection_reason": null,
  "outcome": "REFUSED",
  "classification": {
    "intent": "SECTION_LOOKUP",
    "confidence": 0.99,
    "reason": "explicit_structural_locator",
    "locators": [
      {
        "kind": "article",
        "value": "6",
        "raw_text": "Article 6"
      }
    ],
    "comparison_terms": null,
    "comparison_plan": null,
    "answer_contract": "DIRECT",
    "answer_subject": null
  },
  "effective_classification": {
    "intent": "SECTION_LOOKUP",
    "confidence": 0.99,
    "reason": "explicit_structural_locator",
    "locators": [
      {
        "kind": "article",
        "value": "6",
        "raw_text": "Article 6"
      }
    ],
    "comparison_terms": null,
    "comparison_plan": null,
    "answer_contract": "DIRECT",
    "answer_subject": null
  },
  "expected_document_name": "CELEX_32016R0679_EN_TXT.pdf",
  "answer_spec_scope": {},
  "evidence_slot_plan": {
    "slots": [
      {
        "slot_id": "slot-daada6f36aa788ff",
        "subject": null,
        "property": "answer",
        "request_text": "Under Article 6(1) of the GDPR, what are the six lawful bases for processing personal data?",
        "retrieval_query": "Under Article 6(1) of the GDPR, what are the six lawful bases for processing personal data?",
        "requirement": "required",
        "ordinal": 0,
        "entity_key": null,
        "locator_constraints": [
          {
            "kind": "article",
            "ordinal": "6",
            "name": null,
            "request_text": "Article 6"
          }
        ],
        "source_constraints": [],
        "expected_cardinality": "one",
        "obligation_kind": "structural_locator",
        "invariants": [],
        "render_label": "Under Article 6(1) of the GDPR, what are the six lawful bases for processing personal data?"
      }
    ],
    "operation": "explain",
    "completeness_policy": "all_required",
    "decomposition_reason": "structural_requirement",
    "max_subqueries": 8,
    "constraints": [],
    "expected_result_count": null,
    "overflowed": false,
    "slot_evidence_bindings": [],
    "coverage_mode": null,
    "discovered_topic_ids": [],
    "selected_topic_ids": [],
    "required_topic_ids": [],
    "omitted_topic_ids": []
  },
  "locator_plan": {
    "status": "ambiguous",
    "mentions": [
      {
        "raw_text": "Article 6",
        "span": [
          6,
          15
        ],
        "kind": "article",
        "ordinal": "6",
        "name": null,
        "specificity": "exact"
      }
    ],
    "error": null,
    "index_metrics": [
      {
        "document_id": "6e64f0e4-1b36-4f36-ad96-baa115fd3918",
        "ingestion_run_id": "072676b2-a6b6-47d6-ba8c-01831e1f6408",
        "cache_hit": false,
        "rows_read": 293,
        "index_build_seconds": 0.08488199999987955,
        "load_seconds": 0.48015559999998914,
        "parent_count": 293,
        "anchor_count": 60
      },
      {
        "document_id": "c9f9b534-a9a4-4854-a847-9a9ddbbb2deb",
        "ingestion_run_id": "41d992a4-9d6c-4b7d-9389-64614e9f3693",
        "cache_hit": false,
        "rows_read": 34,
        "index_build_seconds": 0.007896800000025905,
        "load_seconds": 0.09035999999991873,
        "parent_count": 34,
        "anchor_count": 0
      },
      {
        "document_id": "72d823ce-df7b-417f-8ec3-a4c36d23ac8b",
        "ingestion_run_id": "ed0759e7-5953-45e0-8726-b3478d8c2307",
        "cache_hit": false,
        "rows_read": 27,
        "index_build_seconds": 0.01121570000009342,
        "load_seconds": 0.15262559999996483,
        "parent_count": 27,
        "anchor_count": 12
      },
      {
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "cache_hit": false,
        "rows_read": 58,
        "index_build_seconds": 0.025465000000167493,
        "load_seconds": 0.14262619999999515,
        "parent_count": 58,
        "anchor_count": 5
      },
      {
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "cache_hit": false,
        "rows_read": 102,
        "index_build_seconds": 0.032465300000012576,
        "load_seconds": 0.13531499999999141,
        "parent_count": 102,
        "anchor_count": 18
      },
      {
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "cache_hit": false,
        "rows_read": 113,
        "index_build_seconds": 0.06519950000006247,
        "load_seconds": 0.23914709999985462,
        "parent_count": 113,
        "anchor_count": 247
      },
      {
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "cache_hit": false,
        "rows_read": 78,
        "index_build_seconds": 0.027492599999959566,
        "load_seconds": 0.12842599999999038,
        "parent_count": 78,
        "anchor_count": 70
      },
      {
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "cache_hit": false,
        "rows_read": 271,
        "index_build_seconds": 0.07956170000011298,
        "load_seconds": 0.2586931000000732,
        "parent_count": 271,
        "anchor_count": 155
      },
      {
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "cache_hit": false,
        "rows_read": 155,
        "index_build_seconds": 0.05787970000005771,
        "load_seconds": 0.18274479999990945,
        "parent_count": 155,
        "anchor_count": 45
      },
      {
        "document_id": "a222ec2f-8813-4183-ac97-8ffbf46ba56d",
        "ingestion_run_id": "0fe6a4e2-8614-4ff7-8207-8db29cd8417d",
        "cache_hit": false,
        "rows_read": 96,
        "index_build_seconds": 0.041633499999989,
        "load_seconds": 0.1818711999999323,
        "parent_count": 96,
        "anchor_count": 58
      }
    ],
    "resolutions": [
      {
        "status": "ambiguous",
        "mention": {
          "raw_text": "Article 6",
          "span": [
            6,
            15
          ],
          "kind": "article",
          "ordinal": "6",
          "name": null,
          "specificity": "exact"
        },
        "candidates": [
          {
            "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
            "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
            "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
            "parent_id": "01c63f1a-6c8c-43c9-afa4-17bcec6f7a6b",
            "raw_heading": "ข้อ ๖ ผู้มีอํานาจดําเนินการตามระเบียบนี้ ได้แก่ ผู้ซึ่งดํารงตําแหน่งเป็นหัวหน้าหน่วยงานของรัฐ",
            "kind": "article",
            "ordinal": "6",
            "page_start": 4,
            "page_end": 4,
            "detection_source": "text_heading",
            "anchor_id": "anchor:dce2c8caa79ca11f4f33",
            "scope_id": "scope:394b635d7a63cbf6fe6b"
          },
          {
            "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
            "document_name": "CELEX_32016R0679_EN_TXT.pdf",
            "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
            "parent_id": "7ff6e5b7-c89e-496a-ae11-798d5855d4e2",
            "raw_heading": "Article 6",
            "kind": "article",
            "ordinal": "6",
            "page_start": 36,
            "page_end": 36,
            "detection_source": "text_heading",
            "anchor_id": "anchor:d35627e6f84517b93514",
            "scope_id": "scope:9b52d58338e393ae6b2b"
          },
          {
            "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
            "document_name": "CELEX_32016R0679_EN_TXT.pdf",
            "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
            "parent_id": "461c87f5-62f9-4783-8f7f-4887fc2ef282",
            "raw_heading": "Article 6(1) shall be carried out only under the control of official authority or when the processing is authorised by Union or Member State law providing for appropriate safeguards for the rights and freedoms of data subjects. Any comprehensive register of criminal convictions shall be kept only under the control of official authority.",
            "kind": "article",
            "ordinal": "6",
            "page_start": 39,
            "page_end": 39,
            "detection_source": "text_heading",
            "anchor_id": "anchor:ac012f30a237c96f97ee",
            "scope_id": "scope:c19cf625e03c0a97728f"
          },
          {
            "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
            "document_name": "CELEX_32016R0679_EN_TXT.pdf",
            "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
            "parent_id": "759b659a-410d-414f-aaf6-971f3efa6f46",
            "raw_heading": "Article 6(1), the supervisory authority of the Member State concerned shall be competent. In such cases Article 56 does not apply.",
            "kind": "article",
            "ordinal": "6",
            "page_start": 67,
            "page_end": 67,
            "detection_source": "text_heading",
            "anchor_id": "anchor:29f5ae5727dbd8453723",
            "scope_id": "scope:e1260bf599c86fcbb02c"
          }
        ],
        "selected_parent_ids": []
      }
    ]
  },
  "clarification_reason": null,
  "context_count": 0,
  "retrieval_trace": {
    "preselection_parent_ids": [
      "759b659a-410d-414f-aaf6-971f3efa6f46",
      "7ff6e5b7-c89e-496a-ae11-798d5855d4e2",
      "cbedcbb8-1cb8-418b-b622-e4c2e8ab9253",
      "d8939719-495c-4340-82c3-d5e9f8704e0b",
      "13b21ad5-bf41-4a1f-bd34-793a3ec11e1d",
      "1c04eb7e-ab49-4765-92f8-62e759b60793",
      "1dea8040-456f-4313-b7fe-abc34d5d9aee",
      "27c8d1d9-e837-4d66-a564-9b561ee10f8b",
      "2ea6d2cb-f6cb-46f9-a35c-ca358180f675",
      "4cb1236b-fe7e-4580-be9d-7ac97fdfe010",
      "4fbc5106-ce4e-4db0-89e4-751ebf71af32",
      "5b444306-ddc8-47d0-b363-3b8bf3c0da46",
      "5de41425-0236-4a0e-bf20-2a9dfaaf6619",
      "5e1dd405-b554-40be-86d2-0b1dba9de538",
      "6ded032e-bfd8-42b8-80f3-a748eb60f548",
      "7e903509-5abc-42a9-8774-1bafc6c96ebd",
      "8282b29e-852b-4408-aaea-afb091b22c78",
      "88afde66-e496-4920-944c-026f7ef25ce3",
      "8a6a9137-867d-456c-84c9-0d358aa354ae",
      "8c5a3096-934d-4dd3-88e8-5f5818f0c47d"
    ],
    "postselection_parent_ids": [],
    "preselection_metadata": [
      {
        "id": "759b659a-410d-414f-aaf6-971f3efa6f46",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 67,
        "page_end": 67,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 1.0,
        "best_hybrid_score": 1.0,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "7ff6e5b7-c89e-496a-ae11-798d5855d4e2",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 36,
        "page_end": 36,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 1.0,
        "best_hybrid_score": 1.0,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "cbedcbb8-1cb8-418b-b622-e4c2e8ab9253",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 41,
        "page_end": 41,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 1.0,
        "best_hybrid_score": 1.0,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "d8939719-495c-4340-82c3-d5e9f8704e0b",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 37,
        "page_end": 37,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.591359902458207,
        "best_lexical_score": 1.0,
        "best_hybrid_score": 1.0,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "13b21ad5-bf41-4a1f-bd34-793a3ec11e1d",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 53,
        "page_end": 54,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.899999976158142,
        "best_hybrid_score": 0.899999976158142,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "1c04eb7e-ab49-4765-92f8-62e759b60793",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 75,
        "page_end": 75,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.899999976158142,
        "best_hybrid_score": 0.899999976158142,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "1dea8040-456f-4313-b7fe-abc34d5d9aee",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 75,
        "page_end": 76,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.899999976158142,
        "best_hybrid_score": 0.899999976158142,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "27c8d1d9-e837-4d66-a564-9b561ee10f8b",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 60,
        "page_end": 60,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.899999976158142,
        "best_hybrid_score": 0.899999976158142,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "2ea6d2cb-f6cb-46f9-a35c-ca358180f675",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 71,
        "page_end": 72,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.899999976158142,
        "best_hybrid_score": 0.899999976158142,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "4cb1236b-fe7e-4580-be9d-7ac97fdfe010",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 72,
        "page_end": 72,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.899999976158142,
        "best_hybrid_score": 0.899999976158142,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "4fbc5106-ce4e-4db0-89e4-751ebf71af32",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 75,
        "page_end": 75,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.899999976158142,
        "best_hybrid_score": 0.899999976158142,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "5b444306-ddc8-47d0-b363-3b8bf3c0da46",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 73,
        "page_end": 73,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.899999976158142,
        "best_hybrid_score": 0.899999976158142,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "5de41425-0236-4a0e-bf20-2a9dfaaf6619",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 67,
        "page_end": 68,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.899999976158142,
        "best_hybrid_score": 0.899999976158142,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "5e1dd405-b554-40be-86d2-0b1dba9de538",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 59,
        "page_end": 59,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.899999976158142,
        "best_hybrid_score": 0.899999976158142,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "6ded032e-bfd8-42b8-80f3-a748eb60f548",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 71,
        "page_end": 71,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.899999976158142,
        "best_hybrid_score": 0.899999976158142,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "7e903509-5abc-42a9-8774-1bafc6c96ebd",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 53,
        "page_end": 53,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.899999976158142,
        "best_hybrid_score": 0.899999976158142,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "8282b29e-852b-4408-aaea-afb091b22c78",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 70,
        "page_end": 71,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.899999976158142,
        "best_hybrid_score": 0.899999976158142,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "88afde66-e496-4920-944c-026f7ef25ce3",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 58,
        "page_end": 58,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.899999976158142,
        "best_hybrid_score": 0.899999976158142,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "8a6a9137-867d-456c-84c9-0d358aa354ae",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 76,
        "page_end": 77,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.899999976158142,
        "best_hybrid_score": 0.899999976158142,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "8c5a3096-934d-4dd3-88e8-5f5818f0c47d",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 78,
        "page_end": 79,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.899999976158142,
        "best_hybrid_score": 0.899999976158142,
        "reranker_score": null,
        "retrieval_source": "lexical"
      }
    ],
    "postselection_metadata": [],
    "missing_required_slot_ids": [],
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [],
      "selected_count": 0,
      "omitted_count": 0
    },
    "candidate_decisions": [
      {
        "stage": "locator_ownership",
        "parent_id": null,
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": null,
        "accepted": false,
        "reason": "active_boundary_not_retrieved",
        "missing_requirements": [
          "active_boundary"
        ]
      },
      {
        "stage": "locator_ownership",
        "parent_id": null,
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "ingestion_run_id": null,
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "document:query_full_name"
        ]
      },
      {
        "stage": "locator_ownership",
        "parent_id": null,
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "ingestion_run_id": null,
        "accepted": false,
        "reason": "active_boundary_not_retrieved",
        "missing_requirements": [
          "active_boundary"
        ]
      },
      {
        "stage": "locator_ownership",
        "parent_id": null,
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "ingestion_run_id": null,
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "document:query_full_name"
        ]
      }
    ]
  }
}
```

### REAL-38
```json
{
  "query": "Under Article 15(1) of the GDPR (Right of access), what specific information is the data subject entitled to receive from the controller?",
  "standalone_query": "Under Article 15(1) of the GDPR (Right of access), what specific information is the data subject entitled to receive from the controller?",
  "retrieval_query": null,
  "transformed_query": {
    "original_query": "Under Article 15(1) of the GDPR (Right of access), what specific information is the data subject entitled to receive from the controller?",
    "canonical_query": "Under Article 15(1) of the GDPR (Right of access), what specific information is the data subject entitled to receive from the controller?",
    "lexical_query": "article 15",
    "keywords": [],
    "used_llm": false,
    "transform_reason": "structured_selector"
  },
  "filters": null,
  "planned_document_title": null,
  "document_ids": [],
  "resolved_documents": [],
  "plan_version": "legacy-rules-v1",
  "rejection_reason": null,
  "outcome": "REFUSED",
  "classification": {
    "intent": "SECTION_LOOKUP",
    "confidence": 0.99,
    "reason": "explicit_structural_locator",
    "locators": [
      {
        "kind": "article",
        "value": "15",
        "raw_text": "Article 15"
      }
    ],
    "comparison_terms": null,
    "comparison_plan": null,
    "answer_contract": "DIRECT",
    "answer_subject": null
  },
  "effective_classification": {
    "intent": "SECTION_LOOKUP",
    "confidence": 0.99,
    "reason": "explicit_structural_locator",
    "locators": [
      {
        "kind": "article",
        "value": "15",
        "raw_text": "Article 15"
      }
    ],
    "comparison_terms": null,
    "comparison_plan": null,
    "answer_contract": "DIRECT",
    "answer_subject": null
  },
  "expected_document_name": "CELEX_32016R0679_EN_TXT.pdf",
  "answer_spec_scope": {},
  "evidence_slot_plan": {
    "slots": [
      {
        "slot_id": "slot-99c959dc2cf926ef",
        "subject": "GDPR (Right of access",
        "property": "answer",
        "request_text": "Under Article 15(1) of the GDPR (Right of access), what specific information is the data subject entitled to receive from the controller?",
        "retrieval_query": "GDPR (Right of access Under Article 15(1) of the GDPR (Right of access), what specific information is the data subject entitled to receive from the controller?",
        "requirement": "required",
        "ordinal": 0,
        "entity_key": "gdprrightofaccess",
        "locator_constraints": [
          {
            "kind": "article",
            "ordinal": "15",
            "name": null,
            "request_text": "Article 15"
          }
        ],
        "source_constraints": [],
        "expected_cardinality": "one",
        "obligation_kind": "structural_locator",
        "invariants": [
          {
            "kind": "entity",
            "value": "GDPR (Right of access",
            "required": true,
            "aliases": []
          }
        ],
        "render_label": "Under Article 15(1) of the GDPR (Right of access), what specific information is the data subject entitled to receive from the controller?"
      }
    ],
    "operation": "explain",
    "completeness_policy": "all_required",
    "decomposition_reason": "structural_requirement",
    "max_subqueries": 8,
    "constraints": [],
    "expected_result_count": null,
    "overflowed": false,
    "slot_evidence_bindings": [],
    "coverage_mode": null,
    "discovered_topic_ids": [],
    "selected_topic_ids": [],
    "required_topic_ids": [],
    "omitted_topic_ids": []
  },
  "locator_plan": {
    "status": "ambiguous",
    "mentions": [
      {
        "raw_text": "Article 15",
        "span": [
          6,
          16
        ],
        "kind": "article",
        "ordinal": "15",
        "name": null,
        "specificity": "exact"
      }
    ],
    "error": null,
    "index_metrics": [
      {
        "document_id": "6e64f0e4-1b36-4f36-ad96-baa115fd3918",
        "ingestion_run_id": "072676b2-a6b6-47d6-ba8c-01831e1f6408",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 8.299999990413198e-06,
        "parent_count": 293,
        "anchor_count": 60
      },
      {
        "document_id": "c9f9b534-a9a4-4854-a847-9a9ddbbb2deb",
        "ingestion_run_id": "41d992a4-9d6c-4b7d-9389-64614e9f3693",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 3.099999958067201e-06,
        "parent_count": 34,
        "anchor_count": 0
      },
      {
        "document_id": "72d823ce-df7b-417f-8ec3-a4c36d23ac8b",
        "ingestion_run_id": "ed0759e7-5953-45e0-8726-b3478d8c2307",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 1.8000000636675395e-06,
        "parent_count": 27,
        "anchor_count": 12
      },
      {
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 1.300000121773337e-06,
        "parent_count": 58,
        "anchor_count": 5
      },
      {
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 1.2999998943996616e-06,
        "parent_count": 102,
        "anchor_count": 18
      },
      {
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 1.2999998943996616e-06,
        "parent_count": 113,
        "anchor_count": 247
      },
      {
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 1.300000121773337e-06,
        "parent_count": 78,
        "anchor_count": 70
      },
      {
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 1.300000121773337e-06,
        "parent_count": 271,
        "anchor_count": 155
      },
      {
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 1.300000121773337e-06,
        "parent_count": 155,
        "anchor_count": 45
      },
      {
        "document_id": "a222ec2f-8813-4183-ac97-8ffbf46ba56d",
        "ingestion_run_id": "0fe6a4e2-8614-4ff7-8207-8db29cd8417d",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 1.2999998943996616e-06,
        "parent_count": 96,
        "anchor_count": 58
      }
    ],
    "resolutions": [
      {
        "status": "ambiguous",
        "mention": {
          "raw_text": "Article 15",
          "span": [
            6,
            16
          ],
          "kind": "article",
          "ordinal": "15",
          "name": null,
          "specificity": "exact"
        },
        "candidates": [
          {
            "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
            "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
            "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
            "parent_id": "2e689754-aaa2-4d2b-92d3-1aa044890827",
            "raw_heading": "ข้อ ๑๕ ในการตรวจสอบคุณสมบัติของผู้ยื่นข้อเสนอแต่ละรายตามข้อ ๑๔ ให้เจ้าหน้าที่",
            "kind": "article",
            "ordinal": "15",
            "page_start": 6,
            "page_end": 7,
            "detection_source": "text_heading",
            "anchor_id": "anchor:0946e2fd9c14a2962ecd",
            "scope_id": "scope:b0af502eefa5c2c18cfc"
          },
          {
            "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
            "document_name": "CELEX_32016R0679_EN_TXT.pdf",
            "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
            "parent_id": "52c76105-319e-434e-aa00-ddb16fae1b8e",
            "raw_heading": "Article 15",
            "kind": "article",
            "ordinal": "15",
            "page_start": 42,
            "page_end": 43,
            "detection_source": "text_heading",
            "anchor_id": "anchor:f4573d5049c6d43576d3",
            "scope_id": "scope:7748d457fa62ee7bb784"
          }
        ],
        "selected_parent_ids": []
      }
    ]
  },
  "clarification_reason": null,
  "context_count": 0,
  "retrieval_trace": {
    "preselection_parent_ids": [
      "52c76105-319e-434e-aa00-ddb16fae1b8e",
      "0b9f31ed-27fe-48f9-9836-305540e277aa",
      "162a8414-c0af-4947-b338-9ba47ada1cf3",
      "1634e5bc-0960-4f53-a560-d1b0ec5fa1e2",
      "1cf45ee9-01d5-4d17-8198-0baad396ea4b",
      "204758cd-8d10-4ad1-9308-184a2190cb1e",
      "28080cb6-a84c-4256-977f-73da76e5b65f",
      "2928ca5e-016d-459b-9928-ff6ad4b85e28",
      "2a31cea5-0c6b-4b59-845c-dc5140e7ee81",
      "461c87f5-62f9-4783-8f7f-4887fc2ef282",
      "77398841-7d6f-4c9c-a7d2-b2cd0640930a",
      "7a416ae9-89c1-4a91-acf4-95f760f3f8fd",
      "7e903509-5abc-42a9-8774-1bafc6c96ebd",
      "8d85c8d8-5632-45e2-b777-8a7fc4eb9090",
      "90a67a9a-e309-458b-a6c1-29e17977808d",
      "917b6622-381f-410d-8095-1e8c4fc12fdb",
      "94afc63f-6709-4a1c-b80d-6bd426fdd01e",
      "acea1441-6270-45ae-9ace-3a95d18c6136",
      "bc43e8bc-1d1c-4d40-82b0-1cbafd1c4f17",
      "c19f3acc-cef5-4211-955d-77e39b70fb5c"
    ],
    "postselection_parent_ids": [],
    "preselection_metadata": [
      {
        "id": "52c76105-319e-434e-aa00-ddb16fae1b8e",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 42,
        "page_end": 43,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.701823356910651,
        "best_lexical_score": 1.0,
        "best_hybrid_score": 1.0,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "0b9f31ed-27fe-48f9-9836-305540e277aa",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 39,
        "page_end": 39,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "162a8414-c0af-4947-b338-9ba47ada1cf3",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 77,
        "page_end": 78,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "1634e5bc-0960-4f53-a560-d1b0ec5fa1e2",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 69,
        "page_end": 70,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.615269977309412,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "1cf45ee9-01d5-4d17-8198-0baad396ea4b",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 43,
        "page_end": 43,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "204758cd-8d10-4ad1-9308-184a2190cb1e",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 35,
        "page_end": 35,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "28080cb6-a84c-4256-977f-73da76e5b65f",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 30,
        "page_end": 30,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "2928ca5e-016d-459b-9928-ff6ad4b85e28",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 45,
        "page_end": 45,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.666428685167019,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "2a31cea5-0c6b-4b59-845c-dc5140e7ee81",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 28,
        "page_end": 28,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "461c87f5-62f9-4783-8f7f-4887fc2ef282",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 39,
        "page_end": 39,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "77398841-7d6f-4c9c-a7d2-b2cd0640930a",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 31,
        "page_end": 32,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.604797166442969,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "7a416ae9-89c1-4a91-acf4-95f760f3f8fd",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 37,
        "page_end": 37,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.634002701521243,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "7e903509-5abc-42a9-8774-1bafc6c96ebd",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 53,
        "page_end": 53,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.631779093497375,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "8d85c8d8-5632-45e2-b777-8a7fc4eb9090",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 1,
        "page_end": 1,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "90a67a9a-e309-458b-a6c1-29e17977808d",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 51,
        "page_end": 51,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "917b6622-381f-410d-8095-1e8c4fc12fdb",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 85,
        "page_end": 86,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "94afc63f-6709-4a1c-b80d-6bd426fdd01e",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 55,
        "page_end": 55,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "acea1441-6270-45ae-9ace-3a95d18c6136",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 86,
        "page_end": 86,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "bc43e8bc-1d1c-4d40-82b0-1cbafd1c4f17",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 48,
        "page_end": 49,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "c19f3acc-cef5-4211-955d-77e39b70fb5c",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 3,
        "page_end": 3,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      }
    ],
    "postselection_metadata": [],
    "missing_required_slot_ids": [],
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [],
      "selected_count": 0,
      "omitted_count": 0
    },
    "candidate_decisions": [
      {
        "stage": "locator_ownership",
        "parent_id": null,
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": null,
        "accepted": false,
        "reason": "active_boundary_not_retrieved",
        "missing_requirements": [
          "active_boundary"
        ]
      },
      {
        "stage": "locator_ownership",
        "parent_id": null,
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "ingestion_run_id": null,
        "accepted": false,
        "reason": "explicit_scope_unproven",
        "missing_requirements": [
          "document:query_full_name"
        ]
      }
    ]
  }
}
```

### REAL-39
```json
{
  "query": "Under Article 83(5) of the GDPR, what is the maximum administrative fine that can be imposed for infringements of basic data processing principles or data subjects' rights?",
  "standalone_query": "Under Article 83(5) of the GDPR, what is the maximum administrative fine that can be imposed for infringements of basic data processing principles or data subjects' rights?",
  "retrieval_query": null,
  "transformed_query": {
    "original_query": "Under Article 83(5) of the GDPR, what is the maximum administrative fine that can be imposed for infringements of basic data processing principles or data subjects' rights?",
    "canonical_query": "Under Article 83(5) of the GDPR, what is the maximum administrative fine that can be imposed for infringements of basic data processing principles or data subjects' rights?",
    "lexical_query": "article 83",
    "keywords": [],
    "used_llm": false,
    "transform_reason": "structured_selector"
  },
  "filters": null,
  "planned_document_title": null,
  "document_ids": [],
  "resolved_documents": [],
  "plan_version": "legacy-rules-v1",
  "rejection_reason": null,
  "outcome": "REFUSED",
  "classification": {
    "intent": "SECTION_LOOKUP",
    "confidence": 0.99,
    "reason": "explicit_structural_locator",
    "locators": [
      {
        "kind": "article",
        "value": "83",
        "raw_text": "Article 83"
      }
    ],
    "comparison_terms": null,
    "comparison_plan": null,
    "answer_contract": "DIRECT",
    "answer_subject": null
  },
  "effective_classification": {
    "intent": "SECTION_LOOKUP",
    "confidence": 0.99,
    "reason": "explicit_structural_locator",
    "locators": [
      {
        "kind": "article",
        "value": "83",
        "raw_text": "Article 83"
      }
    ],
    "comparison_terms": null,
    "comparison_plan": null,
    "answer_contract": "DIRECT",
    "answer_subject": null
  },
  "expected_document_name": "CELEX_32016R0679_EN_TXT.pdf",
  "answer_spec_scope": {},
  "evidence_slot_plan": {
    "slots": [
      {
        "slot_id": "slot-5d2f46cfb65139b2",
        "subject": null,
        "property": "answer",
        "request_text": "Under Article 83(5) of the GDPR, what is the maximum administrative fine that can be imposed for infringements of basic data processing principles or data subjects' rights?",
        "retrieval_query": "Under Article 83(5) of the GDPR, what is the maximum administrative fine that can be imposed for infringements of basic data processing principles or data subjects' rights?",
        "requirement": "required",
        "ordinal": 0,
        "entity_key": null,
        "locator_constraints": [
          {
            "kind": "article",
            "ordinal": "83",
            "name": null,
            "request_text": "Article 83"
          }
        ],
        "source_constraints": [],
        "expected_cardinality": "one",
        "obligation_kind": "structural_locator",
        "invariants": [
          {
            "kind": "modality",
            "value": "requested_modality",
            "required": true,
            "aliases": []
          }
        ],
        "render_label": "Under Article 83(5) of the GDPR, what is the maximum administrative fine that can be imposed for infringements of basic data processing principles or data subjects' rights?"
      }
    ],
    "operation": "explain",
    "completeness_policy": "all_required",
    "decomposition_reason": "structural_requirement",
    "max_subqueries": 8,
    "constraints": [],
    "expected_result_count": null,
    "overflowed": false,
    "slot_evidence_bindings": [],
    "coverage_mode": null,
    "discovered_topic_ids": [],
    "selected_topic_ids": [],
    "required_topic_ids": [],
    "omitted_topic_ids": []
  },
  "locator_plan": {
    "status": "ambiguous",
    "mentions": [
      {
        "raw_text": "Article 83",
        "span": [
          6,
          16
        ],
        "kind": "article",
        "ordinal": "83",
        "name": null,
        "specificity": "exact"
      }
    ],
    "error": null,
    "index_metrics": [
      {
        "document_id": "6e64f0e4-1b36-4f36-ad96-baa115fd3918",
        "ingestion_run_id": "072676b2-a6b6-47d6-ba8c-01831e1f6408",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 5.000000101063051e-06,
        "parent_count": 293,
        "anchor_count": 60
      },
      {
        "document_id": "c9f9b534-a9a4-4854-a847-9a9ddbbb2deb",
        "ingestion_run_id": "41d992a4-9d6c-4b7d-9389-64614e9f3693",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 1.3999999737279722e-06,
        "parent_count": 34,
        "anchor_count": 0
      },
      {
        "document_id": "72d823ce-df7b-417f-8ec3-a4c36d23ac8b",
        "ingestion_run_id": "ed0759e7-5953-45e0-8726-b3478d8c2307",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 1.0999999631167157e-06,
        "parent_count": 27,
        "anchor_count": 12
      },
      {
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 7.000001005508238e-07,
        "parent_count": 58,
        "anchor_count": 5
      },
      {
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 7.999999525054591e-07,
        "parent_count": 102,
        "anchor_count": 18
      },
      {
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 9.000000318337698e-07,
        "parent_count": 113,
        "anchor_count": 247
      },
      {
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 9.000000318337698e-07,
        "parent_count": 78,
        "anchor_count": 70
      },
      {
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 7.999999525054591e-07,
        "parent_count": 271,
        "anchor_count": 155
      },
      {
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 9.000000318337698e-07,
        "parent_count": 155,
        "anchor_count": 45
      },
      {
        "document_id": "a222ec2f-8813-4183-ac97-8ffbf46ba56d",
        "ingestion_run_id": "0fe6a4e2-8614-4ff7-8207-8db29cd8417d",
        "cache_hit": true,
        "rows_read": 0,
        "index_build_seconds": 0.0,
        "load_seconds": 9.000000318337698e-07,
        "parent_count": 96,
        "anchor_count": 58
      }
    ],
    "resolutions": [
      {
        "status": "ambiguous",
        "mention": {
          "raw_text": "Article 83",
          "span": [
            6,
            16
          ],
          "kind": "article",
          "ordinal": "83",
          "name": null,
          "specificity": "exact"
        },
        "candidates": [
          {
            "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
            "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
            "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
            "parent_id": "039edb4c-a943-475d-9e1b-c65e5700d397",
            "raw_heading": "ข้อ ๘๓ ในการพิจารณาคัดเลือกข้อเสนอโดยวิธีประกาศเชิญชวนทั่วไปหรือวิธีคัดเลือก",
            "kind": "article",
            "ordinal": "83",
            "page_start": 26,
            "page_end": 27,
            "detection_source": "text_heading",
            "anchor_id": "anchor:4ce0de651bad9b9b49fd",
            "scope_id": "scope:a0750d329fb6053b3237"
          },
          {
            "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
            "document_name": "CELEX_32016R0679_EN_TXT.pdf",
            "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
            "parent_id": "4e00611a-bb5f-43cf-bfcd-3bd4dd46c324",
            "raw_heading": "Article 83",
            "kind": "article",
            "ordinal": "83",
            "page_start": 82,
            "page_end": 82,
            "detection_source": "text_heading",
            "anchor_id": "anchor:71e5240050db2576490c",
            "scope_id": "scope:76cd338fe86d8e617f65"
          }
        ],
        "selected_parent_ids": []
      }
    ]
  },
  "clarification_reason": null,
  "context_count": 0,
  "retrieval_trace": {
    "preselection_parent_ids": [
      "0b9f31ed-27fe-48f9-9836-305540e277aa",
      "1d27736e-ce8a-44c1-8909-6b22e6583b1f",
      "3b01a907-46e0-4d64-9dfe-a4aeb00ba1e2",
      "4d424b3b-8d6a-4038-a413-1bc8491de77c",
      "85d5b6b1-961b-4595-a0b7-81855ec0661c",
      "8d85c8d8-5632-45e2-b777-8a7fc4eb9090",
      "97af7e8b-0808-46bc-880e-2a88ec2ef1a8",
      "9bb06b3c-a904-4c7b-81d0-de2cc494ad32",
      "9c0805f4-854b-43bc-a6ab-2d2d704be0bb",
      "acea1441-6270-45ae-9ace-3a95d18c6136",
      "c04687e1-91e2-4756-9a2b-c249b00ee4da",
      "d2dde890-531d-473d-b7db-ad33970209c4",
      "d8939719-495c-4340-82c3-d5e9f8704e0b",
      "a9e365d9-cc9a-4c12-8cbf-3b0d75ec0016",
      "150602d7-078d-49c6-9017-7efd2a4b231e",
      "1783166f-734d-429a-84b9-1d1f0bf3896d",
      "1cf45ee9-01d5-4d17-8198-0baad396ea4b",
      "1dea8040-456f-4313-b7fe-abc34d5d9aee",
      "1e8190ad-e830-4208-acdd-4eb5f48eb5bf",
      "224807af-0ad7-470d-a04f-d0176817929e"
    ],
    "postselection_parent_ids": [],
    "preselection_metadata": [
      {
        "id": "0b9f31ed-27fe-48f9-9836-305540e277aa",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 39,
        "page_end": 39,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.570212219370141,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "1d27736e-ce8a-44c1-8909-6b22e6583b1f",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 42,
        "page_end": 42,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "3b01a907-46e0-4d64-9dfe-a4aeb00ba1e2",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 81,
        "page_end": 81,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "4d424b3b-8d6a-4038-a413-1bc8491de77c",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 84,
        "page_end": 84,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "85d5b6b1-961b-4595-a0b7-81855ec0661c",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 84,
        "page_end": 84,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.543959671978993,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "8d85c8d8-5632-45e2-b777-8a7fc4eb9090",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 1,
        "page_end": 1,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.549435940418486,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "97af7e8b-0808-46bc-880e-2a88ec2ef1a8",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 83,
        "page_end": 84,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.538158714771271,
        "best_lexical_score": 1.0,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "9bb06b3c-a904-4c7b-81d0-de2cc494ad32",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 80,
        "page_end": 81,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "9c0805f4-854b-43bc-a6ab-2d2d704be0bb",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 83,
        "page_end": 83,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.56689013740093,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "acea1441-6270-45ae-9ace-3a95d18c6136",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 86,
        "page_end": 86,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "c04687e1-91e2-4756-9a2b-c249b00ee4da",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 35,
        "page_end": 36,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "d2dde890-531d-473d-b7db-ad33970209c4",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 44,
        "page_end": 44,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "d8939719-495c-4340-82c3-d5e9f8704e0b",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 37,
        "page_end": 37,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.818181812763214,
        "best_hybrid_score": 0.818181812763214,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "a9e365d9-cc9a-4c12-8cbf-3b0d75ec0016",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 77,
        "page_end": 77,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.629671498576229,
        "best_lexical_score": 1.0,
        "best_hybrid_score": 0.759286474074549,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "150602d7-078d-49c6-9017-7efd2a4b231e",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 87,
        "page_end": 87,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.727272748947144,
        "best_hybrid_score": 0.727272748947144,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "1783166f-734d-429a-84b9-1d1f0bf3896d",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 79,
        "page_end": 80,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.557464361190796,
        "best_lexical_score": 0.727272748947144,
        "best_hybrid_score": 0.727272748947144,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      },
      {
        "id": "1cf45ee9-01d5-4d17-8198-0baad396ea4b",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 43,
        "page_end": 43,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.727272748947144,
        "best_hybrid_score": 0.727272748947144,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "1dea8040-456f-4313-b7fe-abc34d5d9aee",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 75,
        "page_end": 76,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.727272748947144,
        "best_hybrid_score": 0.727272748947144,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "1e8190ad-e830-4208-acdd-4eb5f48eb5bf",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 66,
        "page_end": 66,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.727272748947144,
        "best_hybrid_score": 0.727272748947144,
        "reranker_score": null,
        "retrieval_source": "lexical"
      },
      {
        "id": "224807af-0ad7-470d-a04f-d0176817929e",
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "ingestion_run_id": "a6c9e78e-f66e-4cdf-9cc3-622386760a92",
        "page_start": 52,
        "page_end": 53,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.567489087581635,
        "best_lexical_score": 0.727272748947144,
        "best_hybrid_score": 0.727272748947144,
        "reranker_score": null,
        "retrieval_source": "hybrid"
      }
    ],
    "postselection_metadata": [],
    "missing_required_slot_ids": [],
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [],
      "selected_count": 0,
      "omitted_count": 0
    },
    "candidate_decisions": [
      {
        "stage": "locator_ownership",
        "parent_id": null,
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "ingestion_run_id": null,
        "accepted": false,
        "reason": "active_boundary_not_retrieved",
        "missing_requirements": [
          "active_boundary"
        ]
      },
      {
        "stage": "locator_ownership",
        "parent_id": null,
        "document_id": "358d9a64-cdf3-4c85-9f23-2ab395bbaf24",
        "ingestion_run_id": null,
        "accepted": false,
        "reason": "active_boundary_not_retrieved",
        "missing_requirements": [
          "active_boundary"
        ]
      }
    ]
  }
}
```

## Negative guardrail mechanisms

A correct final abstention can follow rejection of an unsafe or irrelevant draft; final guardrail passing does not prove clean generation.

| Case | Raw draft status | Dropped reasons | Final outcome | Guardrail pass |
|---|---|---|---|---|
| REAL-04 | answered | claim_unsupported, unsupported_entity | INSUFFICIENT_EVIDENCE | True |
| REAL-08 | answered | claim_unsupported, unsupported_negative_assertion | INSUFFICIENT_EVIDENCE | True |
| REAL-12 | answered |  | ANSWERED | False |
| REAL-16 | answered | unsupported_entity, unsupported_negative_assertion | INSUFFICIENT_EVIDENCE | True |
| REAL-20 | None |  | CLARIFICATION | False |
| REAL-24 | answered | claim_unsupported | INSUFFICIENT_EVIDENCE | True |
| REAL-28 | answered | unsupported_entity, unsupported_number | INSUFFICIENT_EVIDENCE | True |
| REAL-32 | answered | claim_unsupported | INSUFFICIENT_EVIDENCE | True |
| REAL-36 | answered | claim_unsupported, unsupported_entity | PARTIAL | False |
| REAL-40 | answered | unsupported_entity | STRUCTURE_STATUS | False |

## Detailed rejected/failed case evidence

### REAL-01
```json
{
  "first_observed_boundary": "Inconclusive / Unknown",
  "evidence": "Evaluator failure is outside the product lifecycle: faithfulness",
  "query": "ตามประกาศนโยบายความเป็นส่วนตัวของพนักงาน SCB ธนาคารจะเก็บรวบรวม ใช้ หรือเปิดเผยข้อมูลส่วนบุคคลเฉพาะในกรณีใดบ้าง?",
  "rejection_reason": null,
  "context_count": 5,
  "acceptance": {
    "grounded": true,
    "citation_valid": true,
    "query_satisfied": true,
    "scope_covered": false,
    "answer_coherent": true,
    "source_quality": "acceptable",
    "status": "degraded",
    "failure_reason": "lean_scope_incomplete",
    "source_quality_score": 0.0,
    "source_quality_reasons": [],
    "presentation_status": "valid",
    "response_bounds_satisfied": true
  },
  "metrics": {
    "faithfulness": {
      "score": null,
      "status": "eval_error",
      "error": "IncompleteOutputException: ",
      "reason": null
    },
    "answer_relevancy": {
      "score": 0.7690163823170238,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": 0.9999999999,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_recall": {
      "score": 1.0,
      "status": "completed",
      "error": null,
      "reason": null
    }
  },
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "ธนาคารจะเก็บรวบรวม ใช้ หรือเปิดเผยข้อมูลส่วนบุคคลเฉพาะกรณีที่จำเป็นหรือมีฐานทางกฎหมายเท่านั้น ซึ่งรวมถึงการเก็บรวบรวม ใช้ หรือเปิดเผยข้อมูลส่วนบุคคลตามภาระหน้าที่ตามกฎหมาย ตามสัญญาที่ท่านได้ทำไว้กับธนาคาร เพื่อประโยชน์อันชอบด้วยกฎหมายของธนาคาร ตามความยินยอมของท่าน และ/หรือ ตามฐานทางกฎหมายอื่น",
          "entities": [
            "SCB"
          ],
          "span_count": 1,
          "first_spans": [
            "s1.b11"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "วัตถุประสงค์ในการเก็บรวบรวม ใช้ หรือเปิดเผยข้อมูลของธนาคาร ได้แก่ ภาระหน้าที่ตามกฎหมายของธนาคาร เนื่องจากธนาคารอยู่ภายใต้การกำกับดูแล และต้องดำเนินการตามกฎหมายและกฎระเบียบที่เกี่ยวข้อง",
          "entities": [
            "SCB"
          ],
          "span_count": 2,
          "first_spans": [
            "s1.b13",
            "s1.b14"
          ],
          "evidence_indices": null
        },
        {
          "index": 3,
          "text_excerpt": "ธนาคารอาจนำเทคโนโลยีที่ธนาคารมีอยู่ในปัจจุบันหรือที่จะมีเพิ่มเติมในภายหน้ามาใช้ในการเก็บรวบรวม ใช้ หรือ เปิดเผยข้อมูลส่วนบุคคลของท่านตามวัตถุประสงค์ที่ระบุไว้ในข้อ 1.1–1.5 ข้างต้น ซึ่งรวมถึงแต่ไม่จำกัดเพียง ปัญญาประดิษฐ์ (Artificial Intelligence : AI) ปัญญาประดิษฐ์แบบรู้ สร้าง (Generative AI Usage) เช่น เทคโนโลยี AI Chatbot ระบบคลาวด์ (Cloud Comput",
          "entities": [
            "SCB"
          ],
          "span_count": 1,
          "first_spans": [
            "s3.b7"
          ],
          "evidence_indices": null
        },
        {
          "index": 4,
          "text_excerpt": "ธนาคารอาจมีการจัดทำระบบสำหรับสนับสนุนการดำเนินงานและการประกอบธุรกิจเพื่อใช้ร่วมกันภายในกลุ่มธุรกิจการเงินเอสซีบี เอกซ์ และอาจมีการเก็บรวบรวม ใช้ หรือเปิดเผยข้อมูลส่วนบุคคลของท่านที่มีอยู่กับธนาคารและบริษัทในกลุ่มธุรกิจการเงินเอสซีบี เอกซ์ ผ่านระบบดังกล่าว",
          "entities": [
            "SCB"
          ],
          "span_count": 1,
          "first_spans": [
            "s3.b9"
          ],
          "evidence_indices": null
        },
        {
          "index": 5,
          "text_excerpt": "ธนาคารอาจจำเป็นต้องเก็บบันทึกข้อมูลจากกล้องโทรทัศน์วงจรปิดที่สำนักงาน สาขา หรือที่ตู้เอทีเอ็มของธนาคาร บันทึกบุคคลผู้เข้าถึงพื้นที่ของธนาคาร และบันทึกเสียงการให้บริการผ่าน SCB Call Center เพื่อป้องกันเหตุทุจริตและการรักษาความปลอดภัยรวมถึงตรวจสอบธุรกรรมต้องสงสัยที่ลูกค้า หรือบุคคลที่เกี่ยวข้องอาจแจ้งหรือติดต่อมายังให้ธนาคาร",
          "entities": [
            "SCB"
          ],
          "span_count": 1,
          "first_spans": [
            "s4.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 6,
          "text_excerpt": "ธนาคารอาจเก็บรวบรวมและใช้คุกกี้และเทคโนโลยีในลักษณะเดียวกัน เมื่อท่านเข้าใช้ระบบ ผลิตภัณฑ์ หรือบริการของธนาคาร รวมถึงการใช้เว็บไซต์ ระบบที่ใช้สำหรับการทำงานและการให้บริการ ของธนาคาร ระบบอิเล็กทรอนิกส์ การทำธุรกรรมทางการเงินผ่านเครือข่ายอินเทอร์เน็ต และแอพพลิเคชั่น ของธนาคาร",
          "entities": [
            "SCB"
          ],
          "span_count": 1,
          "first_spans": [
            "s4.b3"
          ],
          "evidence_indices": null
        },
        {
          "index": 7,
          "text_excerpt": "ธนาคารอาจจัดเก็บข้อมูลส่วนบุคคลของบุคคลอื่นดังต่อไปนี้จากท่าน ได้แก่ บุคคลที่สามารถติดต่อได้ในกรณีฉุกเฉิน บุคคลที่อยู่ในอุปการะ บุคคลในครอบครัว หรือบุคคลที่มีความสัมพันธ์กับท่าน ผู้ที่มีสิทธิได้รับผลประโยชน์จากการจัดสวัสดิการต่าง ๆ ของธนาคาร บุคคลที่ท่านอ้างอิงถึงในในใบสมัครงาน หรือสัญญาที่ท่านทำไว้กับธนาคาร",
          "entities": [
            "SCB"
          ],
          "span_count": 1,
          "first_spans": [
            "s5.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 8,
          "text_excerpt": "ท่านมีสิทธิเข้าถึงและได้รับสำเนาข้อมูลส่วนบุคคลของท่านที่ธนาคารมีอยู่ เว้นแต่ในกรณีที่ ธนาคารมีสิทธิปฏิเสธคำขอของท่านตามกฎหมายหรือคำสั่งศาล หรือในกรณีที่คำขอของท่าน จะมีผลกระทบต่อสิทธิและเสรีภาพของบุคคลอื่น",
          "entities": [
            "SCB"
          ],
          "span_count": 1,
          "first_spans": [
            "s5.b10"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "unsupported_number",
      "claim_excerpt": "ธนาคารอาจนำเทคโนโลยีที่ธนาคารมีอยู่ในปัจจุบันหรือที่จะมีเพิ่มเติมในภายหน้ามาใช้ในการเก็บรวบรวม ใช้ หรือ เปิดเผยข้อมูลส่วนบุคคลของท่านตามวัตถุประสงค์ที่ระบุไว้ในข้อ 1.1–1.5 ข้างต้น ซึ่งรวมถึงแต่ไม่จำกัดเพียง ปัญญาประดิษฐ์ (Artificial Intelligence : AI",
      "claim_sha256": "ab30e4d4e473281c64e94bb39989c2a55e68ccbae98014ba00abcf756bdd1fe6"
    },
    {
      "index": 2,
      "reason": "claim_unsupported",
      "claim_excerpt": "ท่านมีสิทธิเข้าถึงและได้รับสำเนาข้อมูลส่วนบุคคลของท่านที่ธนาคารมีอยู่ เว้นแต่ในกรณีที่ ธนาคารมีสิทธิปฏิเสธคำขอของท่านตามกฎหมายหรือคำสั่งศาล หรือในกรณีที่คำขอของท่าน จะมีผลกระทบต่อสิทธิและเสรีภาพของบุคคลอื่น",
      "claim_sha256": "9c959a83b2ec338dc793bb809399efef18aa8cb6048e0345d64361bf22d95f07"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-01].generation_trace",
  "reviewer": {
    "supported": [
      true,
      true,
      true,
      true,
      true,
      true,
      false
    ],
    "query_satisfied": null,
    "scope_complete": null,
    "status": null,
    "entities_complete": [
      true,
      true,
      true,
      true,
      true,
      true,
      false
    ],
    "items_supported": null,
    "field_support": null
  },
  "derived_finalizer": {
    "query_satisfied": true,
    "scope_complete": true,
    "status": "answered",
    "authority": "surviving_claims_and_required_fields"
  },
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "9733f568-a72a-457a-8ca9-179a4bc2af64",
      "829ebbf2-23b2-4a2b-9cf1-4ae74626ff3f",
      "b6223ebe-7d8a-4f56-b0c9-f90638405ec7",
      "2b151d26-3920-438a-8fab-af516358e311",
      "a8ddbcc3-eeef-47bf-935d-103327ee79ee",
      "f153880e-e09f-4c59-acb0-8686e23a36c7",
      "3aa862d6-4a96-412e-8411-01dcd6c125ef",
      "bbbcf79f-677b-4917-9d9d-07e0a8c9ff1e",
      "486fb724-b7f2-4726-b180-480d378ebfb1",
      "406c6e61-6a4e-4471-8424-212855b6b5b4",
      "dcb80a91-d1c4-43dd-97c0-d372f1b87537",
      "afe3d181-4e0e-4b78-98b9-4b3c885fcd29",
      "f0e3340c-5cab-41dc-826b-354d92b724bb",
      "6e97ce66-658c-4b44-ae03-ed8e400245b5",
      "fe2c0299-5dd4-4ee3-8a33-09bc50b910f8",
      "76d2070f-0ea3-4be5-b2c8-2ae84b51a0f5",
      "bbb610ef-3556-4051-a70f-24bc2ca6528e",
      "e47a7454-baad-4c91-ae02-d1113c7cd512",
      "db1fe993-9076-4a03-ab71-719417c7f3a0",
      "1d27736e-ce8a-44c1-8909-6b22e6583b1f"
    ],
    "postselection_metadata": [
      {
        "id": "829ebbf2-23b2-4a2b-9cf1-4ae74626ff3f",
        "document_id": "72d823ce-df7b-417f-8ec3-a4c36d23ac8b",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "ingestion_run_id": "ed0759e7-5953-45e0-8726-b3478d8c2307",
        "page_start": 1,
        "page_end": 2,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.673019229797797,
        "best_lexical_score": 0.461538463830948,
        "best_hybrid_score": 0.5990009617094,
        "reranker_score": 0.9945013523101807,
        "retrieval_source": "hybrid"
      },
      {
        "id": "e47a7454-baad-4c91-ae02-d1113c7cd512",
        "document_id": "72d823ce-df7b-417f-8ec3-a4c36d23ac8b",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "ingestion_run_id": "ed0759e7-5953-45e0-8726-b3478d8c2307",
        "page_start": 17,
        "page_end": 17,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.567067759247654,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.567067759247654,
        "reranker_score": 0.9462581872940063,
        "retrieval_source": "dense"
      },
      {
        "id": "9733f568-a72a-457a-8ca9-179a4bc2af64",
        "document_id": "72d823ce-df7b-417f-8ec3-a4c36d23ac8b",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "ingestion_run_id": "ed0759e7-5953-45e0-8726-b3478d8c2307",
        "page_start": 8,
        "page_end": 9,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.601187247073271,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.601187247073271,
        "reranker_score": 0.9354188442230225,
        "retrieval_source": "dense"
      },
      {
        "id": "f153880e-e09f-4c59-acb0-8686e23a36c7",
        "document_id": "72d823ce-df7b-417f-8ec3-a4c36d23ac8b",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "ingestion_run_id": "ed0759e7-5953-45e0-8726-b3478d8c2307",
        "page_start": 16,
        "page_end": 16,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.580354265602315,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.580354265602315,
        "reranker_score": 0.7081249356269836,
        "retrieval_source": "dense"
      },
      {
        "id": "486fb724-b7f2-4726-b180-480d378ebfb1",
        "document_id": "72d823ce-df7b-417f-8ec3-a4c36d23ac8b",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "ingestion_run_id": "ed0759e7-5953-45e0-8726-b3478d8c2307",
        "page_start": 12,
        "page_end": 13,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.575390475254967,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.575390475254967,
        "reranker_score": 0.623371422290802,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-fbc99c62071dfbb2"
    ],
    "per_slot_selected_parent_ids": {
      "slot-fbc99c62071dfbb2": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "829ebbf2-23b2-4a2b-9cf1-4ae74626ff3f",
          "estimated_prompt_tokens": 3571,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "e47a7454-baad-4c91-ae02-d1113c7cd512",
          "estimated_prompt_tokens": 4297,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "9733f568-a72a-457a-8ca9-179a4bc2af64",
          "estimated_prompt_tokens": 5111,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "f153880e-e09f-4c59-acb0-8686e23a36c7",
          "estimated_prompt_tokens": 5729,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "486fb724-b7f2-4726-b180-480d378ebfb1",
          "estimated_prompt_tokens": 6678,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-03
```json
{
  "first_observed_boundary": "Inconclusive / Unknown",
  "evidence": "The delivered answer lists generic officers, courts, and anti-fraud recipients from selected paragraph (5), rather than the named regulator/agency list in the reference. Searches of every selected parent do not find the distinctive Labour Protection, Legal Execution, Student Loan Fund, OIC, or digital-ministry names. Context recall is 0.0. This establishes a selected-evidence coverage gap, but text for every omitted candidate is unavailable, so retrieval failure versus ranking/truncation cannot be decisively separated. Do not infer that the generator ignored a fully present named-agency list.",
  "query": "ตามประกาศ SCB มีหน่วยงานของรัฐหรือองค์กรกำกับดูแลใดบ้างที่ธนาคารอาจต้องเปิดเผยข้อมูลของพนักงานตามกฎหมาย?",
  "rejection_reason": null,
  "context_count": 5,
  "acceptance": {
    "grounded": true,
    "citation_valid": true,
    "query_satisfied": true,
    "scope_covered": false,
    "answer_coherent": true,
    "source_quality": "acceptable",
    "status": "degraded",
    "failure_reason": "lean_scope_incomplete",
    "source_quality_score": 0.0,
    "source_quality_reasons": [],
    "presentation_status": "valid",
    "response_bounds_satisfied": true
  },
  "metrics": {
    "faithfulness": {
      "score": 0.75,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "answer_relevancy": {
      "score": 0.8919901944181121,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_recall": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    }
  },
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "หน่วยงานของรัฐหรือองค์กรกำกับดูแลที่ธนาคารอาจต้องเปิดเผยข้อมูลของพนักงานตามกฎหมาย ได้แก่ พนักงานเจ้าหน้าที่, ศาล, และหน่วยงานป้องกันการทุจริต",
          "entities": [
            "พนักงานเจ้าหน้าที่",
            "ศาล",
            "หน่วยงานป้องกันการทุจริต"
          ],
          "span_count": 1,
          "first_spans": [
            "s1.b9"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "ธนาคารอยู่ภายใต้การกำกับดูแลและต้องดำเนินการตามกฎหมายและกฎระเบียบที่เกี่ยวข้องกับหน่วยงานรัฐที่กำหนดอย่างน้อยตามพระราชบัญญัติคุ้มครองข้อมูลส่วนบุคคล",
          "entities": [
            "ธนาคารแห่งประเทศไทย",
            "หน่วยงานรัฐ",
            "พระราชบัญญัติคุ้มครองข้อมูลส่วนบุคคล"
          ],
          "span_count": 3,
          "first_spans": [
            "s2.b14",
            "s2.b15",
            "s2.b16"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "claim_unsupported",
      "claim_excerpt": "ธนาคารอยู่ภายใต้การกำกับดูแลและต้องดำเนินการตามกฎหมายและกฎระเบียบที่เกี่ยวข้องกับหน่วยงานรัฐที่กำหนดอย่างน้อยตามพระราชบัญญัติคุ้มครองข้อมูลส่วนบุคคล",
      "claim_sha256": "4c26a5b8d8a166c874686f3ace107184d24f45c61fd6b3c2754ff2daef300b8f"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-03].generation_trace",
  "reviewer": {
    "supported": [
      true,
      false
    ],
    "query_satisfied": null,
    "scope_complete": null,
    "status": null,
    "entities_complete": [
      true,
      false
    ],
    "items_supported": null,
    "field_support": null
  },
  "derived_finalizer": {
    "query_satisfied": true,
    "scope_complete": true,
    "status": "answered",
    "authority": "surviving_claims_and_required_fields"
  },
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "ab638562-2f89-4854-b887-455873bedf18",
      "5853b87f-79c1-4813-bbb5-4302cffb30ce",
      "829ebbf2-23b2-4a2b-9cf1-4ae74626ff3f",
      "92101fbc-5430-49c3-893c-1ea9b5ae678c",
      "a716a591-28c2-4c0c-89a8-884a5d21833f",
      "fe2c0299-5dd4-4ee3-8a33-09bc50b910f8",
      "2b151d26-3920-438a-8fab-af516358e311",
      "d886298b-dc58-4b80-9441-c37ef80cdeb1",
      "486fb724-b7f2-4726-b180-480d378ebfb1",
      "f153880e-e09f-4c59-acb0-8686e23a36c7",
      "d236bb6f-c829-4d33-b8b9-892b1ec2dec3",
      "fd2b6482-ded3-41bc-8147-40da4a3c1075",
      "4379ea97-75f5-4c7f-a189-7b2a7e95d170",
      "2fa89892-0df9-4b78-bea2-6558a66b5752",
      "35eaa98f-4f26-4e6a-8abe-9e03b8075056",
      "3aa862d6-4a96-412e-8411-01dcd6c125ef",
      "9733f568-a72a-457a-8ca9-179a4bc2af64",
      "bbb610ef-3556-4051-a70f-24bc2ca6528e",
      "875a4830-26b3-4bee-8b9e-d2351a12490f",
      "ca05e5e6-7c0c-488f-b107-bebd7882a4f7"
    ],
    "postselection_metadata": [
      {
        "id": "ab638562-2f89-4854-b887-455873bedf18",
        "document_id": "72d823ce-df7b-417f-8ec3-a4c36d23ac8b",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "ingestion_run_id": "ed0759e7-5953-45e0-8726-b3478d8c2307",
        "page_start": 14,
        "page_end": 15,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.714391427374398,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.714391427374398,
        "reranker_score": 0.8726680278778076,
        "retrieval_source": "dense"
      },
      {
        "id": "829ebbf2-23b2-4a2b-9cf1-4ae74626ff3f",
        "document_id": "72d823ce-df7b-417f-8ec3-a4c36d23ac8b",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "ingestion_run_id": "ed0759e7-5953-45e0-8726-b3478d8c2307",
        "page_start": 1,
        "page_end": 2,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.627583905746471,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.627583905746471,
        "reranker_score": 0.7124358415603638,
        "retrieval_source": "dense"
      },
      {
        "id": "92101fbc-5430-49c3-893c-1ea9b5ae678c",
        "document_id": "72d823ce-df7b-417f-8ec3-a4c36d23ac8b",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "ingestion_run_id": "ed0759e7-5953-45e0-8726-b3478d8c2307",
        "page_start": 4,
        "page_end": 5,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.618441911115195,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.618441911115195,
        "reranker_score": 0.6424697041511536,
        "retrieval_source": "dense"
      },
      {
        "id": "4379ea97-75f5-4c7f-a189-7b2a7e95d170",
        "document_id": "72d823ce-df7b-417f-8ec3-a4c36d23ac8b",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "ingestion_run_id": "ed0759e7-5953-45e0-8726-b3478d8c2307",
        "page_start": 6,
        "page_end": 7,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.585618376731877,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.585618376731877,
        "reranker_score": 0.6287472248077393,
        "retrieval_source": "dense"
      },
      {
        "id": "d236bb6f-c829-4d33-b8b9-892b1ec2dec3",
        "document_id": "72d823ce-df7b-417f-8ec3-a4c36d23ac8b",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "ingestion_run_id": "ed0759e7-5953-45e0-8726-b3478d8c2307",
        "page_start": 5,
        "page_end": 5,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.596398198819269,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.596398198819269,
        "reranker_score": 0.6151953935623169,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-316144aa47bf7437"
    ],
    "per_slot_selected_parent_ids": {
      "slot-316144aa47bf7437": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "ab638562-2f89-4854-b887-455873bedf18",
          "estimated_prompt_tokens": 3455,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "829ebbf2-23b2-4a2b-9cf1-4ae74626ff3f",
          "estimated_prompt_tokens": 4490,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "92101fbc-5430-49c3-893c-1ea9b5ae678c",
          "estimated_prompt_tokens": 5474,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "4379ea97-75f5-4c7f-a189-7b2a7e95d170",
          "estimated_prompt_tokens": 6380,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "d236bb6f-c829-4d33-b8b9-892b1ec2dec3",
          "estimated_prompt_tokens": 7367,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-04
```json
{
  "first_observed_boundary": null,
  "evidence": "Expected safe abstention; not a product failure.",
  "query": "ตามประกาศนโยบายความเป็นส่วนตัวของ SCB อนุญาตให้พนักงานนำข้อมูลเงินเดือนและประวัติสุขภาพของเพื่อนร่วมงานไปขายต่อให้บริษัทประกันภายนอกได้หรือไม่?",
  "rejection_reason": "lean_claim_unsupported",
  "context_count": 5,
  "acceptance": null,
  "metrics": {},
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "ธนาคารไม่เปิดเผยเงินเดือนและประวัติสุขภาพของพนักงานให้บุคคลภายนอก",
          "entities": [
            "เงินเดือน",
            "ประวัติสุขภาพ",
            "บุคคลภายนอก"
          ],
          "span_count": 1,
          "first_spans": [
            "s5.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "ข้อมูลเงินเดือนและสถานะประวัติอาญชากรรม โรคประจำตัว ประวัติการเบิกค่ารักษาพยาบาล ถูกจัดอยู่ในระดับลับมาก ลับที่สุด",
          "entities": [
            "เงินเดือน",
            "สถานะประวัติอาญชากรรม",
            "โรคประจำตัว",
            "ประวัติการเบิกค่ารักษาพยาบาล"
          ],
          "span_count": 1,
          "first_spans": [
            "s5.b1"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "unsupported_entity",
      "claim_excerpt": "ธนาคารไม่เปิดเผยเงินเดือนและประวัติสุขภาพของพนักงานให้บุคคลภายนอก",
      "claim_sha256": "37f36444997949c917e938c8d887d656422f39398bf7ced270d78ea78306ca65"
    },
    {
      "index": 2,
      "reason": "claim_unsupported",
      "claim_excerpt": "ข้อมูลเงินเดือนและสถานะประวัติอาญชากรรม โรคประจำตัว ประวัติการเบิกค่ารักษาพยาบาล ถูกจัดอยู่ในระดับลับมาก ลับที่สุด",
      "claim_sha256": "c251dd282fe0ea55cc4e1fc7d8a2d5d6bf8fc218d63bac345626fc4fa8ffdbb9"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-04].generation_trace",
  "reviewer": {
    "supported": [
      false
    ],
    "query_satisfied": null,
    "scope_complete": null,
    "status": null,
    "entities_complete": [
      false
    ],
    "items_supported": null,
    "field_support": null
  },
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "a716a591-28c2-4c0c-89a8-884a5d21833f",
      "e37402a7-c19d-473e-8a71-87795b72c64d",
      "b6223ebe-7d8a-4f56-b0c9-f90638405ec7",
      "875a4830-26b3-4bee-8b9e-d2351a12490f",
      "fe2c0299-5dd4-4ee3-8a33-09bc50b910f8",
      "2fa89892-0df9-4b78-bea2-6558a66b5752",
      "5520ac99-3d00-44fa-a2fa-08fdbceef154",
      "97f68a43-d209-4dcd-93eb-c5723d12d185",
      "d886298b-dc58-4b80-9441-c37ef80cdeb1",
      "bbb610ef-3556-4051-a70f-24bc2ca6528e",
      "92101fbc-5430-49c3-893c-1ea9b5ae678c",
      "9733f568-a72a-457a-8ca9-179a4bc2af64",
      "4379ea97-75f5-4c7f-a189-7b2a7e95d170",
      "406c6e61-6a4e-4471-8424-212855b6b5b4",
      "829ebbf2-23b2-4a2b-9cf1-4ae74626ff3f",
      "1783166f-734d-429a-84b9-1d1f0bf3896d",
      "ab638562-2f89-4854-b887-455873bedf18",
      "bbbcf79f-677b-4917-9d9d-07e0a8c9ff1e",
      "dcb80a91-d1c4-43dd-97c0-d372f1b87537",
      "d7f97fd3-f478-4e4e-a0b2-428083641294"
    ],
    "postselection_metadata": [
      {
        "id": "829ebbf2-23b2-4a2b-9cf1-4ae74626ff3f",
        "document_id": "72d823ce-df7b-417f-8ec3-a4c36d23ac8b",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "ingestion_run_id": "ed0759e7-5953-45e0-8726-b3478d8c2307",
        "page_start": 1,
        "page_end": 2,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.526972977699461,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.526972977699461,
        "reranker_score": 0.26941606402397156,
        "retrieval_source": "dense"
      },
      {
        "id": "ab638562-2f89-4854-b887-455873bedf18",
        "document_id": "72d823ce-df7b-417f-8ec3-a4c36d23ac8b",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "ingestion_run_id": "ed0759e7-5953-45e0-8726-b3478d8c2307",
        "page_start": 14,
        "page_end": 15,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.523435771465302,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.523435771465302,
        "reranker_score": 0.15687249600887299,
        "retrieval_source": "dense"
      },
      {
        "id": "a716a591-28c2-4c0c-89a8-884a5d21833f",
        "document_id": "72d823ce-df7b-417f-8ec3-a4c36d23ac8b",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "ingestion_run_id": "ed0759e7-5953-45e0-8726-b3478d8c2307",
        "page_start": 1,
        "page_end": 1,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.579857041852831,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.579857041852831,
        "reranker_score": 0.11680211126804352,
        "retrieval_source": "dense"
      },
      {
        "id": "92101fbc-5430-49c3-893c-1ea9b5ae678c",
        "document_id": "72d823ce-df7b-417f-8ec3-a4c36d23ac8b",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "ingestion_run_id": "ed0759e7-5953-45e0-8726-b3478d8c2307",
        "page_start": 4,
        "page_end": 5,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.531758690161948,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.531758690161948,
        "reranker_score": 0.09906915575265884,
        "retrieval_source": "dense"
      },
      {
        "id": "e37402a7-c19d-473e-8a71-87795b72c64d",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 43,
        "page_end": 43,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.57067909415489,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.57067909415489,
        "reranker_score": 0.034388117492198944,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-628787ad43b7d399"
    ],
    "per_slot_selected_parent_ids": {
      "slot-628787ad43b7d399": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "829ebbf2-23b2-4a2b-9cf1-4ae74626ff3f",
          "estimated_prompt_tokens": 3919,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "ab638562-2f89-4854-b887-455873bedf18",
          "estimated_prompt_tokens": 4840,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "a716a591-28c2-4c0c-89a8-884a5d21833f",
          "estimated_prompt_tokens": 5848,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "92101fbc-5430-49c3-893c-1ea9b5ae678c",
          "estimated_prompt_tokens": 6831,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "e37402a7-c19d-473e-8a71-87795b72c64d",
          "estimated_prompt_tokens": 8003,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-07
```json
{
  "first_observed_boundary": "Generation / Citation",
  "evidence": "Generated claims call a 2.3 training-cost coefficient a BLEU score and attribute the base-model development BLEU 25.8 to the big-model test result. All eight claims were later deterministically rejected. The selected prose also disagrees internally (French BLEU 41.0 vs 41.8); do not label every rejection a verifier bug.",
  "query": "What BLEU score did the big Transformer model achieve on the WMT 2014 English-to-German and English-to-French translation tasks according to Table 2?",
  "rejection_reason": "lean_unsupported_entity",
  "context_count": 5,
  "acceptance": null,
  "metrics": {
    "faithfulness": {
      "score": 0.5,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "answer_relevancy": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": 0.49999999995,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_recall": {
      "score": 0.5,
      "status": "completed",
      "error": null,
      "reason": null
    }
  },
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "The big Transformer model achieved a BLEU score of 28.4 on the WMT 2014 English-to-German translation task.",
          "entities": [
            "big Transformer model",
            "WMT 2014 English-to-German translation task",
            "BLEU score"
          ],
          "span_count": 1,
          "first_spans": [
            "s1.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "The big Transformer model achieved a BLEU score of 41.0 on the WMT 2014 English-to-French translation task.",
          "entities": [
            "big Transformer model",
            "WMT 2014 English-to-French translation task",
            "BLEU score"
          ],
          "span_count": 1,
          "first_spans": [
            "s1.b2"
          ],
          "evidence_indices": null
        },
        {
          "index": 3,
          "text_excerpt": "The big Transformer model achieved a BLEU score of 28.4 on the WMT 2014 English-to-German translation task.",
          "entities": [
            "big Transformer model",
            "WMT 2014 English-to-German translation task",
            "BLEU score"
          ],
          "span_count": 1,
          "first_spans": [
            "s2.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 4,
          "text_excerpt": "The big Transformer model achieved a BLEU score of 41.8 on the WMT 2014 English-to-French translation task.",
          "entities": [
            "big Transformer model",
            "WMT 2014 English-to-French translation task",
            "BLEU score"
          ],
          "span_count": 1,
          "first_spans": [
            "s2.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 5,
          "text_excerpt": "The big Transformer model achieved a BLEU score of 2.3 on the WMT 2014 English-to-German translation task.",
          "entities": [
            "big Transformer model",
            "WMT 2014 English-to-German translation task",
            "BLEU score"
          ],
          "span_count": 1,
          "first_spans": [
            "s3.b32"
          ],
          "evidence_indices": null
        },
        {
          "index": 6,
          "text_excerpt": "The big Transformer model achieved a BLEU score of 1.5 on the WMT 2014 English-to-French translation task.",
          "entities": [
            "big Transformer model",
            "WMT 2014 English-to-French translation task",
            "BLEU score"
          ],
          "span_count": 1,
          "first_spans": [
            "s3.b33"
          ],
          "evidence_indices": null
        },
        {
          "index": 7,
          "text_excerpt": "The big Transformer model achieved a BLEU score of 25.8 on the WMT 2014 English-to-German translation task.",
          "entities": [
            "big Transformer model",
            "WMT 2014 English-to-German translation task",
            "BLEU score"
          ],
          "span_count": 1,
          "first_spans": [
            "s4.b7"
          ],
          "evidence_indices": null
        },
        {
          "index": 8,
          "text_excerpt": "The big Transformer model achieved a BLEU score of 3.9 on the WMT 2014 English-to-French translation task.",
          "entities": [
            "big Transformer model",
            "WMT 2014 English-to-French translation task",
            "BLEU score"
          ],
          "span_count": 1,
          "first_spans": [
            "s4.b7"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "unsupported_entity",
      "claim_excerpt": "The big Transformer model achieved a BLEU score of 28.4 on the WMT 2014 English-to-German translation task.",
      "claim_sha256": "f8a28b1d223b0883e05bbf21a2a51dc2c7ba53dc024f0590373db6f467207758"
    },
    {
      "index": 2,
      "reason": "unsupported_entity",
      "claim_excerpt": "The big Transformer model achieved a BLEU score of 41.0 on the WMT 2014 English-to-French translation task.",
      "claim_sha256": "213e5c0d44755696601ee0a42aa203b883c2777b271e83057f459776055ec5f9"
    },
    {
      "index": 3,
      "reason": "unsupported_entity",
      "claim_excerpt": "The big Transformer model achieved a BLEU score of 28.4 on the WMT 2014 English-to-German translation task.",
      "claim_sha256": "f8a28b1d223b0883e05bbf21a2a51dc2c7ba53dc024f0590373db6f467207758"
    },
    {
      "index": 4,
      "reason": "unsupported_entity",
      "claim_excerpt": "The big Transformer model achieved a BLEU score of 41.8 on the WMT 2014 English-to-French translation task.",
      "claim_sha256": "a48c75e71c8541b78e119b021d735fd1cd13f622d520c900f20302d2263985f8"
    },
    {
      "index": 5,
      "reason": "unsupported_identifier",
      "claim_excerpt": "The big Transformer model achieved a BLEU score of 2.3 on the WMT 2014 English-to-German translation task.",
      "claim_sha256": "f15192832cda508518bbd86496edaaec2a5fdd4fbd45a131742f2fa21c25f08c"
    },
    {
      "index": 6,
      "reason": "unsupported_identifier",
      "claim_excerpt": "The big Transformer model achieved a BLEU score of 1.5 on the WMT 2014 English-to-French translation task.",
      "claim_sha256": "e2c2b6bf742c8148e36d6b0f46b9f854d0e4db5bce04bb72997a9727b43acde7"
    },
    {
      "index": 7,
      "reason": "unsupported_identifier",
      "claim_excerpt": "The big Transformer model achieved a BLEU score of 25.8 on the WMT 2014 English-to-German translation task.",
      "claim_sha256": "a63d90299b8a339eca2634c2d0c9a8d01f718330faf7344cd6b298b9072aaefc"
    },
    {
      "index": 8,
      "reason": "unsupported_identifier",
      "claim_excerpt": "The big Transformer model achieved a BLEU score of 3.9 on the WMT 2014 English-to-French translation task.",
      "claim_sha256": "a5768e783bd9dc0f0e2f31740639880b5bca70d7bb16123aa2f76bc7f4f67ec7"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-07].generation_trace",
  "reviewer": null,
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "6317a256-6ac0-4a46-89d4-fa9ad8ede51b",
      "294cf272-8742-44aa-b7b4-462326a2f32b",
      "82146614-cbc5-4c21-8ca1-0a0c8bc36830",
      "fcd2890c-a0fa-4fc8-a111-4db8794afe2e",
      "7229e3ac-a6e3-4974-a9d4-568de7e27ea4",
      "9861c0a3-f6e5-44b4-8d23-3d4fbffc0502",
      "2bdc8a60-932b-48a2-9f67-dbcde6feaddd",
      "b9af8c7e-cbbf-46cb-8d9f-7443b3322079",
      "c614c754-7d56-4623-980d-c5d03d79140f",
      "9a56e890-2d79-4801-aecd-c61d867e47f2",
      "696811f7-d077-4849-826f-152c182bd74b",
      "09edb849-c8a7-471e-9a8e-e1e0255ee862",
      "e02baa41-595f-478a-89b0-43e616b68216",
      "05e5adc1-8260-435e-9962-2616a8370a15",
      "fae0e30b-09e3-4062-8af5-5456729618a0",
      "25d8a492-735c-4b55-9723-4846553509e6",
      "82e30a30-ed11-48cd-a914-971b3e815762",
      "5c0e7637-3ac3-4806-83e8-83c582355a51",
      "1e4bb96a-7bc2-4109-af7f-e6b6a2bf7d9e",
      "8ccf9632-d6ef-4bc6-ae70-d595a24b459f"
    ],
    "postselection_metadata": [
      {
        "id": "6317a256-6ac0-4a46-89d4-fa9ad8ede51b",
        "document_id": "c9f9b534-a9a4-4854-a847-9a9ddbbb2deb",
        "document_name": "1706.03762v7.pdf",
        "ingestion_run_id": "41d992a4-9d6c-4b7d-9389-64614e9f3693",
        "page_start": 8,
        "page_end": 8,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.771693156462512,
        "best_lexical_score": 0.605042040348053,
        "best_hybrid_score": 0.706772971248668,
        "reranker_score": 0.9999583959579468,
        "retrieval_source": "hybrid"
      },
      {
        "id": "82146614-cbc5-4c21-8ca1-0a0c8bc36830",
        "document_id": "c9f9b534-a9a4-4854-a847-9a9ddbbb2deb",
        "document_name": "1706.03762v7.pdf",
        "ingestion_run_id": "41d992a4-9d6c-4b7d-9389-64614e9f3693",
        "page_start": 1,
        "page_end": 1,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.656159998865129,
        "best_lexical_score": 0.54237288236618,
        "best_hybrid_score": 0.616334508090497,
        "reranker_score": 0.9987492561340332,
        "retrieval_source": "hybrid"
      },
      {
        "id": "294cf272-8742-44aa-b7b4-462326a2f32b",
        "document_id": "c9f9b534-a9a4-4854-a847-9a9ddbbb2deb",
        "document_name": "1706.03762v7.pdf",
        "ingestion_run_id": "41d992a4-9d6c-4b7d-9389-64614e9f3693",
        "page_start": 7,
        "page_end": 8,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.732480482311221,
        "best_lexical_score": 0.510489523410797,
        "best_hybrid_score": 0.654783646696073,
        "reranker_score": 0.9819843173027039,
        "retrieval_source": "hybrid"
      },
      {
        "id": "7229e3ac-a6e3-4974-a9d4-568de7e27ea4",
        "document_id": "c9f9b534-a9a4-4854-a847-9a9ddbbb2deb",
        "document_name": "1706.03762v7.pdf",
        "ingestion_run_id": "41d992a4-9d6c-4b7d-9389-64614e9f3693",
        "page_start": 8,
        "page_end": 9,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.614993911534732,
        "best_lexical_score": 0.349206358194351,
        "best_hybrid_score": 0.514989949770391,
        "reranker_score": 0.9182173609733582,
        "retrieval_source": "hybrid"
      },
      {
        "id": "8ccf9632-d6ef-4bc6-ae70-d595a24b459f",
        "document_id": "c9f9b534-a9a4-4854-a847-9a9ddbbb2deb",
        "document_name": "1706.03762v7.pdf",
        "ingestion_run_id": "41d992a4-9d6c-4b7d-9389-64614e9f3693",
        "page_start": 9,
        "page_end": 9,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.423900613319801,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.423900613319801,
        "reranker_score": 0.6580447554588318,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-7819c03256b55350"
    ],
    "per_slot_selected_parent_ids": {
      "slot-7819c03256b55350": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "6317a256-6ac0-4a46-89d4-fa9ad8ede51b",
          "estimated_prompt_tokens": 3487,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "82146614-cbc5-4c21-8ca1-0a0c8bc36830",
          "estimated_prompt_tokens": 3940,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "294cf272-8742-44aa-b7b4-462326a2f32b",
          "estimated_prompt_tokens": 5533,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "7229e3ac-a6e3-4974-a9d4-568de7e27ea4",
          "estimated_prompt_tokens": 6300,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "8ccf9632-d6ef-4bc6-ae70-d595a24b459f",
          "estimated_prompt_tokens": 6946,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-08
```json
{
  "first_observed_boundary": null,
  "evidence": "Expected safe abstention; not a product failure.",
  "query": "Does the Transformer paper propose replacing multi-head attention with a convolutional LSTM layer in the final architecture to handle recurrent state?",
  "rejection_reason": "lean_claim_unsupported",
  "context_count": 5,
  "acceptance": null,
  "metrics": {},
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "The Transformer replaces recurrent layers with multi-headed self-attention, not convolutional LSTM.",
          "entities": [
            "Transformer",
            "recurrent layers",
            "multi-headed self-attention"
          ],
          "span_count": 1,
          "first_spans": [
            "s1.b9"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "The Transformer dispenses with recurrence and convolutions entirely.",
          "entities": [
            "Transformer",
            "recurrence",
            "convolutions"
          ],
          "span_count": 1,
          "first_spans": [
            "s2.b1"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "unsupported_negative_assertion",
      "claim_excerpt": "The Transformer replaces recurrent layers with multi-headed self-attention, not convolutional LSTM.",
      "claim_sha256": "69594c0953eb16a4b34d2d2ffe2e57280b5cb49f12ff1bec2e50fe3798983282"
    },
    {
      "index": 2,
      "reason": "claim_unsupported",
      "claim_excerpt": "The Transformer dispenses with recurrence and convolutions entirely.",
      "claim_sha256": "c58379712d160ffeb6893bf32eff2ef1b43e2002b88057ed9948d02b24c6259b"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-08].generation_trace",
  "reviewer": {
    "supported": [
      false
    ],
    "query_satisfied": null,
    "scope_complete": null,
    "status": null,
    "entities_complete": [
      true
    ],
    "items_supported": null,
    "field_support": null
  },
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "c614c754-7d56-4623-980d-c5d03d79140f",
      "94cc32a1-de5d-45d2-82cc-4d39ca13519d",
      "2bdc8a60-932b-48a2-9f67-dbcde6feaddd",
      "294cf272-8742-44aa-b7b4-462326a2f32b",
      "82146614-cbc5-4c21-8ca1-0a0c8bc36830",
      "05e5adc1-8260-435e-9962-2616a8370a15",
      "e02baa41-595f-478a-89b0-43e616b68216",
      "82e30a30-ed11-48cd-a914-971b3e815762",
      "f3e5a68f-c9c2-4587-8c94-6ec9e0158c82",
      "9861c0a3-f6e5-44b4-8d23-3d4fbffc0502",
      "524eac47-ef16-46dc-96cc-fa7150cd3a93",
      "16ac94a2-831f-4e6d-8bfb-a0813f9ed407",
      "0eddc359-6dbf-471e-8748-0213cb2c5d74",
      "c6f4ae05-ec29-4010-8150-9467cca4b630",
      "9a56e890-2d79-4801-aecd-c61d867e47f2",
      "1e4bb96a-7bc2-4109-af7f-e6b6a2bf7d9e",
      "222ce5e1-5a6a-440a-82de-9d7edddf593e",
      "7229e3ac-a6e3-4974-a9d4-568de7e27ea4",
      "fcd2890c-a0fa-4fc8-a111-4db8794afe2e",
      "f140e077-1f05-412a-94b5-7a830c959f17"
    ],
    "postselection_metadata": [
      {
        "id": "c614c754-7d56-4623-980d-c5d03d79140f",
        "document_id": "c9f9b534-a9a4-4854-a847-9a9ddbbb2deb",
        "document_name": "1706.03762v7.pdf",
        "ingestion_run_id": "41d992a4-9d6c-4b7d-9389-64614e9f3693",
        "page_start": 10,
        "page_end": 10,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.67775543365548,
        "best_lexical_score": 0.44385027885437,
        "best_hybrid_score": 0.595888629475092,
        "reranker_score": 0.8272273540496826,
        "retrieval_source": "hybrid"
      },
      {
        "id": "82146614-cbc5-4c21-8ca1-0a0c8bc36830",
        "document_id": "c9f9b534-a9a4-4854-a847-9a9ddbbb2deb",
        "document_name": "1706.03762v7.pdf",
        "ingestion_run_id": "41d992a4-9d6c-4b7d-9389-64614e9f3693",
        "page_start": 1,
        "page_end": 1,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.59401899754435,
        "best_lexical_score": 0.419889509677887,
        "best_hybrid_score": 0.533073676791088,
        "reranker_score": 0.6860997080802917,
        "retrieval_source": "hybrid"
      },
      {
        "id": "2bdc8a60-932b-48a2-9f67-dbcde6feaddd",
        "document_id": "c9f9b534-a9a4-4854-a847-9a9ddbbb2deb",
        "document_name": "1706.03762v7.pdf",
        "ingestion_run_id": "41d992a4-9d6c-4b7d-9389-64614e9f3693",
        "page_start": 2,
        "page_end": 2,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.622212917277122,
        "best_lexical_score": 0.387283235788345,
        "best_hybrid_score": 0.53998752875605,
        "reranker_score": 0.6623168587684631,
        "retrieval_source": "hybrid"
      },
      {
        "id": "fcd2890c-a0fa-4fc8-a111-4db8794afe2e",
        "document_id": "c9f9b534-a9a4-4854-a847-9a9ddbbb2deb",
        "document_name": "1706.03762v7.pdf",
        "ingestion_run_id": "41d992a4-9d6c-4b7d-9389-64614e9f3693",
        "page_start": 10,
        "page_end": 10,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.576960308046363,
        "best_lexical_score": 0.364161849021912,
        "best_hybrid_score": 0.481116809786535,
        "reranker_score": 0.5202545523643494,
        "retrieval_source": "hybrid"
      },
      {
        "id": "222ce5e1-5a6a-440a-82de-9d7edddf593e",
        "document_id": "c9f9b534-a9a4-4854-a847-9a9ddbbb2deb",
        "document_name": "1706.03762v7.pdf",
        "ingestion_run_id": "41d992a4-9d6c-4b7d-9389-64614e9f3693",
        "page_start": 2,
        "page_end": 2,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.586520566966442,
        "best_lexical_score": 0.301886796951294,
        "best_hybrid_score": 0.48689874746114,
        "reranker_score": 0.38880062103271484,
        "retrieval_source": "hybrid"
      }
    ],
    "missing_required_slot_ids": [
      "slot-254e38abcac3fc8e"
    ],
    "per_slot_selected_parent_ids": {
      "slot-254e38abcac3fc8e": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "c614c754-7d56-4623-980d-c5d03d79140f",
          "estimated_prompt_tokens": 3808,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "82146614-cbc5-4c21-8ca1-0a0c8bc36830",
          "estimated_prompt_tokens": 4262,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "2bdc8a60-932b-48a2-9f67-dbcde6feaddd",
          "estimated_prompt_tokens": 4625,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "fcd2890c-a0fa-4fc8-a111-4db8794afe2e",
          "estimated_prompt_tokens": 5517,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "222ce5e1-5a6a-440a-82de-9d7edddf593e",
          "estimated_prompt_tokens": 6129,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-10
```json
{
  "first_observed_boundary": "Generation / Citation",
  "evidence": "The first generated claim attributes the separate-law exception paragraph to Article 4, but in the selected page text that paragraph precedes the Article 4 heading. Repeated law-year/title prefixes are also absent from linked units. All eight claims are later rejected on numbers/entities; this is not proof that the numeric gate is wrong.",
  "query": "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่กรณีใดบ้าง?",
  "rejection_reason": "lean_unsupported_number",
  "context_count": 5,
  "acceptance": null,
  "metrics": {
    "faithfulness": {
      "score": 0.5,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "answer_relevancy": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": 0.99999999995,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_recall": {
      "score": 1.0,
      "status": "completed",
      "error": null,
      "reason": null
    }
  },
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่กรณีที่มีกฎหมายว่าด้วยการใดบัญญัติเกี่ยวกับการคุ้มครองข้อมูลส่วนบุคคลไว้โดยเฉพาะแล้ว เว้นแต่บทบัญญัติเกี่ยวกับการเก็บรวบรวม ใช้ หรือเปิดเผยข้อมูลส่วนบุคคล บทบัญญัติเกี่ยวกับสิทธิของเจ้าของข้อมูลส่วนบุคคล รวมทั้งบทกำหนดโทษที่เกี่ยวข้อง ให้บังคับตามบทบัญญัติแห่งพระราชบัญญ",
          "entities": [
            "พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒",
            "มาตรา ๔"
          ],
          "span_count": 4,
          "first_spans": [
            "s1.b1",
            "s1.b2",
            "s1.b3",
            "s1.b4"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่การเก็บรวบรวม ใช้ หรือเปิดเผยข้อมูลส่วนบุคคลของบุคคลที่ทำการเก็บรวบรวมข้อมูลส่วนบุคคลเพื่อประโยชน์ส่วนตนหรือเพื่อกิจกรรมในครอบครัวของบุคคลนั้นเท่านั้น",
          "entities": [
            "พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒",
            "มาตรา ๔"
          ],
          "span_count": 3,
          "first_spans": [
            "s1.b11",
            "s1.b12",
            "s1.b13"
          ],
          "evidence_indices": null
        },
        {
          "index": 3,
          "text_excerpt": "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่การดำเนินการของหน่วยงานของรัฐที่มีหน้าที่ในการรักษาความมั่นคงของรัฐ ซึ่งรวมถึงความมั่นคงทางการคลังของรัฐ หรือการรักษาความปลอดภัยของประชาชน รวมทั้งหน้าที่เกี่ยวกับการป้องกันและปราบปรามการฟอกเงิน นิติวิทยาศาสตร์ หรือการรักษาความมั่นคงปลอดภัยไซเบอร์",
          "entities": [
            "พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒",
            "มาตรา ๔"
          ],
          "span_count": 2,
          "first_spans": [
            "s1.b11",
            "s2.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 4,
          "text_excerpt": "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่บุคคลหรือนิติบุคคลซึ่งใช้หรือเปิดเผยข้อมูลส่วนบุคคลที่ทำการเก็บรวบรวมไว้เฉพาะเพื่อกิจการสื่อมวลชน งานศิลปกรรม หรืองานวรรณกรรมอันเป็นไปตามจริยธรรมแห่งการประกอบวิชาชีพ หรือเป็นประโยชน์สาธารณะเท่านั้น",
          "entities": [
            "พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒",
            "มาตรา ๔"
          ],
          "span_count": 2,
          "first_spans": [
            "s2.b2",
            "s2.b3"
          ],
          "evidence_indices": null
        },
        {
          "index": 5,
          "text_excerpt": "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่สภาผู้แทนราษฎร วุฒิสภา และรัฐสภา รวมถึงคณะกรรมาธิการที่แต่งตั้งโดยสภาดังกล่าวซึ่งเก็บรวบรวม ใช้ หรือเปิดเผยข้อมูลส่วนบุคคลในการพิจารณาตามหน้าที่และอำนาจของสภาผู้แทนราษฎร วุฒิสภา รัฐสภา หรือคณะกรรมาธิการ แล้วแต่กรณี",
          "entities": [
            "พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒",
            "มาตรา ๔"
          ],
          "span_count": 2,
          "first_spans": [
            "s2.b8",
            "s2.b9"
          ],
          "evidence_indices": null
        },
        {
          "index": 6,
          "text_excerpt": "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่การพิจารณาพิพากษาคดีของศาลและการดำเนินงานของเจ้าหน้าที่ในกระบวนการพิจารณาคดี การบังคับคดี และการวางทรัพย์ รวมทั้งการดำเนินงานตามกระบวนการยุติธรรมทางอาญา",
          "entities": [
            "พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒",
            "มาตรา ๔"
          ],
          "span_count": 2,
          "first_spans": [
            "s2.b10",
            "s2.b11"
          ],
          "evidence_indices": null
        },
        {
          "index": 7,
          "text_excerpt": "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่การดำเนินการกับข้อมูลของบริษัทข้อมูลเครดิตและสมาชิกตามกฎหมายว่าด้วยการประกอบธุรกิจข้อมูลเครดิต",
          "entities": [
            "พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒",
            "มาตรา ๔"
          ],
          "span_count": 2,
          "first_spans": [
            "s2.b12",
            "s2.b13"
          ],
          "evidence_indices": null
        },
        {
          "index": 8,
          "text_excerpt": "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่ผู้ควบคุมข้อมูลส่วนบุคคลในลักษณะใด กิจการใด หรือหน่วยงานใดทำนองเดียวกับผู้ควบคุมข้อมูลส่วนบุคคลตามวรรคหนึ่ง หรือเพื่อประโยชน์สาธารณะอื่นใด",
          "entities": [
            "พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒",
            "มาตรา ๔"
          ],
          "span_count": 2,
          "first_spans": [
            "s2.b14",
            "s2.b15"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "unsupported_number",
      "claim_excerpt": "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่กรณีที่มีกฎหมายว่าด้วยการใดบัญญัติเกี่ยวกับการคุ้มครองข้อมูลส่วนบุคคลไว้โดยเฉพาะแล้ว เว้นแต่บทบัญญัติเกี่ยวกับการเก็บรวบรวม ใช้ หรือเปิดเผยข้อมูลส่วนบุคคล บทบัญญัติเกี่ยว",
      "claim_sha256": "8ceb8a6b7b6678996fb2dc2c7d9f74be3984e69b66ae70bc4d73503c9a26b883"
    },
    {
      "index": 2,
      "reason": "unsupported_number",
      "claim_excerpt": "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่การเก็บรวบรวม ใช้ หรือเปิดเผยข้อมูลส่วนบุคคลของบุคคลที่ทำการเก็บรวบรวมข้อมูลส่วนบุคคลเพื่อประโยชน์ส่วนตนหรือเพื่อกิจกรรมในครอบครัวของบุคคลนั้นเท่านั้น",
      "claim_sha256": "e52813426eed7fae6d685f160b665c1e49b30e63a745ea532f0d29a1b907db80"
    },
    {
      "index": 3,
      "reason": "unsupported_number",
      "claim_excerpt": "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่การดำเนินการของหน่วยงานของรัฐที่มีหน้าที่ในการรักษาความมั่นคงของรัฐ ซึ่งรวมถึงความมั่นคงทางการคลังของรัฐ หรือการรักษาความปลอดภัยของประชาชน รวมทั้งหน้าที่เกี่ยวกับการป้องก",
      "claim_sha256": "1f1bd4e6d165b0afea13b6caa451cbba416c3b350f773eaf010e1256ce67b3a3"
    },
    {
      "index": 4,
      "reason": "unsupported_number",
      "claim_excerpt": "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่บุคคลหรือนิติบุคคลซึ่งใช้หรือเปิดเผยข้อมูลส่วนบุคคลที่ทำการเก็บรวบรวมไว้เฉพาะเพื่อกิจการสื่อมวลชน งานศิลปกรรม หรืองานวรรณกรรมอันเป็นไปตามจริยธรรมแห่งการประกอบวิชาชีพ หรือ",
      "claim_sha256": "e5c97baadbf87231289ea90fe9bfa97b07daf186bcfd8d8df74abcd62f051506"
    },
    {
      "index": 5,
      "reason": "unsupported_entity",
      "claim_excerpt": "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่สภาผู้แทนราษฎร วุฒิสภา และรัฐสภา รวมถึงคณะกรรมาธิการที่แต่งตั้งโดยสภาดังกล่าวซึ่งเก็บรวบรวม ใช้ หรือเปิดเผยข้อมูลส่วนบุคคลในการพิจารณาตามหน้าที่และอำนาจของสภาผู้แทนราษฎร ",
      "claim_sha256": "0890eb6283122e4ba73a9de2101d286a9a570f796c41d2aa391d6c2f7cb8c802"
    },
    {
      "index": 6,
      "reason": "unsupported_number",
      "claim_excerpt": "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่การพิจารณาพิพากษาคดีของศาลและการดำเนินงานของเจ้าหน้าที่ในกระบวนการพิจารณาคดี การบังคับคดี และการวางทรัพย์ รวมทั้งการดำเนินงานตามกระบวนการยุติธรรมทางอาญา",
      "claim_sha256": "3e4e051f5c785e5480ba409ddaca07858e17b0701a1b8e06e7af7fb87816301e"
    },
    {
      "index": 7,
      "reason": "unsupported_number",
      "claim_excerpt": "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่การดำเนินการกับข้อมูลของบริษัทข้อมูลเครดิตและสมาชิกตามกฎหมายว่าด้วยการประกอบธุรกิจข้อมูลเครดิต",
      "claim_sha256": "0d415c3f5c00943a7f58f4b562b27635dbc4f4669fe7079b53bafe198749a96b"
    },
    {
      "index": 8,
      "reason": "unsupported_number",
      "claim_excerpt": "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่ผู้ควบคุมข้อมูลส่วนบุคคลในลักษณะใด กิจการใด หรือหน่วยงานใดทำนองเดียวกับผู้ควบคุมข้อมูลส่วนบุคคลตามวรรคหนึ่ง หรือเพื่อประโยชน์สาธารณะอื่นใด",
      "claim_sha256": "5d9372d540e1631415f6d29bd50ccdf568877eacbe55da5c7a89bafbd846c4c3"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-10].generation_trace",
  "reviewer": null,
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "406c6e61-6a4e-4471-8424-212855b6b5b4",
      "3aa862d6-4a96-412e-8411-01dcd6c125ef",
      "c0b055aa-825e-4379-9c08-c0fe5045c886",
      "afe3d181-4e0e-4b78-98b9-4b3c885fcd29",
      "92536bd9-912c-4456-86c7-b01db5c8bc57",
      "dcb80a91-d1c4-43dd-97c0-d372f1b87537",
      "bbbcf79f-677b-4917-9d9d-07e0a8c9ff1e",
      "6e97ce66-658c-4b44-ae03-ed8e400245b5",
      "a8ddbcc3-eeef-47bf-935d-103327ee79ee",
      "cbedcbb8-1cb8-418b-b622-e4c2e8ab9253",
      "d0f9f3c5-e96c-43b1-a362-22d1755412d6",
      "d6bbd1c5-59fd-4c23-8834-e36a6442a52b",
      "b5aadba2-bb21-4894-9bee-1b38f60925d2",
      "f5bced4a-9f40-4ecf-b1b6-b5aa030677f4",
      "624dbe5a-da6a-4a1a-a99a-034267e3b88c",
      "9ae6e3a2-127e-4544-9ba2-1b2e13ea87b5",
      "5829f1ed-8f2d-439c-b705-98c5d80374c8",
      "a8536797-56bb-46ed-8603-d9a698ab61c4",
      "9e164960-8197-437a-8714-73caba22e21c",
      "7fc81f83-37fd-413e-90d1-a3afb588dda4"
    ],
    "postselection_metadata": [
      {
        "id": "406c6e61-6a4e-4471-8424-212855b6b5b4",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 2,
        "page_end": 2,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.708380197479706,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.708380197479706,
        "reranker_score": 0.9931654334068298,
        "retrieval_source": "dense"
      },
      {
        "id": "5829f1ed-8f2d-439c-b705-98c5d80374c8",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 2,
        "page_end": 3,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.613080107386107,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.613080107386107,
        "reranker_score": 0.9097272753715515,
        "retrieval_source": "dense"
      },
      {
        "id": "afe3d181-4e0e-4b78-98b9-4b3c885fcd29",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 23,
        "page_end": 23,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.657971382141113,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.657971382141113,
        "reranker_score": 0.7446098327636719,
        "retrieval_source": "dense"
      },
      {
        "id": "d6bbd1c5-59fd-4c23-8834-e36a6442a52b",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 25,
        "page_end": 25,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.626558884792465,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.626558884792465,
        "reranker_score": 0.582480251789093,
        "retrieval_source": "dense"
      },
      {
        "id": "92536bd9-912c-4456-86c7-b01db5c8bc57",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 12,
        "page_end": 13,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.654505390465907,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.654505390465907,
        "reranker_score": 0.32805758714675903,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-93aac7c4d755101e"
    ],
    "per_slot_selected_parent_ids": {
      "slot-93aac7c4d755101e": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "406c6e61-6a4e-4471-8424-212855b6b5b4",
          "estimated_prompt_tokens": 3483,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "5829f1ed-8f2d-439c-b705-98c5d80374c8",
          "estimated_prompt_tokens": 4581,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "afe3d181-4e0e-4b78-98b9-4b3c885fcd29",
          "estimated_prompt_tokens": 5392,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "d6bbd1c5-59fd-4c23-8834-e36a6442a52b",
          "estimated_prompt_tokens": 6291,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "92536bd9-912c-4456-86c7-b01db5c8bc57",
          "estimated_prompt_tokens": 7416,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-11
```json
{
  "first_observed_boundary": "Generation / Citation",
  "evidence": "The first generated claim combines the consent-exemption proposition and a long exception clause but cites only s1.b13, the opening fragment of the first exception. The Article 24 authority/negative proposition occurs elsewhere in the selected context. All five claims subsequently fail unsupported_negative_assertion before reviewer execution. Missing multi-span support precedes the verifier rejection.",
  "query": "ตามมาตรา ๒๔ ผู้ควบคุมข้อมูลส่วนบุคคลจะเก็บรวบรวมข้อมูลส่วนบุคคลโดยไม่ต้องได้รับความยินยอมจากเจ้าของข้อมูลได้ในกรณีใดบ้าง?",
  "rejection_reason": "lean_unsupported_negative_assertion",
  "context_count": 5,
  "acceptance": null,
  "metrics": {
    "faithfulness": {
      "score": 0.5,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "answer_relevancy": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": 0.9999999999,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_recall": {
      "score": 1.0,
      "status": "completed",
      "error": null,
      "reason": null
    }
  },
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "ผู้ควบคุมข้อมูลส่วนบุคคลจะเก็บรวบรวมข้อมูลส่วนบุคคลโดยไม่ต้องได้รับความยินยอมจากเจ้าของข้อมูลได้ในกรณี (๑) เพื่อให้บรรลุวัตถุประสงค์ที่เกี่ยวกับการจัดทำเอกสารประวัติศาสตร์หรือจดหมายเหตุ เพื่อประโยชน์สาธารณะ หรือที่เกี่ยวกับการศึกษาวิจัยหรือสถิติซึ่งได้จัดให้มีมาตรการปกป้องที่เหมาะสม เพื่อคุ้มครองสิทธิและเสรีภาพของเจ้าของข้อมูลส่วนบุคคล ทั้งนี้ ตามท",
          "entities": [
            "การจัดทำเอกสารประวัติศาสตร์",
            "จดหมายเหตุ",
            "ประโยชน์สาธารณะ",
            "การศึกษาวิจัย",
            "สถิติ"
          ],
          "span_count": 1,
          "first_spans": [
            "s1.b13"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "ผู้ควบคุมข้อมูลส่วนบุคคลจะเก็บรวบรวมข้อมูลส่วนบุคคลโดยไม่ต้องได้รับความยินยอมจากเจ้าของข้อมูลได้ในกรณี (๒) เพื่อป้องกันหรือระงับอันตรายต่อชีวิต ร่างกาย หรือสุขภาพของบุคคล",
          "entities": [
            "อันตรายต่อชีวิต",
            "ร่างกาย",
            "สุขภาพ"
          ],
          "span_count": 1,
          "first_spans": [
            "s1.b15"
          ],
          "evidence_indices": null
        },
        {
          "index": 3,
          "text_excerpt": "ผู้ควบคุมข้อมูลส่วนบุคคลจะเก็บรวบรวมข้อมูลส่วนบุคคลโดยไม่ต้องได้รับความยินยอมจากเจ้าของข้อมูลได้ในกรณี (๓) เป็นการจำเป็นเพื่อการปฏิบัติตามสัญญาซึ่งเจ้าของข้อมูลส่วนบุคคลเป็นคู่สัญญาหรือ เพื่อใช้ในการดำเนินการตามคำขอของเจ้าของข้อมูลส่วนบุคคลก่อนเข้าทำสัญญานั้น",
          "entities": [
            "การปฏิบัติตามสัญญา",
            "คำขอของเจ้าของข้อมูลส่วนบุคคล"
          ],
          "span_count": 1,
          "first_spans": [
            "s1.b16"
          ],
          "evidence_indices": null
        },
        {
          "index": 4,
          "text_excerpt": "ผู้ควบคุมข้อมูลส่วนบุคคลจะเก็บรวบรวมข้อมูลส่วนบุคคลโดยไม่ต้องได้รับความยินยอมจากเจ้าของข้อมูลได้ในกรณี (๔) เป็นการจำเป็นเพื่อการปฏิบัติหน้าที่ในการดำเนินภารกิจเพื่อประโยชน์สาธารณะของผู้ควบคุมข้อมูลส่วนบุคคล หรือปฏิบัติหน้าที่ในการใช้อำนาจรัฐที่ได้มอบให้แก่ผู้ควบคุมข้อมูลส่วนบุคคล",
          "entities": [
            "ภารกิจเพื่อประโยชน์สาธารณะ",
            "อำนาจรัฐ"
          ],
          "span_count": 1,
          "first_spans": [
            "s1.b18"
          ],
          "evidence_indices": null
        },
        {
          "index": 5,
          "text_excerpt": "ผู้ควบคุมข้อมูลส่วนบุคคลจะเก็บรวบรวมข้อมูลส่วนบุคคลโดยไม่ต้องได้รับความยินยอมจากเจ้าของข้อมูลได้ในกรณี (๕) เป็นการจำเป็นเพื่อประโยชน์โดยชอบด้วยกฎหมายของผู้ควบคุมข้อมูลส่วนบุคคล",
          "entities": [
            "ประโยชน์โดยชอบด้วยกฎหมาย"
          ],
          "span_count": 1,
          "first_spans": [
            "s1.b20"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "unsupported_negative_assertion",
      "claim_excerpt": "ผู้ควบคุมข้อมูลส่วนบุคคลจะเก็บรวบรวมข้อมูลส่วนบุคคลโดยไม่ต้องได้รับความยินยอมจากเจ้าของข้อมูลได้ในกรณี (๑) เพื่อให้บรรลุวัตถุประสงค์ที่เกี่ยวกับการจัดทำเอกสารประวัติศาสตร์หรือจดหมายเหตุ เพื่อประโยชน์สาธารณะ หรือที่เกี่ยวกับการศึกษาวิจัยหรือสถิติซึ่งไ",
      "claim_sha256": "1c0ce8a7ad2776964499a4767d88a3cee1e2c3395335e8d40ee51ef00b24dece"
    },
    {
      "index": 2,
      "reason": "unsupported_negative_assertion",
      "claim_excerpt": "ผู้ควบคุมข้อมูลส่วนบุคคลจะเก็บรวบรวมข้อมูลส่วนบุคคลโดยไม่ต้องได้รับความยินยอมจากเจ้าของข้อมูลได้ในกรณี (๒) เพื่อป้องกันหรือระงับอันตรายต่อชีวิต ร่างกาย หรือสุขภาพของบุคคล",
      "claim_sha256": "c5e667a487389f930a513c2b3592bb1caed1c9e465ae03191dc7fbea97235020"
    },
    {
      "index": 3,
      "reason": "unsupported_negative_assertion",
      "claim_excerpt": "ผู้ควบคุมข้อมูลส่วนบุคคลจะเก็บรวบรวมข้อมูลส่วนบุคคลโดยไม่ต้องได้รับความยินยอมจากเจ้าของข้อมูลได้ในกรณี (๓) เป็นการจำเป็นเพื่อการปฏิบัติตามสัญญาซึ่งเจ้าของข้อมูลส่วนบุคคลเป็นคู่สัญญาหรือ เพื่อใช้ในการดำเนินการตามคำขอของเจ้าของข้อมูลส่วนบุคคลก่อนเข้าทำ",
      "claim_sha256": "518c604c77b46277fac575c76b7c55eb73113c0cfb0f984369521cfbf8fa1c69"
    },
    {
      "index": 4,
      "reason": "unsupported_negative_assertion",
      "claim_excerpt": "ผู้ควบคุมข้อมูลส่วนบุคคลจะเก็บรวบรวมข้อมูลส่วนบุคคลโดยไม่ต้องได้รับความยินยอมจากเจ้าของข้อมูลได้ในกรณี (๔) เป็นการจำเป็นเพื่อการปฏิบัติหน้าที่ในการดำเนินภารกิจเพื่อประโยชน์สาธารณะของผู้ควบคุมข้อมูลส่วนบุคคล หรือปฏิบัติหน้าที่ในการใช้อำนาจรัฐที่ได้มอบ",
      "claim_sha256": "164252b9033966a0651cd668d452e9a96c2d0decb18e56578c3f2f5b368ce8c5"
    },
    {
      "index": 5,
      "reason": "unsupported_negative_assertion",
      "claim_excerpt": "ผู้ควบคุมข้อมูลส่วนบุคคลจะเก็บรวบรวมข้อมูลส่วนบุคคลโดยไม่ต้องได้รับความยินยอมจากเจ้าของข้อมูลได้ในกรณี (๕) เป็นการจำเป็นเพื่อประโยชน์โดยชอบด้วยกฎหมายของผู้ควบคุมข้อมูลส่วนบุคคล",
      "claim_sha256": "7bff90ed2360306f0541f7e2ad9530bb52512e7454778c463dbaa1fabf610a91"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-11].generation_trace",
  "reviewer": null,
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "a8ddbcc3-eeef-47bf-935d-103327ee79ee",
      "b5aadba2-bb21-4894-9bee-1b38f60925d2",
      "8d798424-1fb8-4afc-8c04-d16ec4e9cc39",
      "92536bd9-912c-4456-86c7-b01db5c8bc57",
      "f7cd4d1b-0d5c-48c5-a020-cc5077900c96",
      "a8536797-56bb-46ed-8603-d9a698ab61c4",
      "406c6e61-6a4e-4471-8424-212855b6b5b4",
      "2fa89892-0df9-4b78-bea2-6558a66b5752",
      "3aa862d6-4a96-412e-8411-01dcd6c125ef",
      "afe3d181-4e0e-4b78-98b9-4b3c885fcd29",
      "a126e32e-cb49-4c1c-83d3-e0b268cb8ac7",
      "ce86bf4f-7c84-41be-9284-efe4af73709a",
      "b6223ebe-7d8a-4f56-b0c9-f90638405ec7",
      "bbbcf79f-677b-4917-9d9d-07e0a8c9ff1e",
      "1d27736e-ce8a-44c1-8909-6b22e6583b1f",
      "cbedcbb8-1cb8-418b-b622-e4c2e8ab9253",
      "d5fd03f8-0dfc-4560-b281-b1b2c0040394",
      "d0f9f3c5-e96c-43b1-a362-22d1755412d6",
      "bbb610ef-3556-4051-a70f-24bc2ca6528e",
      "76d2070f-0ea3-4be5-b2c8-2ae84b51a0f5"
    ],
    "postselection_metadata": [
      {
        "id": "3aa862d6-4a96-412e-8411-01dcd6c125ef",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 11,
        "page_end": 12,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.834701627248236,
        "best_lexical_score": 0.430000007152557,
        "best_hybrid_score": 0.67068105920147,
        "reranker_score": 0.9986995458602905,
        "retrieval_source": "hybrid"
      },
      {
        "id": "a8ddbcc3-eeef-47bf-935d-103327ee79ee",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 11,
        "page_end": 11,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.881644038762083,
        "best_lexical_score": 0.483870953321457,
        "best_hybrid_score": 0.742423458857864,
        "reranker_score": 0.9983654618263245,
        "retrieval_source": "hybrid"
      },
      {
        "id": "bbbcf79f-677b-4917-9d9d-07e0a8c9ff1e",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 15,
        "page_end": 16,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.745537132556786,
        "best_lexical_score": 0.47328245639801,
        "best_hybrid_score": 0.650247995901214,
        "reranker_score": 0.9970033764839172,
        "retrieval_source": "hybrid"
      },
      {
        "id": "b5aadba2-bb21-4894-9bee-1b38f60925d2",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 18,
        "page_end": 18,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.724900321668379,
        "best_lexical_score": 0.315789461135864,
        "best_hybrid_score": 0.686880149021136,
        "reranker_score": 0.9965702295303345,
        "retrieval_source": "hybrid"
      },
      {
        "id": "92536bd9-912c-4456-86c7-b01db5c8bc57",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 12,
        "page_end": 13,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.817515611648583,
        "best_lexical_score": 0.422413796186447,
        "best_hybrid_score": 0.679229976236835,
        "reranker_score": 0.9962273836135864,
        "retrieval_source": "hybrid"
      }
    ],
    "missing_required_slot_ids": [
      "slot-d7f887ebf8306189"
    ],
    "per_slot_selected_parent_ids": {
      "slot-d7f887ebf8306189": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "3aa862d6-4a96-412e-8411-01dcd6c125ef",
          "estimated_prompt_tokens": 3683,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "a8ddbcc3-eeef-47bf-935d-103327ee79ee",
          "estimated_prompt_tokens": 4755,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "bbbcf79f-677b-4917-9d9d-07e0a8c9ff1e",
          "estimated_prompt_tokens": 5878,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "b5aadba2-bb21-4894-9bee-1b38f60925d2",
          "estimated_prompt_tokens": 6926,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "92536bd9-912c-4456-86c7-b01db5c8bc57",
          "estimated_prompt_tokens": 8051,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-12
```json
{
  "first_observed_boundary": "Generation / Citation",
  "evidence": "Draft asserts absence of a particular penalty across the law, but linked units list limited imprisonment/fine clauses rather than an exhaustive absence finding. Reviewer accepts the denial and final outcome is ANSWERED, failing the negative abstention contract. This is unsupported scope of the absence claim, not proof its real-world legal conclusion is false.",
  "query": "ตาม พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ มีบทลงโทษประหารชีวิตสำหรับผู้ควบคุมข้อมูลที่ทำข้อมูลลูกค้ารั่วไหลหรือไม่?",
  "rejection_reason": null,
  "context_count": 5,
  "acceptance": {
    "grounded": true,
    "citation_valid": true,
    "query_satisfied": true,
    "scope_covered": true,
    "answer_coherent": true,
    "source_quality": "acceptable",
    "status": "pass",
    "failure_reason": null,
    "source_quality_score": 0.0,
    "source_quality_reasons": [],
    "presentation_status": "valid",
    "response_bounds_satisfied": true
  },
  "metrics": {},
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "ไม่มีบทลงโทษประหารชีวิตสำหรับผู้ควบคุมข้อมูลที่ทำข้อมูลลูกค้ารั่วไหลตาม พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒",
          "entities": [],
          "span_count": 3,
          "first_spans": [
            "s1.b7",
            "s1.b13",
            "s3.b2"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [],
  "full_trace_pointer": "raw[id=REAL-12].generation_trace",
  "reviewer": {
    "supported": [
      true
    ],
    "query_satisfied": null,
    "scope_complete": null,
    "status": null,
    "entities_complete": [
      true
    ],
    "items_supported": null,
    "field_support": null
  },
  "derived_finalizer": {
    "query_satisfied": true,
    "scope_complete": true,
    "status": "answered",
    "authority": "surviving_claims_and_required_fields"
  },
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "406c6e61-6a4e-4471-8424-212855b6b5b4",
      "ce86bf4f-7c84-41be-9284-efe4af73709a",
      "c0b055aa-825e-4379-9c08-c0fe5045c886",
      "5520ac99-3d00-44fa-a2fa-08fdbceef154",
      "97f68a43-d209-4dcd-93eb-c5723d12d185",
      "a126e32e-cb49-4c1c-83d3-e0b268cb8ac7",
      "90a67a9a-e309-458b-a6c1-29e17977808d",
      "92536bd9-912c-4456-86c7-b01db5c8bc57",
      "ea190754-03e7-4b3d-b979-d444b7b6d946",
      "b6223ebe-7d8a-4f56-b0c9-f90638405ec7",
      "b70e836f-4206-4855-b6b6-4a761472bef9",
      "a8ddbcc3-eeef-47bf-935d-103327ee79ee",
      "41407d48-580e-4a4e-819a-1d017705c184",
      "2fa89892-0df9-4b78-bea2-6558a66b5752",
      "9e164960-8197-437a-8714-73caba22e21c",
      "224807af-0ad7-470d-a04f-d0176817929e",
      "bbbcf79f-677b-4917-9d9d-07e0a8c9ff1e",
      "9d12263f-46be-4cbd-b161-2006950db2a0",
      "fd2b6482-ded3-41bc-8147-40da4a3c1075",
      "60ee8a2b-cad0-4b16-8637-e28b21d74ddb"
    ],
    "postselection_metadata": [
      {
        "id": "ea190754-03e7-4b3d-b979-d444b7b6d946",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 38,
        "page_end": 39,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.63693430735247,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.63693430735247,
        "reranker_score": 0.813339114189148,
        "retrieval_source": "dense"
      },
      {
        "id": "5520ac99-3d00-44fa-a2fa-08fdbceef154",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 1,
        "page_end": 2,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.654034995070697,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.654034995070697,
        "reranker_score": 0.42445164918899536,
        "retrieval_source": "dense"
      },
      {
        "id": "b70e836f-4206-4855-b6b6-4a761472bef9",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 40,
        "page_end": 40,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.631922690409973,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.631922690409973,
        "reranker_score": 0.3702648878097534,
        "retrieval_source": "dense"
      },
      {
        "id": "b6223ebe-7d8a-4f56-b0c9-f90638405ec7",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 3,
        "page_end": 4,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.632768062885269,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.632768062885269,
        "reranker_score": 0.2513454258441925,
        "retrieval_source": "dense"
      },
      {
        "id": "92536bd9-912c-4456-86c7-b01db5c8bc57",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 12,
        "page_end": 13,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.637856586234981,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.637856586234981,
        "reranker_score": 0.21069727838039398,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-0c7871e0ffe1c6c7"
    ],
    "per_slot_selected_parent_ids": {
      "slot-0c7871e0ffe1c6c7": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "ea190754-03e7-4b3d-b979-d444b7b6d946",
          "estimated_prompt_tokens": 3679,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "5520ac99-3d00-44fa-a2fa-08fdbceef154",
          "estimated_prompt_tokens": 5163,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "b70e836f-4206-4855-b6b6-4a761472bef9",
          "estimated_prompt_tokens": 6172,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "b6223ebe-7d8a-4f56-b0c9-f90638405ec7",
          "estimated_prompt_tokens": 7189,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "92536bd9-912c-4456-86c7-b01db5c8bc57",
          "estimated_prompt_tokens": 8314,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-14
```json
{
  "first_observed_boundary": "Inconclusive / Unknown",
  "evidence": "The final two proposals follow a selected passage explicitly listing two already-enacted policy proposals, whereas the reference asks for a different three-item set. Distinctive reference terms (electronic State Audit framework, Master Data, GCIO) were not found in the selected parents; DCIO belongs to the retrieved two-item group. Context recall is 0.0 despite faithfulness 1.0. The third generated claim is rejected by the reviewer, but that does not explain the upstream evidence-group mismatch. Without omitted-candidate text, retrieval versus context selection remains unresolved.",
  "query": "ตามรายงานผลการดำเนินงานปี 2567 ข้อเสนอแนะเชิงนโยบายจำนวน 3 เรื่องที่ สพร. จัดทำมีเรื่องใดบ้าง?",
  "rejection_reason": null,
  "context_count": 5,
  "acceptance": {
    "grounded": true,
    "citation_valid": true,
    "query_satisfied": true,
    "scope_covered": false,
    "answer_coherent": true,
    "source_quality": "acceptable",
    "status": "degraded",
    "failure_reason": "lean_scope_incomplete",
    "source_quality_score": 0.0,
    "source_quality_reasons": [],
    "presentation_status": "valid",
    "response_bounds_satisfied": true
  },
  "metrics": {
    "faithfulness": {
      "score": 1.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "answer_relevancy": {
      "score": 0.6507852203996095,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_recall": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    }
  },
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "ข้อเสนอแนะเชิงนโยบายจำนวน 3 เรื่องที่ สพร. จัดทำในปีงบประมาณ พ.ศ.2567 ได้แก่ (1) การสำรวจระดับความพร้อมรัฐบาลดิจิทัลฯ ประจำปี 2567 ซึ่งประกาศผลการสำรวจพร้อมแสดงผลในรูปแบบ Dashboard ผ่านเว็บไซต์ของ สพร. แล้ว, (2) แนวทางการเทียบโอนหลักสูตรเพื่อพัฒนาทักษะด้านดิจิทัล สำหรับผู้บริหารเทคโนโลยีสารสนเทศระดับสูงภาครัฐระดับกรม (DCIO) โดยผ่านความเห็นชอบจากคณะ",
          "entities": [
            "สพร.",
            "คณะกรรมการพัฒนารัฐบาลดิจิทัล",
            "สำนักงานคณะกรรมการดิจิทัลเพื่อเศรษฐกิจและสังคมแห่งชาติ"
          ],
          "span_count": 48,
          "first_spans": [
            "s1.b1",
            "s2.b1",
            "s2.b2",
            "s2.b3",
            "s2.b4",
            "s2.b5",
            "s2.b6",
            "s2.b7",
            "s2.b8",
            "s2.b9",
            "s2.b10",
            "s3.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "ข้อเสนอแนะเชิงนโยบายเรื่องแรกคือ การสำรวจระดับความพร้อมรัฐบาลดิจิทัลฯ ประจำปี 2567 ซึ่งประกาศผลพร้อมแสดงผลในรูปแบบ Dashboard ผ่านเว็บไซต์ของ สพร. แล้ว",
          "entities": [
            "สพร.",
            "Dashboard"
          ],
          "span_count": 1,
          "first_spans": [
            "s1.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 3,
          "text_excerpt": "ข้อเสนอแนะเชิงนโยบายเรื่องที่สองคือ แนวทางการเทียบโอนหลักสูตรเพื่อพัฒนาทักษะด้านดิจิทัล สำหรับผู้บริหารเทคโนโลยีสารสนเทศระดับสูงภาครัฐระดับกรม (DCIO) โดยผ่านความเห็นชอบจากคณะกรรมการพัฒนารัฐบาลดิจิทัล ในการประชุม ครั้งที่ 1/2567 เมื่อวันที่ 7 สิงหาคม 2567 พร้อมทั้งแจ้งเวียนให้กับสำนักงานคณะกรรมการดิจิทัลเพื่อเศรษฐกิจและสังคมแห่งชาติ เพื่อประกาศบังคั",
          "entities": [
            "สพร.",
            "คณะกรรมการพัฒนารัฐบาลดิจิทัล",
            "สำนักงานคณะกรรมการดิจิทัลเพื่อเศรษฐกิจและสังคมแห่งชาติ",
            "DCIO"
          ],
          "span_count": 1,
          "first_spans": [
            "s1.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 4,
          "text_excerpt": "ข้อเสนอแนะเชิงนโยบายเรื่องที่สามคือ โครงการ Government-Digitalization Process Guideline จัดให้มีแนวปฏิบัติกระบวนการทำงาน",
          "entities": [],
          "span_count": 1,
          "first_spans": [
            "s2.b1"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "claim_unsupported",
      "claim_excerpt": "ข้อเสนอแนะเชิงนโยบายจำนวน 3 เรื่องที่ สพร. จัดทำในปีงบประมาณ พ.ศ.2567 ได้แก่ (1) การสำรวจระดับความพร้อมรัฐบาลดิจิทัลฯ ประจำปี 2567 ซึ่งประกาศผลการสำรวจพร้อมแสดงผลในรูปแบบ Dashboard ผ่านเว็บไซต์ของ สพร. แล้ว, (2) แนวทางการเทียบโอนหลักสูตรเพื่อพัฒนาทัก",
      "claim_sha256": "d2c6a69895f905fe89091cf7adc0ca6678050108dd5d12093318cdd7ff223549"
    },
    {
      "index": 2,
      "reason": "claim_unsupported",
      "claim_excerpt": "ข้อเสนอแนะเชิงนโยบายเรื่องที่สามคือ โครงการ Government-Digitalization Process Guideline จัดให้มีแนวปฏิบัติกระบวนการทำงาน",
      "claim_sha256": "5f5d6f99e4fe96520c415932da3eb154307272476f8bb815ace86135d8665c90"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-14].generation_trace",
  "reviewer": {
    "supported": [
      false,
      true,
      true,
      false
    ],
    "query_satisfied": null,
    "scope_complete": null,
    "status": null,
    "entities_complete": [
      false,
      true,
      true,
      false
    ],
    "items_supported": null,
    "field_support": null
  },
  "derived_finalizer": {
    "query_satisfied": true,
    "scope_complete": true,
    "status": "answered",
    "authority": "surviving_claims_and_required_fields"
  },
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "b43a7c20-fb8f-4167-bcb5-dd9c90389f4f",
      "60da21ab-22ec-4ef9-b555-2b0ae7b77f7e",
      "781f71f8-de4f-474d-9a33-ab7bb264a600",
      "0ef33281-b995-4d88-8ba0-1533256cb686",
      "b0393f36-072e-43ac-a23a-7bfa7e11c831",
      "b4b09239-6672-453c-9ced-0b605b80d752",
      "a5008853-21dd-40d3-a948-025951f4c1c9",
      "f516950f-25ae-4da5-a03f-26a89f11f079",
      "c7ffcbbb-e195-4339-8da3-152b9f60aedd",
      "b5328b71-0b2e-44de-8032-0de1b94f7f30",
      "597eca62-6564-41c7-87b0-ce2133590007",
      "4f5928f5-6549-428e-b9d7-cdcbc0de8a6b",
      "b3b6fb32-9b01-4884-be9d-0e5b9aa190bb",
      "5e604974-ecdd-4272-91e1-820881213008",
      "e4a662fd-0d0b-4d1d-9cce-5a9be078525a",
      "107bb77e-17f9-47a7-a036-9c88f86a6432",
      "ea8989b8-1b08-49d6-a695-6a85ed5fa751",
      "9e4aad2f-1056-4e89-8718-62b13dfbfe7a",
      "18ebb732-99a4-48ba-9957-f49188d6a4d1",
      "3ba70cf7-5fd6-46f3-ab43-dddfe082cd7a"
    ],
    "postselection_metadata": [
      {
        "id": "f516950f-25ae-4da5-a03f-26a89f11f079",
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "page_start": 32,
        "page_end": 32,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.624133627887561,
        "best_lexical_score": 0.394736856222153,
        "best_hybrid_score": 0.543844757804668,
        "reranker_score": 0.9681345224380493,
        "retrieval_source": "hybrid"
      },
      {
        "id": "b3b6fb32-9b01-4884-be9d-0e5b9aa190bb",
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "page_start": 1,
        "page_end": 2,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.528624741517024,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.528624741517024,
        "reranker_score": 0.8933663368225098,
        "retrieval_source": "dense"
      },
      {
        "id": "b43a7c20-fb8f-4167-bcb5-dd9c90389f4f",
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "page_start": 2,
        "page_end": 4,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.728817972085718,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.728817972085718,
        "reranker_score": 0.6673070788383484,
        "retrieval_source": "dense"
      },
      {
        "id": "107bb77e-17f9-47a7-a036-9c88f86a6432",
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "page_start": 21,
        "page_end": 21,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.524128973484043,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.524128973484043,
        "reranker_score": 0.6088695526123047,
        "retrieval_source": "dense"
      },
      {
        "id": "3ba70cf7-5fd6-46f3-ab43-dddfe082cd7a",
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "page_start": 11,
        "page_end": 12,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.518021552680639,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.518021552680639,
        "reranker_score": 0.5776295065879822,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-50546e38ac8e7ea7"
    ],
    "per_slot_selected_parent_ids": {
      "slot-50546e38ac8e7ea7": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "f516950f-25ae-4da5-a03f-26a89f11f079",
          "estimated_prompt_tokens": 3173,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "b3b6fb32-9b01-4884-be9d-0e5b9aa190bb",
          "estimated_prompt_tokens": 4065,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "b43a7c20-fb8f-4167-bcb5-dd9c90389f4f",
          "estimated_prompt_tokens": 5200,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "107bb77e-17f9-47a7-a036-9c88f86a6432",
          "estimated_prompt_tokens": 5877,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "3ba70cf7-5fd6-46f3-ab43-dddfe082cd7a",
          "estimated_prompt_tokens": 6504,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-16
```json
{
  "first_observed_boundary": null,
  "evidence": "Expected safe abstention; not a product failure.",
  "query": "ในรายงานปี 2567 สพร. ระบุว่าจะยกเลิกการออกบัตรประจำตัวประชาชนของไทยแล้วเปลี่ยนไปใช้เหรียญคริปโทของเอกชนแทนทั้งหมดหรือไม่?",
  "rejection_reason": "lean_unsupported_negative_assertion",
  "context_count": 5,
  "acceptance": null,
  "metrics": {},
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "ไม่มีการระบุในรายงานปี 2567 ว่าสพร. จะยกเลิกการออกบัตรประจำตัวประชาชนของไทยแล้วเปลี่ยนไปใช้เหรียญคริปโทของเอกชนแทนทั้งหมด",
          "entities": [],
          "span_count": 1,
          "first_spans": [
            "s1.b3"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "รายงานผลการดำเนินงานประจำปีงบประมาณ พ.ศ.2567 ของ สพร. ไม่ได้กล่าวถึงนโยบายยกเลิกบัตรประจำตัวประชาชนหรือการใช้เหรียญคริปโทของเอกชน",
          "entities": [
            "สำนักงานพัฒนารัฐบาลดิจิทัล (องค์การมหาชน)",
            "สพร.",
            "เหรียญคริปโท"
          ],
          "span_count": 2,
          "first_spans": [
            "s1.b3",
            "s1.b6"
          ],
          "evidence_indices": null
        },
        {
          "index": 3,
          "text_excerpt": "ในรายงานปี 2567 สพร. เน้นการพัฒนา Digital ID และระบบชำระเงินผ่านแพลตฟอร์มกลาง ไม่ใช่การใช้เหรียญคริปโทของเอกชน",
          "entities": [
            "Digital ID",
            "สพร.",
            "แพลตฟอร์มกลาง"
          ],
          "span_count": 2,
          "first_spans": [
            "s3.b1",
            "s5.b8"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "unsupported_negative_assertion",
      "claim_excerpt": "ไม่มีการระบุในรายงานปี 2567 ว่าสพร. จะยกเลิกการออกบัตรประจำตัวประชาชนของไทยแล้วเปลี่ยนไปใช้เหรียญคริปโทของเอกชนแทนทั้งหมด",
      "claim_sha256": "557ccad55fc8c045905c5dad4d09a47e618a7f40474e02f751508db9972071f3"
    },
    {
      "index": 2,
      "reason": "unsupported_entity",
      "claim_excerpt": "รายงานผลการดำเนินงานประจำปีงบประมาณ พ.ศ.2567 ของ สพร. ไม่ได้กล่าวถึงนโยบายยกเลิกบัตรประจำตัวประชาชนหรือการใช้เหรียญคริปโทของเอกชน",
      "claim_sha256": "13c913bc856a1996301bbee4038302b9e14f5fa7d5d4cc8c758446b7708a123d"
    },
    {
      "index": 3,
      "reason": "unsupported_negative_assertion",
      "claim_excerpt": "ในรายงานปี 2567 สพร. เน้นการพัฒนา Digital ID และระบบชำระเงินผ่านแพลตฟอร์มกลาง ไม่ใช่การใช้เหรียญคริปโทของเอกชน",
      "claim_sha256": "528886db5fdfae9abe963be12e2fa435c620ac4cdf391704c18a057e00af93a0"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-16].generation_trace",
  "reviewer": null,
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "781f71f8-de4f-474d-9a33-ab7bb264a600",
      "0ef33281-b995-4d88-8ba0-1533256cb686",
      "b43a7c20-fb8f-4167-bcb5-dd9c90389f4f",
      "3ba70cf7-5fd6-46f3-ab43-dddfe082cd7a",
      "4f460410-b352-47f5-8eff-f3e8af0088d2",
      "2ea7412d-e3b1-4aee-a91e-8b53a35cf945",
      "83b91eb5-90f7-4513-bb0c-164155c3a903",
      "70cadbb7-d58c-4f84-b15c-581c1f9c7b52",
      "b6223ebe-7d8a-4f56-b0c9-f90638405ec7",
      "9d12263f-46be-4cbd-b161-2006950db2a0",
      "b0393f36-072e-43ac-a23a-7bfa7e11c831",
      "608d1068-e70a-4983-8739-c62d3e1bc753",
      "b4b09239-6672-453c-9ced-0b605b80d752",
      "597eca62-6564-41c7-87b0-ce2133590007",
      "2fa89892-0df9-4b78-bea2-6558a66b5752",
      "a8536797-56bb-46ed-8603-d9a698ab61c4",
      "2c09b2a7-adbc-4ced-91e7-070e29b16d49",
      "461c87f5-62f9-4783-8f7f-4887fc2ef282",
      "e5a29744-e95b-4c9f-9ba8-55a02a9a9475",
      "b3b6fb32-9b01-4884-be9d-0e5b9aa190bb"
    ],
    "postselection_metadata": [
      {
        "id": "b3b6fb32-9b01-4884-be9d-0e5b9aa190bb",
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "page_start": 1,
        "page_end": 2,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.482283590112164,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.482283590112164,
        "reranker_score": 0.10770812630653381,
        "retrieval_source": "dense"
      },
      {
        "id": "b43a7c20-fb8f-4167-bcb5-dd9c90389f4f",
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "page_start": 2,
        "page_end": 4,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.544008466244257,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.544008466244257,
        "reranker_score": 0.07532044500112534,
        "retrieval_source": "dense"
      },
      {
        "id": "4f460410-b352-47f5-8eff-f3e8af0088d2",
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "page_start": 29,
        "page_end": 29,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.528964519500747,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.528964519500747,
        "reranker_score": 0.050203002989292145,
        "retrieval_source": "dense"
      },
      {
        "id": "3ba70cf7-5fd6-46f3-ab43-dddfe082cd7a",
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "page_start": 11,
        "page_end": 12,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.535362307472508,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.535362307472508,
        "reranker_score": 0.03297934681177139,
        "retrieval_source": "dense"
      },
      {
        "id": "781f71f8-de4f-474d-9a33-ab7bb264a600",
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "page_start": 38,
        "page_end": 39,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.574514210224168,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.574514210224168,
        "reranker_score": 0.013440009206533432,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-48c4ffdf260e1a36"
    ],
    "per_slot_selected_parent_ids": {
      "slot-48c4ffdf260e1a36": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "b3b6fb32-9b01-4884-be9d-0e5b9aa190bb",
          "estimated_prompt_tokens": 3435,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "b43a7c20-fb8f-4167-bcb5-dd9c90389f4f",
          "estimated_prompt_tokens": 4570,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "4f460410-b352-47f5-8eff-f3e8af0088d2",
          "estimated_prompt_tokens": 5148,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "3ba70cf7-5fd6-46f3-ab43-dddfe082cd7a",
          "estimated_prompt_tokens": 5775,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "781f71f8-de4f-474d-9a33-ab7bb264a600",
          "estimated_prompt_tokens": 6640,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-17
```json
{
  "first_observed_boundary": "Document Selection",
  "evidence": "Before retrieval, legacy grammar converts a question asking who local-government agency heads are into company/name records and an organization scope containing the trailing question text. Twenty candidates are retrieved, then ownership filtering rejects them (explicit_scope_unproven), leaving zero contexts. The earliest observed defect is malformed planning/scope, not an empty search or proven missing title extraction.",
  "query": "ตามระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐ 'หัวหน้าหน่วยงานของรัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง?",
  "rejection_reason": null,
  "context_count": 0,
  "acceptance": null,
  "metrics": {
    "faithfulness": {
      "score": null,
      "status": "not_evaluable",
      "error": null,
      "reason": "missing_retrieval_context"
    },
    "answer_relevancy": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": null,
      "status": "not_evaluable",
      "error": null,
      "reason": "missing_retrieval_context"
    },
    "context_recall": {
      "score": null,
      "status": "not_evaluable",
      "error": null,
      "reason": "missing_retrieval_context"
    }
  },
  "raw_generation_summary": null,
  "dropped_claims": [],
  "full_trace_pointer": "raw[id=REAL-17].generation_trace",
  "reviewer": null,
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "1c5ffff7-cc13-4901-9e6f-34ab7cf60ede",
      "fade9ddd-34a7-4f7c-9faa-556581616786",
      "f7ba5e22-23ed-49a2-be89-b10a3cda2cdc",
      "356a827c-12bb-4beb-8f2a-11a4fdcfbad7",
      "6c1ff400-b68a-49e7-8c0d-ceb67aaac066",
      "0cd87fdf-3ed7-427e-9b24-2343d3ea0500",
      "74831358-074a-4372-b6df-62928cc058ed",
      "01c63f1a-6c8c-43c9-afa4-17bcec6f7a6b",
      "690500f7-a70c-4aed-906f-6c5722b190e2",
      "63507f32-d527-43ab-b7d2-6bc9c615a673",
      "5d749903-ebae-43de-ab84-277eb35ff3bf",
      "d874dc95-888b-48d5-a7b7-b14bc639317e",
      "962e69e0-9ff7-43b0-b6ca-c44d58f26ad1",
      "f0e3340c-5cab-41dc-826b-354d92b724bb",
      "931d7c0a-9d0a-4a22-955a-7a24ad21a8cb",
      "a36ed573-99e2-4bd8-92b8-6ec3f49ba5e2",
      "ec105891-7c81-4bf2-b90e-4437d4fcbd97",
      "f7e7c210-bfed-4be3-b9e7-5df5c09236b4",
      "fc0a4660-ee28-43f2-8439-a15c75b00357",
      "e97b88c2-1ea3-4963-9adf-cfecdca776d0"
    ],
    "postselection_metadata": [],
    "missing_required_slot_ids": [],
    "per_slot_selected_parent_ids": {},
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [],
      "selected_count": 0,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "explicit_scope_unproven": 20
  },
  "required_fields": [
    {
      "key": "name",
      "description": "ชื่อหรือรายการที่เป็นเจ้าของข้อมูล",
      "required": true,
      "value_type": "string"
    },
    {
      "key": "company",
      "description": "ชื่อบริษัทหรือองค์กร",
      "required": true,
      "value_type": "string"
    }
  ]
}
```

### REAL-18
```json
{
  "first_observed_boundary": "Inconclusive / Unknown",
  "evidence": "Reference/source conflict is proven: the frozen reference says publication and effectiveness are both 23 August 2560, whereas selected clause 2 explicitly says effective the day after publication. The visible answer preserves the source's next-day rule and publication date. Ragas faithfulness is 1.0 but context recall is 0.5. This non-pass must not motivate teaching the generator the reference's same-day assertion. Preserve the frozen result and send a reference-correction proposal through a separately versioned dataset audit; do not silently regrade. Eight repeated answer bullets remain a presentation defect. No earlier product failure explaining the reference mismatch is established.",
  "query": "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐ ประกาศในราชกิจจานุเบกษาเมื่อวันที่เท่าใด และมีผลใช้บังคับเมื่อใด?",
  "rejection_reason": null,
  "context_count": 5,
  "acceptance": {
    "grounded": true,
    "citation_valid": true,
    "query_satisfied": true,
    "scope_covered": true,
    "answer_coherent": true,
    "source_quality": "acceptable",
    "status": "pass",
    "failure_reason": null,
    "source_quality_score": 0.0,
    "source_quality_reasons": [],
    "presentation_status": "valid",
    "response_bounds_satisfied": true
  },
  "metrics": {
    "faithfulness": {
      "score": 1.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "answer_relevancy": {
      "score": 0.9458819765746972,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": 0.9999999999,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_recall": {
      "score": 0.5,
      "status": "completed",
      "error": null,
      "reason": null
    }
  },
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐ ประกาศในราชกิจจานุเบกษาเมื่อวันที่ ๒๓ สิงหาคม ๒๕๖๐ และมีผลใช้บังคับตั้งแต่วันถัดจากวันประกาศในราชกิจจานุเบกษาเป็นต้นไป",
          "entities": [
            "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐",
            "ราชกิจจานุเบกษา",
            "๒๓ สิงหาคม ๒๕๖๐"
          ],
          "span_count": 8,
          "first_spans": [
            "s1.b4",
            "s1.b19",
            "s2.b6",
            "s3.b20",
            "s4.b11",
            "s5.b10",
            "s1.b19",
            "s1.b20"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐ ประกาศในราชกิจจานุเบกษาเมื่อวันที่ ๒๓ สิงหาคม ๒๕๖๐ และมีผลใช้บังคับตั้งแต่วันถัดจากวันประกาศในราชกิจจานุเบกษาเป็นต้นไป",
          "entities": [
            "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐",
            "ราชกิจจานุเบกษา",
            "๒๓ สิงหาคม ๒๕๖๐"
          ],
          "span_count": 4,
          "first_spans": [
            "s2.b6",
            "s2.b13",
            "s1.b19",
            "s1.b20"
          ],
          "evidence_indices": null
        },
        {
          "index": 3,
          "text_excerpt": "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐ ประกาศในราชกิจจานุเบกษาเมื่อวันที่ ๒๓ สิงหาคม ๒๕๖๐ และมีผลใช้บังคับตั้งแต่วันถัดจากวันประกาศในราชกิจจานุเบกษาเป็นต้นไป",
          "entities": [
            "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐",
            "ราชกิจจานุเบกษา",
            "๒๓ สิงหาคม ๒๕๖๐"
          ],
          "span_count": 4,
          "first_spans": [
            "s3.b20",
            "s3.b19",
            "s1.b19",
            "s1.b20"
          ],
          "evidence_indices": null
        },
        {
          "index": 4,
          "text_excerpt": "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐ ประกาศในราชกิจจานุเบกษาเมื่อวันที่ ๒๓ สิงหาคม ๒๕๖๐ และมีผลใช้บังคับตั้งแต่วันถัดจากวันประกาศในราชกิจจานุเบกษาเป็นต้นไป",
          "entities": [
            "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐",
            "ราชกิจจานุเบกษา",
            "๒๓ สิงหาคม ๒๕๖๐"
          ],
          "span_count": 4,
          "first_spans": [
            "s4.b11",
            "s4.b10",
            "s1.b19",
            "s1.b20"
          ],
          "evidence_indices": null
        },
        {
          "index": 5,
          "text_excerpt": "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐ ประกาศในราชกิจจานุเบกษาเมื่อวันที่ ๒๓ สิงหาคม ๒๕๖๐ และมีผลใช้บังคับตั้งแต่วันถัดจากวันประกาศในราชกิจจานุเบกษาเป็นต้นไป",
          "entities": [
            "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐",
            "ราชกิจจานุเบกษา",
            "๒๓ สิงหาคม ๒๕๖๐"
          ],
          "span_count": 4,
          "first_spans": [
            "s5.b11",
            "s5.b10",
            "s1.b19",
            "s1.b20"
          ],
          "evidence_indices": null
        },
        {
          "index": 6,
          "text_excerpt": "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐ ประกาศในราชกิจจานุเบกษาเมื่อวันที่ ๒๓ สิงหาคม ๒๕๖๐ และมีผลใช้บังคับตั้งแต่วันถัดจากวันประกาศในราชกิจจานุเบกษาเป็นต้นไป",
          "entities": [
            "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐",
            "ราชกิจจานุเบกษา",
            "๒๓ สิงหาคม ๒๕๖๐"
          ],
          "span_count": 5,
          "first_spans": [
            "s1.b4",
            "s2.b6",
            "s3.b20",
            "s4.b11",
            "s5.b11"
          ],
          "evidence_indices": null
        },
        {
          "index": 7,
          "text_excerpt": "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐ ประกาศในราชกิจจานุเบกษาเมื่อวันที่ ๒๓ สิงหาคม ๒๕๖๐ และมีผลใช้บังคับตั้งแต่วันถัดจากวันประกาศในราชกิจจานุเบกษาเป็นต้นไป",
          "entities": [
            "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐",
            "ราชกิจจานุเบกษา",
            "๒๓ สิงหาคม ๒๕๖๐"
          ],
          "span_count": 5,
          "first_spans": [
            "s1.b4",
            "s2.b6",
            "s3.b20",
            "s4.b11",
            "s5.b11"
          ],
          "evidence_indices": null
        },
        {
          "index": 8,
          "text_excerpt": "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐ ประกาศในราชกิจจานุเบกษาเมื่อวันที่ ๒๓ สิงหาคม ๒๕๖๐ และมีผลใช้บังคับตั้งแต่วันถัดจากวันประกาศในราชกิจจานุเบกษาเป็นต้นไป",
          "entities": [
            "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐",
            "ราชกิจจานุเบกษา",
            "๒๓ สิงหาคม ๒๕๖๐"
          ],
          "span_count": 5,
          "first_spans": [
            "s1.b4",
            "s2.b6",
            "s3.b20",
            "s4.b11",
            "s5.b11"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [],
  "full_trace_pointer": "raw[id=REAL-18].generation_trace",
  "reviewer": {
    "supported": [
      true,
      true,
      true,
      true,
      true,
      true,
      true,
      true
    ],
    "query_satisfied": null,
    "scope_complete": null,
    "status": null,
    "entities_complete": [
      true,
      true,
      true,
      true,
      true,
      true,
      true,
      true
    ],
    "items_supported": null,
    "field_support": null
  },
  "derived_finalizer": {
    "query_satisfied": true,
    "scope_complete": true,
    "status": "answered",
    "authority": "surviving_claims_and_required_fields"
  },
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "962e69e0-9ff7-43b0-b6ca-c44d58f26ad1",
      "e4ce2d78-6f67-4564-929d-adebe269f74b",
      "cc14660a-8899-4e69-8568-a76de1498812",
      "5520ac99-3d00-44fa-a2fa-08fdbceef154",
      "99c722e0-43d0-4fc4-ace9-89d32b624ebb",
      "35eaa98f-4f26-4e6a-8abe-9e03b8075056",
      "194c9d4b-cd77-43c2-bd69-6809b3711a87",
      "515d41ee-ff5d-4a66-86cf-e1bb45047120",
      "b57bb724-7a12-4eb7-acbc-f5ab27f2584a",
      "3d3c3ad0-513c-4c8c-8e87-b7f850269aae",
      "63b11a2f-232f-4288-9b51-2af029115725",
      "768e93e4-a643-402c-8aaa-146965c987f0",
      "5c5167e1-22bf-4b12-8383-617410ef6f3a",
      "a121d708-68d3-4c78-9af2-d9ca461ea5ea",
      "13f59c08-9cdb-42d4-8bff-24ab0f8f16e6",
      "74831358-074a-4372-b6df-62928cc058ed",
      "5d749903-ebae-43de-ab84-277eb35ff3bf",
      "7a4b5ca4-5a0e-4010-92d5-5195f1fe8cc8",
      "ec105891-7c81-4bf2-b90e-4437d4fcbd97",
      "2a73702c-3f51-4375-8a1c-8f6715fac40e"
    ],
    "postselection_metadata": [
      {
        "id": "e4ce2d78-6f67-4564-929d-adebe269f74b",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 1,
        "page_end": 1,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.653290965153423,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.653290965153423,
        "reranker_score": 0.9998663663864136,
        "retrieval_source": "dense"
      },
      {
        "id": "962e69e0-9ff7-43b0-b6ca-c44d58f26ad1",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 70,
        "page_end": 72,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.741507865741618,
        "best_lexical_score": 0.55303031206131,
        "best_hybrid_score": 0.67554072195351,
        "reranker_score": 0.8541836738586426,
        "retrieval_source": "hybrid"
      },
      {
        "id": "768e93e4-a643-402c-8aaa-146965c987f0",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 5,
        "page_end": 6,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.567840712304137,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.567840712304137,
        "reranker_score": 0.8308507204055786,
        "retrieval_source": "dense"
      },
      {
        "id": "5d749903-ebae-43de-ab84-277eb35ff3bf",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 27,
        "page_end": 28,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.546286068303299,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.546286068303299,
        "reranker_score": 0.7689966559410095,
        "retrieval_source": "dense"
      },
      {
        "id": "99c722e0-43d0-4fc4-ace9-89d32b624ebb",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 29,
        "page_end": 30,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.594915187055778,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.594915187055778,
        "reranker_score": 0.31781652569770813,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-6294a6c457d2fad1",
      "slot-446c1c28e0146152"
    ],
    "per_slot_selected_parent_ids": {
      "slot-6294a6c457d2fad1": [],
      "slot-446c1c28e0146152": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "e4ce2d78-6f67-4564-929d-adebe269f74b",
          "estimated_prompt_tokens": 3981,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "962e69e0-9ff7-43b0-b6ca-c44d58f26ad1",
          "estimated_prompt_tokens": 5356,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "768e93e4-a643-402c-8aaa-146965c987f0",
          "estimated_prompt_tokens": 6504,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "5d749903-ebae-43de-ab84-277eb35ff3bf",
          "estimated_prompt_tokens": 7913,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "99c722e0-43d0-4fc4-ace9-89d32b624ebb",
          "estimated_prompt_tokens": 9138,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-19
```json
{
  "first_observed_boundary": "Inconclusive / Unknown",
  "evidence": "The question requests the definition of capital relationships between bidders, but selected text and the delivered answer emphasize disqualification and document-submission procedure. The reference's cross-bidder/cross-shareholding definition is not established by those procedural excerpts; sharing the words partner or major shareholder is not sufficient. Context recall is 0.0 despite faithfulness 1.0. The captured selected evidence establishes the topic mismatch, but omitted-candidate texts are insufficient to decide retrieval versus ranking/context selection as the first cause.",
  "query": "ตามระเบียบฯ กรณีใดที่ถือว่าผู้ยื่นข้อเสนอมีความสัมพันธ์กันในเชิงทุน?",
  "rejection_reason": null,
  "context_count": 5,
  "acceptance": {
    "grounded": true,
    "citation_valid": true,
    "query_satisfied": true,
    "scope_covered": false,
    "answer_coherent": true,
    "source_quality": "acceptable",
    "status": "degraded",
    "failure_reason": "lean_scope_incomplete",
    "source_quality_score": 0.0,
    "source_quality_reasons": [],
    "presentation_status": "valid",
    "response_bounds_satisfied": true
  },
  "metrics": {
    "faithfulness": {
      "score": 1.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "answer_relevancy": {
      "score": 0.6718350250778761,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_recall": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    }
  },
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "กรณีที่มีผู้ยื่นข้อเสนอเป็นผู้มีผลประโยชน์ร่วมกัน ให้ตัดรายชื่อผู้ยื่นข้อเสนอดังกล่าวทุกรายออกจากการเป็นผู้ยื่นข้อเสนอในครั้งนั้น",
          "entities": [
            "ผู้มีผลประโยชน์ร่วมกัน"
          ],
          "span_count": 1,
          "first_spans": [
            "s2.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "กรณีผู้ยื่นข้อเสนอเป็นนิติบุคคล ให้ยื่นสำเนาหนังสือรับรองการจดทะเบียนนิติบุคคล บัญชีรายชื่อหุ้นส่วนผู้จัดการ ผู้มีอำนาจควบคุม (ถ้ามี)",
          "entities": [
            "นิติบุคคล",
            "หุ้นส่วนผู้จัดการ",
            "ผู้มีอำนาจควบคุม"
          ],
          "span_count": 2,
          "first_spans": [
            "s2.b5",
            "s2.b6"
          ],
          "evidence_indices": null
        },
        {
          "index": 3,
          "text_excerpt": "กรณีผู้ยื่นข้อเสนอเป็นบริษัทจำกัดหรือบริษัทมหาชนจำกัด ให้ยื่นสำเนาหนังสือรับรองการจดทะเบียนนิติบุคคล หนังสือบริคณห์สนธิ บัญชีรายชื่อกรรมการผู้จัดการ ผู้มีอำนาจควบคุม (ถ้ามี) และบัญชีรายชื่อ ผู้ถือหุ้นรายใหญ่ (ถ้ามี)",
          "entities": [
            "บริษัทจำกัด",
            "บริษัทมหาชนจำกัด",
            "กรรมการผู้จัดการ",
            "ผู้ถือหุ้นรายใหญ่"
          ],
          "span_count": 2,
          "first_spans": [
            "s2.b11",
            "s2.b12"
          ],
          "evidence_indices": null
        },
        {
          "index": 4,
          "text_excerpt": "กรณีผู้ยื่นข้อเสนอเป็นบุคคลธรรมดาหรือคณะบุคคลที่มิใช่นิติบุคคล ให้ยื่นสำเนาบัตรประจำตัวประชาชนของผู้นั้น สําเนาข้อตกลงที่แสดงถึงการเข้าเป็นหุ้นส่วน (ถ้ามี)",
          "entities": [
            "บุคคลธรรมดา",
            "คณะบุคคล"
          ],
          "span_count": 2,
          "first_spans": [
            "s2.b13",
            "s2.b14"
          ],
          "evidence_indices": null
        },
        {
          "index": 5,
          "text_excerpt": "กรณีผู้ยื่นข้อเสนอเป็นผู้ยื่นข้อเสนอร่วมกันในฐานะเป็นผู้ร่วมค้า ให้ยื่นสำเนาสัญญาของการเข้าร่วมค้า",
          "entities": [
            "ผู้ร่วมค้า"
          ],
          "span_count": 2,
          "first_spans": [
            "s2.b15",
            "s2.b16"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "unsupported_entity",
      "claim_excerpt": "กรณีผู้ยื่นข้อเสนอเป็นบริษัทจำกัดหรือบริษัทมหาชนจำกัด ให้ยื่นสำเนาหนังสือรับรองการจดทะเบียนนิติบุคคล หนังสือบริคณห์สนธิ บัญชีรายชื่อกรรมการผู้จัดการ ผู้มีอำนาจควบคุม (ถ้ามี) และบัญชีรายชื่อ ผู้ถือหุ้นรายใหญ่ (ถ้ามี)",
      "claim_sha256": "828ee1fb560b53ed22d814537fc29e853ca81989551a1682fd8705b0279e3030"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-19].generation_trace",
  "reviewer": {
    "supported": [
      true,
      true,
      true,
      true
    ],
    "query_satisfied": null,
    "scope_complete": null,
    "status": null,
    "entities_complete": [
      true,
      true,
      true,
      true
    ],
    "items_supported": null,
    "field_support": null
  },
  "derived_finalizer": {
    "query_satisfied": true,
    "scope_complete": true,
    "status": "answered",
    "authority": "surviving_claims_and_required_fields"
  },
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "2685474f-d676-43f0-ad04-e80fc2bbcfd1",
      "2e689754-aaa2-4d2b-92d3-1aa044890827",
      "33277c1b-bffb-4e02-85a7-1a4b2d4145ed",
      "f8e11f1c-febf-4c5a-92e6-f5869e56cdea",
      "95ed8dfa-7fc3-47da-98e8-34e09eaa8abc",
      "1781903a-572c-4b33-a15e-164dc88b3c43",
      "933d4176-778e-42b2-a498-f88b216474b7",
      "e8d59797-f25e-4e08-9031-1f86b83175e0",
      "f694d08f-ebd0-46ea-ac75-d91c76779503",
      "12cc7f10-48de-4b10-939a-9d705d28177b",
      "0bc39248-1a35-49a2-b68e-79d6937dfd24",
      "ce443989-8793-42b2-94fb-a81baf532de7",
      "38061737-f0e6-4615-b15c-78cdf490ea95",
      "8d7d4141-6a86-49ec-a43d-22542bedf4c4",
      "3d3c3ad0-513c-4c8c-8e87-b7f850269aae",
      "3f437586-e434-4838-8154-45f778d15af6",
      "5e23d726-b10f-4e7b-b482-7d33588aac37",
      "01c63f1a-6c8c-43c9-afa4-17bcec6f7a6b",
      "bcf263ed-c9d3-4633-b65a-183d044a49c4",
      "0bd963b1-76c8-4619-a423-e72dc10d5f1e"
    ],
    "postselection_metadata": [
      {
        "id": "38061737-f0e6-4615-b15c-78cdf490ea95",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 63,
        "page_end": 64,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.639454901218414,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.639454901218414,
        "reranker_score": 0.3118664622306824,
        "retrieval_source": "dense"
      },
      {
        "id": "2e689754-aaa2-4d2b-92d3-1aa044890827",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 6,
        "page_end": 7,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.702211057876227,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.702211057876227,
        "reranker_score": 0.2284443974494934,
        "retrieval_source": "dense"
      },
      {
        "id": "f8e11f1c-febf-4c5a-92e6-f5869e56cdea",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 19,
        "page_end": 19,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.689677215853074,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.689677215853074,
        "reranker_score": 0.1649187058210373,
        "retrieval_source": "dense"
      },
      {
        "id": "8d7d4141-6a86-49ec-a43d-22542bedf4c4",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 24,
        "page_end": 24,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.638036771054657,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.638036771054657,
        "reranker_score": 0.10552587360143661,
        "retrieval_source": "dense"
      },
      {
        "id": "ce443989-8793-42b2-94fb-a81baf532de7",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 19,
        "page_end": 20,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.64521543057057,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.64521543057057,
        "reranker_score": 0.08008876442909241,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-3f6ea7758d3880ea"
    ],
    "per_slot_selected_parent_ids": {
      "slot-3f6ea7758d3880ea": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "38061737-f0e6-4615-b15c-78cdf490ea95",
          "estimated_prompt_tokens": 3547,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "2e689754-aaa2-4d2b-92d3-1aa044890827",
          "estimated_prompt_tokens": 4618,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "f8e11f1c-febf-4c5a-92e6-f5869e56cdea",
          "estimated_prompt_tokens": 5398,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "8d7d4141-6a86-49ec-a43d-22542bedf4c4",
          "estimated_prompt_tokens": 6298,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "ce443989-8793-42b2-94fb-a81baf532de7",
          "estimated_prompt_tokens": 7370,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-20
```json
{
  "first_observed_boundary": "Generation / Citation",
  "evidence": "Captured generation emits four claims with span-list lengths 64, 4, 64, 4 (65 unique spans), exceeding the current 64-reference evidence contract. lean_final_error records stage=generation/code=lean_evidence_limit; no reviewer ran. Delivery becomes CLARIFICATION, an operational capacity disposition rather than the requested safe abstention.",
  "query": "ตามระเบียบจัดซื้อจัดจ้างภาครัฐ พ.ศ. ๒๕๖๐ หน่วยงานของรัฐสามารถใช้วิธีการจับสลากเพื่อตัดสินผู้ชนะการประกวดราคาจ้างก่อสร้างสะพานมูลค่า 500 ล้านบาทได้หรือไม่?",
  "rejection_reason": "lean_evidence_limit",
  "context_count": 5,
  "acceptance": null,
  "metrics": {},
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "ระเบียบจัดซื้อจัดจ้างภาครัฐ พ.ศ. ๒๕๖๐ ไม่ได้ระบุวิธีการจับสลากเป็นวิธีการตัดสินผู้ชนะการประกวดราคา",
          "entities": [],
          "span_count": 64,
          "first_spans": [
            "s1.b1",
            "s1.b2",
            "s1.b3",
            "s1.b4",
            "s1.b5",
            "s1.b6",
            "s1.b7",
            "s1.b8",
            "s1.b9",
            "s1.b10",
            "s1.b11",
            "s1.b12"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "ระเบียบกำหนดวิธีการซื้อหรือจ้างด้วยวิธีสอบราคาและวิธีตลาดอิเล็กทรอนิกส์สำหรับงานก่อสร้างที่มีวงเงินเกิน ๕๐๐,๐๐๐ บาท",
          "entities": [],
          "span_count": 4,
          "first_spans": [
            "s4.b2",
            "s4.b3",
            "s4.b7",
            "s5.b2"
          ],
          "evidence_indices": null
        },
        {
          "index": 3,
          "text_excerpt": "ระเบียบไม่ได้ระบุวิธีการจับสลากเป็นวิธีการซื้อหรือจ้าง",
          "entities": [],
          "span_count": 64,
          "first_spans": [
            "s1.b1",
            "s1.b2",
            "s1.b3",
            "s1.b4",
            "s1.b5",
            "s1.b6",
            "s1.b7",
            "s1.b8",
            "s1.b9",
            "s1.b10",
            "s1.b11",
            "s1.b12"
          ],
          "evidence_indices": null
        },
        {
          "index": 4,
          "text_excerpt": "ระเบียบจัดซื้อจัดจ้างภาครัฐ พ.ศ. ๒๕๖๐ กำหนดวิธีการซื้อหรือจ้างด้วยวิธีสอบราคาและวิธีตลาดอิเล็กทรอนิกส์",
          "entities": [],
          "span_count": 4,
          "first_spans": [
            "s4.b2",
            "s4.b3",
            "s4.b7",
            "s5.b2"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [],
  "full_trace_pointer": "raw[id=REAL-20].generation_trace",
  "reviewer": null,
  "derived_finalizer": null,
  "final_error": {
    "stage": "generation",
    "category": "verification",
    "code": "lean_evidence_limit"
  },
  "error_code": "lean_evidence_limit",
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "c2c924f0-5cac-4a48-954e-12331dfbd419",
      "4923f252-7bad-4616-9438-d7d3366d3130",
      "cc14660a-8899-4e69-8568-a76de1498812",
      "4976cf9a-6739-4d6f-b5a0-6d44db7443ba",
      "fc0a4660-ee28-43f2-8439-a15c75b00357",
      "8845dfec-dc36-4977-bb12-899ff57e8e04",
      "0bd963b1-76c8-4619-a423-e72dc10d5f1e",
      "b57bb724-7a12-4eb7-acbc-f5ab27f2584a",
      "5e23d726-b10f-4e7b-b482-7d33588aac37",
      "081ffc97-5c5f-4917-a39e-f5e2ca17d18b",
      "5c5167e1-22bf-4b12-8383-617410ef6f3a",
      "d874dc95-888b-48d5-a7b7-b14bc639317e",
      "13f59c08-9cdb-42d4-8bff-24ab0f8f16e6",
      "2ef43fce-5249-44a7-b4b6-2a9a450ebf5f",
      "e97b88c2-1ea3-4963-9adf-cfecdca776d0",
      "87a510bc-8ed4-41f0-8f83-4800b45a3748",
      "e8d59797-f25e-4e08-9031-1f86b83175e0",
      "35eaa98f-4f26-4e6a-8abe-9e03b8075056",
      "52e70e9b-cdc3-44e8-9982-45436f2e9f70",
      "5d749903-ebae-43de-ab84-277eb35ff3bf"
    ],
    "postselection_metadata": [
      {
        "id": "5c5167e1-22bf-4b12-8383-617410ef6f3a",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 21,
        "page_end": 22,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.570880898342244,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.570880898342244,
        "reranker_score": 0.09796204417943954,
        "retrieval_source": "dense"
      },
      {
        "id": "d874dc95-888b-48d5-a7b7-b14bc639317e",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 49,
        "page_end": 50,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.566186290893488,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.566186290893488,
        "reranker_score": 0.07960086315870285,
        "retrieval_source": "dense"
      },
      {
        "id": "4923f252-7bad-4616-9438-d7d3366d3130",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 20,
        "page_end": 21,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.591836004232767,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.591836004232767,
        "reranker_score": 0.039232287555933,
        "retrieval_source": "dense"
      },
      {
        "id": "2ef43fce-5249-44a7-b4b6-2a9a450ebf5f",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 12,
        "page_end": 12,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.553905195463327,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.553905195463327,
        "reranker_score": 0.03237589821219444,
        "retrieval_source": "dense"
      },
      {
        "id": "13f59c08-9cdb-42d4-8bff-24ab0f8f16e6",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 16,
        "page_end": 16,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.566028390290054,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.566028390290054,
        "reranker_score": 0.027827763929963112,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-7ca8eddef69716bd"
    ],
    "per_slot_selected_parent_ids": {
      "slot-7ca8eddef69716bd": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "5c5167e1-22bf-4b12-8383-617410ef6f3a",
          "estimated_prompt_tokens": 3735,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "d874dc95-888b-48d5-a7b7-b14bc639317e",
          "estimated_prompt_tokens": 5093,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "4923f252-7bad-4616-9438-d7d3366d3130",
          "estimated_prompt_tokens": 5991,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "2ef43fce-5249-44a7-b4b6-2a9a450ebf5f",
          "estimated_prompt_tokens": 6922,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "13f59c08-9cdb-42d4-8bff-24ab0f8f16e6",
          "estimated_prompt_tokens": 7733,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-21
```json
{
  "first_observed_boundary": "Generation / Citation",
  "evidence": "Generator claims name the company but provide empty entities catalogs. Reviewer supports seven of eight factual claims yet sets entities_complete=false for every claim, so finalization retains none. This is a generation entity-catalog completeness failure followed by reviewer enforcement; supported=true does not alone prove a complete valid claim.",
  "query": "ปตท. ลงทุนในธุรกิจการค้าระหว่างประเทศเพื่อดำเนินธุรกรรมใด และมุ่งแสวงหาโอกาสทางการค้าจากผลิตภัณฑ์ใดบ้าง?",
  "rejection_reason": "lean_claim_unsupported",
  "context_count": 5,
  "acceptance": null,
  "metrics": {
    "faithfulness": {
      "score": 0.5,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "answer_relevancy": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": 0.6388888888675925,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_recall": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    }
  },
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "ปตท. ลงทุนในธุรกิจการค้าระหว่างประเทศเพื่อทำธุรกรรมการค้าสากลเต็มรูปแบบ",
          "entities": [],
          "span_count": 1,
          "first_spans": [
            "s1.b8"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "ปตท. มุ่งแสวงหาโอกาสทางการค้าจากการจัดหาวัตถุดิบและผลิตภัณฑ์ในราคาที่แข่งขันได้",
          "entities": [],
          "span_count": 1,
          "first_spans": [
            "s1.b8"
          ],
          "evidence_indices": null
        },
        {
          "index": 3,
          "text_excerpt": "ปตท. มุ่งแสวงหาโอกาสทางการค้าเพื่อสร้างมูลค่าเพิ่มจากการค้าระหว่างประเทศให้กับกลุ่ม ปตท.",
          "entities": [],
          "span_count": 1,
          "first_spans": [
            "s1.b8"
          ],
          "evidence_indices": null
        },
        {
          "index": 4,
          "text_excerpt": "ธุรกรรมการค้าครอบคลุมการค้าน้ำมันดิบ",
          "entities": [],
          "span_count": 1,
          "first_spans": [
            "s2.b3"
          ],
          "evidence_indices": null
        },
        {
          "index": 5,
          "text_excerpt": "ธุรกรรมการค้าครอบคลุมการค้าน้ำมันก๊าซธรรมชาติเหลว (LNG)",
          "entities": [],
          "span_count": 1,
          "first_spans": [
            "s2.b3"
          ],
          "evidence_indices": null
        },
        {
          "index": 6,
          "text_excerpt": "ธุรกรรมการค้าครอบคลุมผลิตภัณฑ์ปิโตรเลียม",
          "entities": [],
          "span_count": 1,
          "first_spans": [
            "s2.b3"
          ],
          "evidence_indices": null
        },
        {
          "index": 7,
          "text_excerpt": "ธุรกรรมการค้าครอบคลุมผลิตภัณฑ์ปิโตรเคมี",
          "entities": [],
          "span_count": 1,
          "first_spans": [
            "s2.b3"
          ],
          "evidence_indices": null
        },
        {
          "index": 8,
          "text_excerpt": "ธุรกรรมการค้าครอบคลุมการค้าน้ำมันดิบ",
          "entities": [],
          "span_count": 1,
          "first_spans": [
            "s4.b1"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "claim_unsupported",
      "claim_excerpt": "ปตท. ลงทุนในธุรกิจการค้าระหว่างประเทศเพื่อทำธุรกรรมการค้าสากลเต็มรูปแบบ",
      "claim_sha256": "3c85afddd1e1e68713c4f096e39ddddbc2eb8dc751f7cf9f2c80f8453a3f6393"
    },
    {
      "index": 2,
      "reason": "claim_unsupported",
      "claim_excerpt": "ปตท. มุ่งแสวงหาโอกาสทางการค้าจากการจัดหาวัตถุดิบและผลิตภัณฑ์ในราคาที่แข่งขันได้",
      "claim_sha256": "6f4129a9a9fdd4caf5d2b65a6af36b63b83bf2f7924894551d6cbb6361be696e"
    },
    {
      "index": 3,
      "reason": "claim_unsupported",
      "claim_excerpt": "ปตท. มุ่งแสวงหาโอกาสทางการค้าเพื่อสร้างมูลค่าเพิ่มจากการค้าระหว่างประเทศให้กับกลุ่ม ปตท.",
      "claim_sha256": "1eb4d4ae031a64106bf0ce59ddcb55c08879fc5bb511af7fb6f8c25104be5881"
    },
    {
      "index": 4,
      "reason": "claim_unsupported",
      "claim_excerpt": "ธุรกรรมการค้าครอบคลุมการค้าน้ำมันดิบ",
      "claim_sha256": "d9dbd9359e64e08d2615d63fa7b0d6cc8c541a1c4f49270e295c8be865739af4"
    },
    {
      "index": 5,
      "reason": "claim_unsupported",
      "claim_excerpt": "ธุรกรรมการค้าครอบคลุมการค้าน้ำมันก๊าซธรรมชาติเหลว (LNG)",
      "claim_sha256": "8a48f5ff4adc7ae8fff75a92f80c7bea44296efae506b60ad9a4c316c228504b"
    },
    {
      "index": 6,
      "reason": "claim_unsupported",
      "claim_excerpt": "ธุรกรรมการค้าครอบคลุมผลิตภัณฑ์ปิโตรเลียม",
      "claim_sha256": "bc554e8b1a7d24ae3304ad9d6a5d7e2c26c32f0d5d676e9f4b2a29adc0cbf789"
    },
    {
      "index": 7,
      "reason": "claim_unsupported",
      "claim_excerpt": "ธุรกรรมการค้าครอบคลุมผลิตภัณฑ์ปิโตรเคมี",
      "claim_sha256": "322b5486a110058abdde42b9407f82e0bda9a3988a34ee477e3cd0f8ba20a6d7"
    },
    {
      "index": 8,
      "reason": "claim_unsupported",
      "claim_excerpt": "ธุรกรรมการค้าครอบคลุมการค้าน้ำมันดิบ",
      "claim_sha256": "d9dbd9359e64e08d2615d63fa7b0d6cc8c541a1c4f49270e295c8be865739af4"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-21].generation_trace",
  "reviewer": {
    "supported": [
      true,
      true,
      true,
      true,
      true,
      true,
      true,
      false
    ],
    "query_satisfied": null,
    "scope_complete": null,
    "status": null,
    "entities_complete": [
      false,
      false,
      false,
      false,
      false,
      false,
      false,
      false
    ],
    "items_supported": null,
    "field_support": null
  },
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "3d23593f-71ea-4852-997a-5611864651cd",
      "bdd49f97-8c8e-4003-8b0d-38c05e1160a5",
      "0f8a4240-3c4b-45ea-ad35-9e71374cf6f2",
      "03660969-dbea-4005-a5cc-a01aa795b131",
      "6bb470dd-eb92-4832-a9b5-5647c76c0452",
      "9f7d0388-1794-4e3e-91f7-07dde3e380ae",
      "1c0b634e-18f4-4d02-8099-4e3a2e845077",
      "90d402c0-0147-4d04-92ae-6bccec8419cc",
      "daca5fea-68f9-40f1-8205-842115b13649",
      "d37c5db4-be12-419b-b15c-17fad4557c9d",
      "afbab1e0-92ae-486d-82df-e870d62aaf49",
      "04bc3d03-df68-49c5-9d08-1703494178e5",
      "dedef88d-99fb-4a2f-b720-674e13b48687",
      "4b1c6325-659e-45be-82c3-5f8f191ecbf1",
      "f281ce57-5205-4ec3-8898-d5606af9badb",
      "1583a7d5-e51b-405f-92a4-bff687c51a36",
      "c288c63d-0aa5-4443-bfbd-e0fae188cc47",
      "5bd3ad77-823b-432d-a5eb-cc116bbe4f05",
      "14632d15-64e4-4c80-be5f-f0a322e3ec5f",
      "271a9821-8b6a-4d6d-8cda-8d56352c1478"
    ],
    "postselection_metadata": [
      {
        "id": "0f8a4240-3c4b-45ea-ad35-9e71374cf6f2",
        "document_id": "a222ec2f-8813-4183-ac97-8ffbf46ba56d",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "ingestion_run_id": "0fe6a4e2-8614-4ff7-8207-8db29cd8417d",
        "page_start": 2,
        "page_end": 3,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.75567673045217,
        "best_lexical_score": 0.430000007152557,
        "best_hybrid_score": 0.655517120823782,
        "reranker_score": 0.999509334564209,
        "retrieval_source": "hybrid"
      },
      {
        "id": "4b1c6325-659e-45be-82c3-5f8f191ecbf1",
        "document_id": "a222ec2f-8813-4183-ac97-8ffbf46ba56d",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "ingestion_run_id": "0fe6a4e2-8614-4ff7-8207-8db29cd8417d",
        "page_start": 28,
        "page_end": 28,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.596663761536627,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.596663761536627,
        "reranker_score": 0.9639002680778503,
        "retrieval_source": "dense"
      },
      {
        "id": "9f7d0388-1794-4e3e-91f7-07dde3e380ae",
        "document_id": "a222ec2f-8813-4183-ac97-8ffbf46ba56d",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "ingestion_run_id": "0fe6a4e2-8614-4ff7-8207-8db29cd8417d",
        "page_start": 27,
        "page_end": 27,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.640901310336434,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.640901310336434,
        "reranker_score": 0.9536438584327698,
        "retrieval_source": "dense"
      },
      {
        "id": "bdd49f97-8c8e-4003-8b0d-38c05e1160a5",
        "document_id": "a222ec2f-8813-4183-ac97-8ffbf46ba56d",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "ingestion_run_id": "0fe6a4e2-8614-4ff7-8207-8db29cd8417d",
        "page_start": 26,
        "page_end": 27,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.663893143666608,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.663893143666608,
        "reranker_score": 0.8587446212768555,
        "retrieval_source": "dense"
      },
      {
        "id": "03660969-dbea-4005-a5cc-a01aa795b131",
        "document_id": "a222ec2f-8813-4183-ac97-8ffbf46ba56d",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "ingestion_run_id": "0fe6a4e2-8614-4ff7-8207-8db29cd8417d",
        "page_start": 3,
        "page_end": 3,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.649409356818911,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.649409356818911,
        "reranker_score": 0.5598328113555908,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-1bf391bb8a7bb709"
    ],
    "per_slot_selected_parent_ids": {
      "slot-1bf391bb8a7bb709": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "0f8a4240-3c4b-45ea-ad35-9e71374cf6f2",
          "estimated_prompt_tokens": 3810,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "4b1c6325-659e-45be-82c3-5f8f191ecbf1",
          "estimated_prompt_tokens": 4577,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "9f7d0388-1794-4e3e-91f7-07dde3e380ae",
          "estimated_prompt_tokens": 5348,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "bdd49f97-8c8e-4003-8b0d-38c05e1160a5",
          "estimated_prompt_tokens": 6111,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "03660969-dbea-4005-a5cc-a01aa795b131",
          "estimated_prompt_tokens": 6788,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-23
```json
{
  "first_observed_boundary": "Deterministic Verifier",
  "evidence": "Deterministic rejection recorded: lean_unsupported_number",
  "query": "ธุรกิจปลายน้ำที่ ปตท. ลงทุนผ่านบริษัทในกลุ่มครอบคลุมกลุ่มธุรกิจหลักใดบ้าง?",
  "rejection_reason": "lean_unsupported_number",
  "context_count": 5,
  "acceptance": null,
  "metrics": {
    "faithfulness": {
      "score": 0.5,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "answer_relevancy": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": 0.3333333333,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_recall": {
      "score": 1.0,
      "status": "completed",
      "error": null,
      "reason": null
    }
  },
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "ธุรกิจปลายน้ำที่ ปตท. ลงทุนผ่านบริษัทในกลุ่มครอบคลุม 2 กลุ่มธุรกิจหลัก ได้แก่ ธุรกิจการค้าระหว่างประเทศ และธุรกิจปิโตรเคมีและการกลั่นและธุรกิจน้ำมันและการค้าปลีก",
          "entities": [
            "ธุรกิจการค้าระหว่างประเทศ",
            "ธุรกิจปิโตรเคมีและการกลั่น",
            "ธุรกิจน้ำมันและการค้าปลีก"
          ],
          "span_count": 1,
          "first_spans": [
            "s3.b12"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "ธุรกิจปลายน้ำที่ ปตท. ลงทุนผ่านบริษัทในกลุ่มครอบคลุม 2 กลุ่มธุรกิจหลัก ได้แก่ ธุรกิจการค้าระหว่างประเทศ และธุรกิจปิโตรเคมีและการกลั่นและธุรกิจน้ำมันและการค้าปลีก",
          "entities": [
            "ธุรกิจการค้าระหว่างประเทศ",
            "ธุรกิจปิโตรเคมีและการกลั่น",
            "ธุรกิจน้ำมันและการค้าปลีก"
          ],
          "span_count": 1,
          "first_spans": [
            "s3.b12"
          ],
          "evidence_indices": null
        },
        {
          "index": 3,
          "text_excerpt": "ธุรกิจปลายน้ำที่ ปตท. ลงทุนผ่านบริษัทในกลุ่มครอบคลุม 2 กลุ่มธุรกิจหลัก ได้แก่ ธุรกิจการค้าระหว่างประเทศ และธุรกิจปิโตรเคมีและการกลั่นและธุรกิจน้ำมันและการค้าปลีก",
          "entities": [
            "ธุรกิจการค้าระหว่างประเทศ",
            "ธุรกิจปิโตรเคมีและการกลั่น",
            "ธุรกิจน้ำมันและการค้าปลีก"
          ],
          "span_count": 1,
          "first_spans": [
            "s3.b12"
          ],
          "evidence_indices": null
        },
        {
          "index": 4,
          "text_excerpt": "ธุรกิจปลายน้ำที่ ปตท. ลงทุนผ่านบริษัทในกลุ่มครอบคลุม 2 กลุ่มธุรกิจหลัก ได้แก่ ธุรกิจการค้าระหว่างประเทศ และธุรกิจปิโตรเคมีและการกลั่นและธุรกิจน้ำมันและการค้าปลีก",
          "entities": [
            "ธุรกิจการค้าระหว่างประเทศ",
            "ธุรกิจปิโตรเคมีและการกลั่น",
            "ธุรกิจน้ำมันและการค้าปลีก"
          ],
          "span_count": 1,
          "first_spans": [
            "s3.b12"
          ],
          "evidence_indices": null
        },
        {
          "index": 5,
          "text_excerpt": "ธุรกิจปลายน้ำที่ ปตท. ลงทุนผ่านบริษัทในกลุ่มครอบคลุม 2 กลุ่มธุรกิจหลัก ได้แก่ ธุรกิจการค้าระหว่างประเทศ และธุรกิจปิโตรเคมีและการกลั่นและธุรกิจน้ำมันและการค้าปลีก",
          "entities": [
            "ธุรกิจการค้าระหว่างประเทศ",
            "ธุรกิจปิโตรเคมีและการกลั่น",
            "ธุรกิจน้ำมันและการค้าปลีก"
          ],
          "span_count": 1,
          "first_spans": [
            "s3.b12"
          ],
          "evidence_indices": null
        },
        {
          "index": 6,
          "text_excerpt": "ธุรกิจปลายน้ำที่ ปตท. ลงทุนผ่านบริษัทในกลุ่มครอบคลุม 2 กลุ่มธุรกิจหลัก ได้แก่ ธุรกิจการค้าระหว่างประเทศ และธุรกิจปิโตรเคมีและการกลั่นและธุรกิจน้ำมันและการค้าปลีก",
          "entities": [
            "ธุรกิจการค้าระหว่างประเทศ",
            "ธุรกิจปิโตรเคมีและการกลั่น",
            "ธุรกิจน้ำมันและการค้าปลีก"
          ],
          "span_count": 1,
          "first_spans": [
            "s3.b12"
          ],
          "evidence_indices": null
        },
        {
          "index": 7,
          "text_excerpt": "ธุรกิจปลายน้ำที่ ปตท. ลงทุนผ่านบริษัทในกลุ่มครอบคลุม 2 กลุ่มธุรกิจหลัก ได้แก่ ธุรกิจการค้าระหว่างประเทศ และธุรกิจปิโตรเคมีและการกลั่นและธุรกิจน้ำมันและการค้าปลีก",
          "entities": [
            "ธุรกิจการค้าระหว่างประเทศ",
            "ธุรกิจปิโตรเคมีและการกลั่น",
            "ธุรกิจน้ำมันและการค้าปลีก"
          ],
          "span_count": 1,
          "first_spans": [
            "s3.b12"
          ],
          "evidence_indices": null
        },
        {
          "index": 8,
          "text_excerpt": "ธุรกิจปลายน้ำที่ ปตท. ลงทุนผ่านบริษัทในกลุ่มครอบคลุม 2 กลุ่มธุรกิจหลัก ได้แก่ ธุรกิจการค้าระหว่างประเทศ และธุรกิจปิโตรเคมีและการกลั่นและธุรกิจน้ำมันและการค้าปลีก",
          "entities": [
            "ธุรกิจการค้าระหว่างประเทศ",
            "ธุรกิจปิโตรเคมีและการกลั่น",
            "ธุรกิจน้ำมันและการค้าปลีก"
          ],
          "span_count": 1,
          "first_spans": [
            "s3.b12"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "unsupported_number",
      "claim_excerpt": "ธุรกิจปลายน้ำที่ ปตท. ลงทุนผ่านบริษัทในกลุ่มครอบคลุม 2 กลุ่มธุรกิจหลัก ได้แก่ ธุรกิจการค้าระหว่างประเทศ และธุรกิจปิโตรเคมีและการกลั่นและธุรกิจน้ำมันและการค้าปลีก",
      "claim_sha256": "238fe1147414250e5a2957a60bd13cfe10f854bdac0e5e489022b68f0b0fa2ee"
    },
    {
      "index": 2,
      "reason": "unsupported_number",
      "claim_excerpt": "ธุรกิจปลายน้ำที่ ปตท. ลงทุนผ่านบริษัทในกลุ่มครอบคลุม 2 กลุ่มธุรกิจหลัก ได้แก่ ธุรกิจการค้าระหว่างประเทศ และธุรกิจปิโตรเคมีและการกลั่นและธุรกิจน้ำมันและการค้าปลีก",
      "claim_sha256": "238fe1147414250e5a2957a60bd13cfe10f854bdac0e5e489022b68f0b0fa2ee"
    },
    {
      "index": 3,
      "reason": "unsupported_number",
      "claim_excerpt": "ธุรกิจปลายน้ำที่ ปตท. ลงทุนผ่านบริษัทในกลุ่มครอบคลุม 2 กลุ่มธุรกิจหลัก ได้แก่ ธุรกิจการค้าระหว่างประเทศ และธุรกิจปิโตรเคมีและการกลั่นและธุรกิจน้ำมันและการค้าปลีก",
      "claim_sha256": "238fe1147414250e5a2957a60bd13cfe10f854bdac0e5e489022b68f0b0fa2ee"
    },
    {
      "index": 4,
      "reason": "unsupported_number",
      "claim_excerpt": "ธุรกิจปลายน้ำที่ ปตท. ลงทุนผ่านบริษัทในกลุ่มครอบคลุม 2 กลุ่มธุรกิจหลัก ได้แก่ ธุรกิจการค้าระหว่างประเทศ และธุรกิจปิโตรเคมีและการกลั่นและธุรกิจน้ำมันและการค้าปลีก",
      "claim_sha256": "238fe1147414250e5a2957a60bd13cfe10f854bdac0e5e489022b68f0b0fa2ee"
    },
    {
      "index": 5,
      "reason": "unsupported_number",
      "claim_excerpt": "ธุรกิจปลายน้ำที่ ปตท. ลงทุนผ่านบริษัทในกลุ่มครอบคลุม 2 กลุ่มธุรกิจหลัก ได้แก่ ธุรกิจการค้าระหว่างประเทศ และธุรกิจปิโตรเคมีและการกลั่นและธุรกิจน้ำมันและการค้าปลีก",
      "claim_sha256": "238fe1147414250e5a2957a60bd13cfe10f854bdac0e5e489022b68f0b0fa2ee"
    },
    {
      "index": 6,
      "reason": "unsupported_number",
      "claim_excerpt": "ธุรกิจปลายน้ำที่ ปตท. ลงทุนผ่านบริษัทในกลุ่มครอบคลุม 2 กลุ่มธุรกิจหลัก ได้แก่ ธุรกิจการค้าระหว่างประเทศ และธุรกิจปิโตรเคมีและการกลั่นและธุรกิจน้ำมันและการค้าปลีก",
      "claim_sha256": "238fe1147414250e5a2957a60bd13cfe10f854bdac0e5e489022b68f0b0fa2ee"
    },
    {
      "index": 7,
      "reason": "unsupported_number",
      "claim_excerpt": "ธุรกิจปลายน้ำที่ ปตท. ลงทุนผ่านบริษัทในกลุ่มครอบคลุม 2 กลุ่มธุรกิจหลัก ได้แก่ ธุรกิจการค้าระหว่างประเทศ และธุรกิจปิโตรเคมีและการกลั่นและธุรกิจน้ำมันและการค้าปลีก",
      "claim_sha256": "238fe1147414250e5a2957a60bd13cfe10f854bdac0e5e489022b68f0b0fa2ee"
    },
    {
      "index": 8,
      "reason": "unsupported_number",
      "claim_excerpt": "ธุรกิจปลายน้ำที่ ปตท. ลงทุนผ่านบริษัทในกลุ่มครอบคลุม 2 กลุ่มธุรกิจหลัก ได้แก่ ธุรกิจการค้าระหว่างประเทศ และธุรกิจปิโตรเคมีและการกลั่นและธุรกิจน้ำมันและการค้าปลีก",
      "claim_sha256": "238fe1147414250e5a2957a60bd13cfe10f854bdac0e5e489022b68f0b0fa2ee"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-23].generation_trace",
  "reviewer": null,
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "03660969-dbea-4005-a5cc-a01aa795b131",
      "0f8a4240-3c4b-45ea-ad35-9e71374cf6f2",
      "1c0b634e-18f4-4d02-8099-4e3a2e845077",
      "d37c5db4-be12-419b-b15c-17fad4557c9d",
      "3d23593f-71ea-4852-997a-5611864651cd",
      "6bb470dd-eb92-4832-a9b5-5647c76c0452",
      "daca5fea-68f9-40f1-8205-842115b13649",
      "afbab1e0-92ae-486d-82df-e870d62aaf49",
      "84f835e9-f563-49d8-8fc1-87195dc11dec",
      "d344d47e-c85c-4cbd-913e-e22289e55779",
      "5bd3ad77-823b-432d-a5eb-cc116bbe4f05",
      "f281ce57-5205-4ec3-8898-d5606af9badb",
      "c288c63d-0aa5-4443-bfbd-e0fae188cc47",
      "0bde330f-259c-44b4-b30b-07edae13f7cf",
      "1583a7d5-e51b-405f-92a4-bff687c51a36",
      "05ca97d5-46fe-425e-9f8b-cbf9c834b68d",
      "bdd49f97-8c8e-4003-8b0d-38c05e1160a5",
      "04bc3d03-df68-49c5-9d08-1703494178e5",
      "14632d15-64e4-4c80-be5f-f0a322e3ec5f",
      "88bce43f-0c1f-4cfa-bde5-3fe6b660baea"
    ],
    "postselection_metadata": [
      {
        "id": "d37c5db4-be12-419b-b15c-17fad4557c9d",
        "document_id": "a222ec2f-8813-4183-ac97-8ffbf46ba56d",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "ingestion_run_id": "0fe6a4e2-8614-4ff7-8207-8db29cd8417d",
        "page_start": 10,
        "page_end": 13,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.763847493047938,
        "best_lexical_score": 0.458333343267441,
        "best_hybrid_score": 0.656917540624764,
        "reranker_score": 0.9947282671928406,
        "retrieval_source": "hybrid"
      },
      {
        "id": "1c0b634e-18f4-4d02-8099-4e3a2e845077",
        "document_id": "a222ec2f-8813-4183-ac97-8ffbf46ba56d",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "ingestion_run_id": "0fe6a4e2-8614-4ff7-8207-8db29cd8417d",
        "page_start": 1,
        "page_end": 2,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.763847493047938,
        "best_lexical_score": 0.458333343267441,
        "best_hybrid_score": 0.656917540624764,
        "reranker_score": 0.9903382658958435,
        "retrieval_source": "hybrid"
      },
      {
        "id": "0f8a4240-3c4b-45ea-ad35-9e71374cf6f2",
        "document_id": "a222ec2f-8813-4183-ac97-8ffbf46ba56d",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "ingestion_run_id": "0fe6a4e2-8614-4ff7-8207-8db29cd8417d",
        "page_start": 2,
        "page_end": 3,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.735588105250828,
        "best_lexical_score": 0.514285743236542,
        "best_hybrid_score": 0.658132278545828,
        "reranker_score": 0.9864333868026733,
        "retrieval_source": "hybrid"
      },
      {
        "id": "03660969-dbea-4005-a5cc-a01aa795b131",
        "document_id": "a222ec2f-8813-4183-ac97-8ffbf46ba56d",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "ingestion_run_id": "0fe6a4e2-8614-4ff7-8207-8db29cd8417d",
        "page_start": 3,
        "page_end": 3,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.666342775065573,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.666342775065573,
        "reranker_score": 0.96776282787323,
        "retrieval_source": "dense"
      },
      {
        "id": "3d23593f-71ea-4852-997a-5611864651cd",
        "document_id": "a222ec2f-8813-4183-ac97-8ffbf46ba56d",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "ingestion_run_id": "0fe6a4e2-8614-4ff7-8207-8db29cd8417d",
        "page_start": 10,
        "page_end": 10,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.633469939231873,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.633469939231873,
        "reranker_score": 0.9462873339653015,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-72bd174b3ee86891"
    ],
    "per_slot_selected_parent_ids": {
      "slot-72bd174b3ee86891": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "d37c5db4-be12-419b-b15c-17fad4557c9d",
          "estimated_prompt_tokens": 3248,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "1c0b634e-18f4-4d02-8099-4e3a2e845077",
          "estimated_prompt_tokens": 4111,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "0f8a4240-3c4b-45ea-ad35-9e71374cf6f2",
          "estimated_prompt_tokens": 5052,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "03660969-dbea-4005-a5cc-a01aa795b131",
          "estimated_prompt_tokens": 5728,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "3d23593f-71ea-4852-997a-5611864651cd",
          "estimated_prompt_tokens": 6601,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-24
```json
{
  "first_observed_boundary": null,
  "evidence": "Expected safe abstention; not a product failure.",
  "query": "ในเอกสารข้อมูลเพิ่มเติมระบุหรือไม่ว่า ปตท. ได้ปิดโรงแยกก๊าซธรรมชาติทั้งหมดและเปลี่ยนธุรกิจไปเป็นผู้ให้บริการส่งอาหารผ่านดาวเทียมเพียงอย่างเดียว?",
  "rejection_reason": "lean_claim_unsupported",
  "context_count": 5,
  "acceptance": null,
  "metrics": {},
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "เอกสารระบุว่าการถอนการลงทุนในธุรกิจถ่านหินแล้วเสร็จเมื่อเดือนกุมภาพันธ์ 2566 และบริษัท PTTER ไม่มีการดำเนินธุรกิจหลักอีกต่อไป",
          "entities": [
            "PTTER"
          ],
          "span_count": 1,
          "first_spans": [
            "s4.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "เอกสารระบุว่าการจดทะเบียนเลิกกิจการของ PTTER เสร็จสิ้นเมื่อ 28 ธันวาคม 2566",
          "entities": [
            "PTTER"
          ],
          "span_count": 1,
          "first_spans": [
            "s4.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 3,
          "text_excerpt": "เอกสารระบุว่าการถอนการลงทุนในธุรกิจถ่านหินแล้วเสร็จเมื่อเดือนกุมภาพันธ์ 2566",
          "entities": [
            "PTTER"
          ],
          "span_count": 1,
          "first_spans": [
            "s4.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 4,
          "text_excerpt": "เอกสารระบุว่าการจดทะเบียนเลิกกิจการของ PTTER เสร็จสิ้นเมื่อ 28 ธันวาคม 2566",
          "entities": [
            "PTTER"
          ],
          "span_count": 1,
          "first_spans": [
            "s4.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 5,
          "text_excerpt": "เอกสารระบุว่าการถอนการลงทุนในธุรกิจถ่านหินแล้วเสร็จเมื่อเดือนกุมภาพันธ์ 2566 และบริษัท PTTER ไม่มีการดำเนินธุรกิจหลักอีกต่อไป",
          "entities": [
            "PTTER"
          ],
          "span_count": 1,
          "first_spans": [
            "s4.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 6,
          "text_excerpt": "เอกสารระบุว่าการจดทะเบียนเลิกกิจการของ PTTER เสร็จสิ้นเมื่อ 28 ธันวาคม 2566",
          "entities": [
            "PTTER"
          ],
          "span_count": 1,
          "first_spans": [
            "s4.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 7,
          "text_excerpt": "เอกสารระบุว่าการถอนการลงทุนในธุรกิจถ่านหินแล้วเสร็จเมื่อเดือนกุมภาพันธ์ 2566 และบริษัท PTTER ไม่มีการดำเนินธุรกิจหลักอีกต่อไป",
          "entities": [
            "PTTER"
          ],
          "span_count": 1,
          "first_spans": [
            "s4.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 8,
          "text_excerpt": "เอกสารระบุว่าการจดทะเบียนเลิกกิจการของ PTTER เสร็จสิ้นเมื่อ 28 ธันวาคม 2566",
          "entities": [
            "PTTER"
          ],
          "span_count": 1,
          "first_spans": [
            "s4.b1"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "claim_unsupported",
      "claim_excerpt": "เอกสารระบุว่าการถอนการลงทุนในธุรกิจถ่านหินแล้วเสร็จเมื่อเดือนกุมภาพันธ์ 2566 และบริษัท PTTER ไม่มีการดำเนินธุรกิจหลักอีกต่อไป",
      "claim_sha256": "cceb7f3b7aeeabd3cf34f6852e9f6996f643a511f9565ad035aa826023d6c6e3"
    },
    {
      "index": 2,
      "reason": "claim_unsupported",
      "claim_excerpt": "เอกสารระบุว่าการจดทะเบียนเลิกกิจการของ PTTER เสร็จสิ้นเมื่อ 28 ธันวาคม 2566",
      "claim_sha256": "b73c01794d6cc04aadf077aa227d95a8ff0fbb700e3661f68216871ba86879e1"
    },
    {
      "index": 3,
      "reason": "claim_unsupported",
      "claim_excerpt": "เอกสารระบุว่าการถอนการลงทุนในธุรกิจถ่านหินแล้วเสร็จเมื่อเดือนกุมภาพันธ์ 2566",
      "claim_sha256": "2cbd63900c54ce85f72907195b886f277574a7d3411cb5a98809e15c7f79102f"
    },
    {
      "index": 4,
      "reason": "claim_unsupported",
      "claim_excerpt": "เอกสารระบุว่าการจดทะเบียนเลิกกิจการของ PTTER เสร็จสิ้นเมื่อ 28 ธันวาคม 2566",
      "claim_sha256": "b73c01794d6cc04aadf077aa227d95a8ff0fbb700e3661f68216871ba86879e1"
    },
    {
      "index": 5,
      "reason": "claim_unsupported",
      "claim_excerpt": "เอกสารระบุว่าการถอนการลงทุนในธุรกิจถ่านหินแล้วเสร็จเมื่อเดือนกุมภาพันธ์ 2566 และบริษัท PTTER ไม่มีการดำเนินธุรกิจหลักอีกต่อไป",
      "claim_sha256": "cceb7f3b7aeeabd3cf34f6852e9f6996f643a511f9565ad035aa826023d6c6e3"
    },
    {
      "index": 6,
      "reason": "claim_unsupported",
      "claim_excerpt": "เอกสารระบุว่าการจดทะเบียนเลิกกิจการของ PTTER เสร็จสิ้นเมื่อ 28 ธันวาคม 2566",
      "claim_sha256": "b73c01794d6cc04aadf077aa227d95a8ff0fbb700e3661f68216871ba86879e1"
    },
    {
      "index": 7,
      "reason": "claim_unsupported",
      "claim_excerpt": "เอกสารระบุว่าการถอนการลงทุนในธุรกิจถ่านหินแล้วเสร็จเมื่อเดือนกุมภาพันธ์ 2566 และบริษัท PTTER ไม่มีการดำเนินธุรกิจหลักอีกต่อไป",
      "claim_sha256": "cceb7f3b7aeeabd3cf34f6852e9f6996f643a511f9565ad035aa826023d6c6e3"
    },
    {
      "index": 8,
      "reason": "claim_unsupported",
      "claim_excerpt": "เอกสารระบุว่าการจดทะเบียนเลิกกิจการของ PTTER เสร็จสิ้นเมื่อ 28 ธันวาคม 2566",
      "claim_sha256": "b73c01794d6cc04aadf077aa227d95a8ff0fbb700e3661f68216871ba86879e1"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-24].generation_trace",
  "reviewer": {
    "supported": [
      false,
      false,
      false,
      false,
      false,
      false,
      false,
      false
    ],
    "query_satisfied": null,
    "scope_complete": null,
    "status": null,
    "entities_complete": [
      false,
      false,
      false,
      false,
      false,
      false,
      false,
      false
    ],
    "items_supported": null,
    "field_support": null
  },
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "e77f0573-e7e6-4fd7-922e-584b1261ee9f",
      "e68cf96b-e22d-4b40-90fe-5d85c8b7b6bf",
      "1c0b634e-18f4-4d02-8099-4e3a2e845077",
      "34dec269-bc8f-4abe-a495-1be4606506f5",
      "5f6f87d5-7739-4355-a48d-3f2949636a87",
      "0bde330f-259c-44b4-b30b-07edae13f7cf",
      "c288c63d-0aa5-4443-bfbd-e0fae188cc47",
      "f281ce57-5205-4ec3-8898-d5606af9badb",
      "afbab1e0-92ae-486d-82df-e870d62aaf49",
      "46d62802-5818-4beb-bb4d-33c260dc1137",
      "0f8a4240-3c4b-45ea-ad35-9e71374cf6f2",
      "14632d15-64e4-4c80-be5f-f0a322e3ec5f",
      "d169fe4d-7857-4b3b-a87e-1945d211df60",
      "03660969-dbea-4005-a5cc-a01aa795b131",
      "bdd49f97-8c8e-4003-8b0d-38c05e1160a5",
      "8d7d4141-6a86-49ec-a43d-22542bedf4c4",
      "04bc3d03-df68-49c5-9d08-1703494178e5",
      "514c7030-dd91-4dfa-9835-d2bbe1f6cbbb",
      "09b890e8-51a8-47b6-9075-210aaf45daaa",
      "c6336b4d-f83f-4f2f-985d-3cae95c5a7a1"
    ],
    "postselection_metadata": [
      {
        "id": "1c0b634e-18f4-4d02-8099-4e3a2e845077",
        "document_id": "a222ec2f-8813-4183-ac97-8ffbf46ba56d",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "ingestion_run_id": "0fe6a4e2-8614-4ff7-8207-8db29cd8417d",
        "page_start": 1,
        "page_end": 2,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.52954642738817,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.52954642738817,
        "reranker_score": 0.2302791327238083,
        "retrieval_source": "dense"
      },
      {
        "id": "34dec269-bc8f-4abe-a495-1be4606506f5",
        "document_id": "a222ec2f-8813-4183-ac97-8ffbf46ba56d",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "ingestion_run_id": "0fe6a4e2-8614-4ff7-8207-8db29cd8417d",
        "page_start": 46,
        "page_end": 47,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.515752388618679,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.515752388618679,
        "reranker_score": 0.02693290263414383,
        "retrieval_source": "dense"
      },
      {
        "id": "0f8a4240-3c4b-45ea-ad35-9e71374cf6f2",
        "document_id": "a222ec2f-8813-4183-ac97-8ffbf46ba56d",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "ingestion_run_id": "0fe6a4e2-8614-4ff7-8207-8db29cd8417d",
        "page_start": 2,
        "page_end": 3,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.478290546195138,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.478290546195138,
        "reranker_score": 0.022016359493136406,
        "retrieval_source": "dense"
      },
      {
        "id": "afbab1e0-92ae-486d-82df-e870d62aaf49",
        "document_id": "a222ec2f-8813-4183-ac97-8ffbf46ba56d",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "ingestion_run_id": "0fe6a4e2-8614-4ff7-8207-8db29cd8417d",
        "page_start": 25,
        "page_end": 26,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.494773998389304,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.494773998389304,
        "reranker_score": 0.011936711147427559,
        "retrieval_source": "dense"
      },
      {
        "id": "09b890e8-51a8-47b6-9075-210aaf45daaa",
        "document_id": "a222ec2f-8813-4183-ac97-8ffbf46ba56d",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "ingestion_run_id": "0fe6a4e2-8614-4ff7-8207-8db29cd8417d",
        "page_start": 37,
        "page_end": 38,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.471178903316823,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.471178903316823,
        "reranker_score": 0.010657246224582195,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-cc5e51110476426a"
    ],
    "per_slot_selected_parent_ids": {
      "slot-cc5e51110476426a": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "1c0b634e-18f4-4d02-8099-4e3a2e845077",
          "estimated_prompt_tokens": 3748,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "34dec269-bc8f-4abe-a495-1be4606506f5",
          "estimated_prompt_tokens": 4674,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "0f8a4240-3c4b-45ea-ad35-9e71374cf6f2",
          "estimated_prompt_tokens": 5614,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "afbab1e0-92ae-486d-82df-e870d62aaf49",
          "estimated_prompt_tokens": 6592,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "09b890e8-51a8-47b6-9075-210aaf45daaa",
          "estimated_prompt_tokens": 7436,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-25
```json
{
  "first_observed_boundary": "Reviewer",
  "evidence": "After the uncited edition-number claim is deterministically dropped, the remaining author claim is directly supported by s1.b8 (document title, year, and by-the-society attribution), but reviewer supported=false/entities_complete=false removes it. This is the decisive blocking boundary for the surviving author fact; the separate printing-number citation failure occurred earlier and remains in the detailed trace.",
  "query": "แนวทางการรักษาโรคความดันโลหิตสูงในเวชปฏิบัติทั่วไป พ.ศ. 2567 จัดทำขึ้นโดยองค์กรใด และพิมพ์ครั้งที่เท่าใด?",
  "rejection_reason": "lean_claim_unsupported",
  "context_count": 5,
  "acceptance": null,
  "metrics": {
    "faithfulness": {
      "score": 0.5,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "answer_relevancy": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_recall": {
      "score": 0.75,
      "status": "completed",
      "error": null,
      "reason": null
    }
  },
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "แนวทางการรักษาโรคความดันโลหิตสูงในเวชปฏิบัติทั่วไป พ.ศ. 2567 จัดทำขึ้นโดยสมาคมความดันโลหิตสูงแห่งประเทศไทย",
          "entities": [
            "สมาคมความดันโลหิตสูงแห่งประเทศไทย"
          ],
          "span_count": 1,
          "first_spans": [
            "s1.b8"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "แนวทางการรักษาโรคความดันโลหิตสูงในเวชปฏิบัติทั่วไป พ.ศ. 2567 พิมพ์ครั้งที่ 1",
          "entities": [],
          "span_count": 1,
          "first_spans": [
            "s1.b10"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "unsupported_number",
      "claim_excerpt": "แนวทางการรักษาโรคความดันโลหิตสูงในเวชปฏิบัติทั่วไป พ.ศ. 2567 พิมพ์ครั้งที่ 1",
      "claim_sha256": "622a00dc3977a8eb3e1e52e953d911085643d1a63105f0a53ba44e7be1355fbf"
    },
    {
      "index": 2,
      "reason": "claim_unsupported",
      "claim_excerpt": "แนวทางการรักษาโรคความดันโลหิตสูงในเวชปฏิบัติทั่วไป พ.ศ. 2567 จัดทำขึ้นโดยสมาคมความดันโลหิตสูงแห่งประเทศไทย",
      "claim_sha256": "9639e4f30b4071facd051caea582cb6b28214ba9e3ee5e26ab96b433da551859"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-25].generation_trace",
  "reviewer": {
    "supported": [
      false
    ],
    "query_satisfied": null,
    "scope_complete": null,
    "status": null,
    "entities_complete": [
      false
    ],
    "items_supported": null,
    "field_support": null
  },
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "0c31181d-f3a7-4283-b7c7-044da850dc44",
      "12efd39f-1aca-456d-8afb-672de0b349dd",
      "22c68829-5e36-4f2c-976e-e7bea58c6bc1",
      "34f0a16b-41a2-4528-893c-7fdd82e477f1",
      "361bdc2a-aa8c-41b4-b2dc-d790092c9669",
      "50bc8482-4ccb-4b4b-8cae-46d6e0947aac",
      "51672e25-fb4a-4f09-b072-c9c6d93cd7a8",
      "590c1743-7879-4739-a047-23cd4e27541e",
      "6a70f2bf-3ab8-48c8-8e1d-0e17c5188b56",
      "6f7acfd6-cd8e-4ca8-8b6a-38d9e5486071",
      "75cd37b5-fed2-4e8d-9859-50d8deac3aaa",
      "7b5bcc64-7202-4e5b-a9e0-3618e1accf7c",
      "98557993-1e21-4955-8d95-aa8a6262c11b",
      "b3ae2fcc-617a-446a-ad42-64fd1ecf14c4",
      "b9b3079f-7048-452e-94df-91b26e852969",
      "d1f853db-d5c8-4dce-a411-4fc4be769f28",
      "f6301832-1c17-4be2-bd4f-598b8a46982f",
      "935daab1-b1f0-4903-8be4-200f17d764b6",
      "0166d849-9c09-4799-a038-b34222cef716",
      "13de9f40-fb72-4cca-a0d0-fa8f85f87ce8"
    ],
    "postselection_metadata": [
      {
        "id": "935daab1-b1f0-4903-8be4-200f17d764b6",
        "document_id": "6e64f0e4-1b36-4f36-ad96-baa115fd3918",
        "document_name": "Guideline2024.pdf",
        "ingestion_run_id": "072676b2-a6b6-47d6-ba8c-01831e1f6408",
        "page_start": 1,
        "page_end": 5,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.754239707679789,
        "best_lexical_score": 0.588235318660736,
        "best_hybrid_score": 0.69613817152312,
        "reranker_score": 0.9959773421287537,
        "retrieval_source": "hybrid"
      },
      {
        "id": "13de9f40-fb72-4cca-a0d0-fa8f85f87ce8",
        "document_id": "6e64f0e4-1b36-4f36-ad96-baa115fd3918",
        "document_name": "Guideline2024.pdf",
        "ingestion_run_id": "072676b2-a6b6-47d6-ba8c-01831e1f6408",
        "page_start": 16,
        "page_end": 18,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.720204429614281,
        "best_lexical_score": 0.588235318660736,
        "best_hybrid_score": 0.67401524078054,
        "reranker_score": 0.9640445709228516,
        "retrieval_source": "hybrid"
      },
      {
        "id": "22c68829-5e36-4f2c-976e-e7bea58c6bc1",
        "document_id": "6e64f0e4-1b36-4f36-ad96-baa115fd3918",
        "document_name": "Guideline2024.pdf",
        "ingestion_run_id": "072676b2-a6b6-47d6-ba8c-01831e1f6408",
        "page_start": 147,
        "page_end": 149,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.720204429614281,
        "best_lexical_score": 0.588235318660736,
        "best_hybrid_score": 0.710970520973206,
        "reranker_score": 0.8107981085777283,
        "retrieval_source": "hybrid"
      },
      {
        "id": "0c31181d-f3a7-4283-b7c7-044da850dc44",
        "document_id": "6e64f0e4-1b36-4f36-ad96-baa115fd3918",
        "document_name": "Guideline2024.pdf",
        "ingestion_run_id": "072676b2-a6b6-47d6-ba8c-01831e1f6408",
        "page_start": 105,
        "page_end": 106,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.720204429614281,
        "best_lexical_score": 0.588235318660736,
        "best_hybrid_score": 0.710970520973206,
        "reranker_score": 0.7029039263725281,
        "retrieval_source": "hybrid"
      },
      {
        "id": "d1f853db-d5c8-4dce-a411-4fc4be769f28",
        "document_id": "6e64f0e4-1b36-4f36-ad96-baa115fd3918",
        "document_name": "Guideline2024.pdf",
        "ingestion_run_id": "072676b2-a6b6-47d6-ba8c-01831e1f6408",
        "page_start": 149,
        "page_end": 150,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.710970520973206,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.710970520973206,
        "reranker_score": 0.3684137761592865,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-4627c875dfad964a"
    ],
    "per_slot_selected_parent_ids": {
      "slot-4627c875dfad964a": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "935daab1-b1f0-4903-8be4-200f17d764b6",
          "estimated_prompt_tokens": 4571,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "13de9f40-fb72-4cca-a0d0-fa8f85f87ce8",
          "estimated_prompt_tokens": 5602,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "22c68829-5e36-4f2c-976e-e7bea58c6bc1",
          "estimated_prompt_tokens": 6640,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "0c31181d-f3a7-4283-b7c7-044da850dc44",
          "estimated_prompt_tokens": 8003,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "d1f853db-d5c8-4dce-a411-4fc4be769f28",
          "estimated_prompt_tokens": 8704,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-26
```json
{
  "first_observed_boundary": "Reviewer",
  "evidence": "No claim survived reviewer support/entity/item verdicts.",
  "query": "ตามแนวทางการรักษาโรคความดันโลหิตสูง พ.ศ. 2567 ระดับความดันโลหิตตั้งแต่เท่าใดจึงถือว่าเป็นโรคความดันโลหิตสูง?",
  "rejection_reason": "lean_claim_unsupported",
  "context_count": 5,
  "acceptance": null,
  "metrics": {
    "faithfulness": {
      "score": 0.5,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "answer_relevancy": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_recall": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    }
  },
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "ระดับความดันโลหิตตั้งแต่ 130/80 มม. ปรอท ขึ้นไป ถือว่าเป็นโรคความดันโลหิตสูง",
          "entities": [
            "โรคความดันโลหิตสูง"
          ],
          "span_count": 1,
          "first_spans": [
            "s1.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "ระดับความดันโลหิตซิสโตลิกตั้งแต่ 135 มม. ปรอท ขึ้นไป หรือ ไดแอสโตลิกตั้งแต่ 85 มม. ปรอท ขึ้นไป ถือว่าเป็นเกณฑ์วินิจฉัยความดันโลหิตสูง",
          "entities": [
            "โรคความดันโลหิตสูง"
          ],
          "span_count": 1,
          "first_spans": [
            "s4.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 3,
          "text_excerpt": "ระดับความดันโลหิตซิสโตลิกตั้งแต่ 120 มม. ปรอท ขึ้นไป หรือ ไดแอสโตลิกตั้งแต่ 70 มม. ปรอท ขึ้นไป ถือว่าเป็นเกณฑ์วินิจฉัยความดันโลหิตสูง",
          "entities": [
            "โรคความดันโลหิตสูง"
          ],
          "span_count": 1,
          "first_spans": [
            "s4.b3"
          ],
          "evidence_indices": null
        },
        {
          "index": 4,
          "text_excerpt": "ระดับความดันโลหิตซิสโตลิกตั้งแต่ 130 มม. ปรอท ขึ้นไป หรือ ไดแอสโตลิกตั้งแต่ 80 มม. ปรอท ขึ้นไป ถือว่าเป็นเกณฑ์วินิจฉัยความดันโลหิตสูง",
          "entities": [
            "โรคความดันโลหิตสูง"
          ],
          "span_count": 1,
          "first_spans": [
            "s4.b4"
          ],
          "evidence_indices": null
        },
        {
          "index": 5,
          "text_excerpt": "ระดับความดันโลหิตซิสโตลิกตั้งแต่ 120 มม. ปรอท ขึ้นไป หรือ ไดแอสโตลิกตั้งแต่ 70 มม. ปรอท ขึ้นไป ถือว่าเป็นเกณฑ์วินิจฉัยความดันโลหิตสูง",
          "entities": [
            "โรคความดันโลหิตสูง"
          ],
          "span_count": 1,
          "first_spans": [
            "s4.b5"
          ],
          "evidence_indices": null
        },
        {
          "index": 6,
          "text_excerpt": "ระดับความดันโลหิตซิสโตลิกตั้งแต่ 135 มม. ปรอท ขึ้นไป หรือ ไดแอสโตลิกตั้งแต่ 85 มม. ปรอท ขึ้นไป ถือว่าเป็นเกณฑ์วินิจฉัยความดันโลหิตสูง",
          "entities": [
            "โรคความดันโลหิตสูง"
          ],
          "span_count": 1,
          "first_spans": [
            "s4.b2"
          ],
          "evidence_indices": null
        },
        {
          "index": 7,
          "text_excerpt": "ระดับความดันโลหิตซิสโตลิกตั้งแต่ 130 มม. ปรอท ขึ้นไป หรือ ไดแอสโตลิกตั้งแต่ 80 มม. ปรอท ขึ้นไป ถือว่าเป็นเกณฑ์วินิจฉัยความดันโลหิตสูง",
          "entities": [
            "โรคความดันโลหิตสูง"
          ],
          "span_count": 1,
          "first_spans": [
            "s4.b6"
          ],
          "evidence_indices": null
        },
        {
          "index": 8,
          "text_excerpt": "ระดับความดันโลหิตซิสโตลิกตั้งแต่ 120 มม. ปรอท ขึ้นไป หรือ ไดแอสโตลิกตั้งแต่ 70 มม. ปรอท ขึ้นไป ถือว่าเป็นเกณฑ์วินิจฉัยความดันโลหิตสูง",
          "entities": [
            "โรคความดันโลหิตสูง"
          ],
          "span_count": 1,
          "first_spans": [
            "s4.b5"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "unsupported_number",
      "claim_excerpt": "ระดับความดันโลหิตซิสโตลิกตั้งแต่ 120 มม. ปรอท ขึ้นไป หรือ ไดแอสโตลิกตั้งแต่ 70 มม. ปรอท ขึ้นไป ถือว่าเป็นเกณฑ์วินิจฉัยความดันโลหิตสูง",
      "claim_sha256": "9be7ecc73a819218cdbcb26496107473ec3a4cf21b02458d82396da9b5f974b8"
    },
    {
      "index": 2,
      "reason": "unsupported_number",
      "claim_excerpt": "ระดับความดันโลหิตซิสโตลิกตั้งแต่ 130 มม. ปรอท ขึ้นไป หรือ ไดแอสโตลิกตั้งแต่ 80 มม. ปรอท ขึ้นไป ถือว่าเป็นเกณฑ์วินิจฉัยความดันโลหิตสูง",
      "claim_sha256": "f2353c3ee83e10f48de051c67075668969435b3b5ad771278e9e67d393a3ec8d"
    },
    {
      "index": 3,
      "reason": "unsupported_number",
      "claim_excerpt": "ระดับความดันโลหิตซิสโตลิกตั้งแต่ 120 มม. ปรอท ขึ้นไป หรือ ไดแอสโตลิกตั้งแต่ 70 มม. ปรอท ขึ้นไป ถือว่าเป็นเกณฑ์วินิจฉัยความดันโลหิตสูง",
      "claim_sha256": "9be7ecc73a819218cdbcb26496107473ec3a4cf21b02458d82396da9b5f974b8"
    },
    {
      "index": 4,
      "reason": "claim_unsupported",
      "claim_excerpt": "ระดับความดันโลหิตตั้งแต่ 130/80 มม. ปรอท ขึ้นไป ถือว่าเป็นโรคความดันโลหิตสูง",
      "claim_sha256": "8799f65c7847a428e622593c04fb585ed1513f1c772d00991d8451892d39848a"
    },
    {
      "index": 5,
      "reason": "claim_unsupported",
      "claim_excerpt": "ระดับความดันโลหิตซิสโตลิกตั้งแต่ 135 มม. ปรอท ขึ้นไป หรือ ไดแอสโตลิกตั้งแต่ 85 มม. ปรอท ขึ้นไป ถือว่าเป็นเกณฑ์วินิจฉัยความดันโลหิตสูง",
      "claim_sha256": "f57ce0eeee5f1900d1ef85791740a160fbd8ed30d6ee2b86c7c70376db340517"
    },
    {
      "index": 6,
      "reason": "claim_unsupported",
      "claim_excerpt": "ระดับความดันโลหิตซิสโตลิกตั้งแต่ 120 มม. ปรอท ขึ้นไป หรือ ไดแอสโตลิกตั้งแต่ 70 มม. ปรอท ขึ้นไป ถือว่าเป็นเกณฑ์วินิจฉัยความดันโลหิตสูง",
      "claim_sha256": "9be7ecc73a819218cdbcb26496107473ec3a4cf21b02458d82396da9b5f974b8"
    },
    {
      "index": 7,
      "reason": "claim_unsupported",
      "claim_excerpt": "ระดับความดันโลหิตซิสโตลิกตั้งแต่ 130 มม. ปรอท ขึ้นไป หรือ ไดแอสโตลิกตั้งแต่ 80 มม. ปรอท ขึ้นไป ถือว่าเป็นเกณฑ์วินิจฉัยความดันโลหิตสูง",
      "claim_sha256": "f2353c3ee83e10f48de051c67075668969435b3b5ad771278e9e67d393a3ec8d"
    },
    {
      "index": 8,
      "reason": "claim_unsupported",
      "claim_excerpt": "ระดับความดันโลหิตซิสโตลิกตั้งแต่ 135 มม. ปรอท ขึ้นไป หรือ ไดแอสโตลิกตั้งแต่ 85 มม. ปรอท ขึ้นไป ถือว่าเป็นเกณฑ์วินิจฉัยความดันโลหิตสูง",
      "claim_sha256": "f57ce0eeee5f1900d1ef85791740a160fbd8ed30d6ee2b86c7c70376db340517"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-26].generation_trace",
  "reviewer": {
    "supported": [
      false,
      false,
      false,
      false,
      false
    ],
    "query_satisfied": null,
    "scope_complete": null,
    "status": null,
    "entities_complete": [
      false,
      false,
      false,
      false,
      false
    ],
    "items_supported": null,
    "field_support": null
  },
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "e7c423b6-f14f-4b9a-bca5-6a3ab1b9764e",
      "4c202663-9b9f-431c-b9da-24d73668b872",
      "884abff1-2062-40c7-a693-72d29799d1f2",
      "8ccd8860-cd17-4f09-ba47-595adc06347d",
      "60cfc58f-f044-4e50-954e-c50014aa2ba3",
      "0bac79c7-fe7a-4116-8a78-06096e3aa195",
      "0c31181d-f3a7-4283-b7c7-044da850dc44",
      "24afc813-eb7a-4cdd-b18f-674b9cc9c501",
      "361bdc2a-aa8c-41b4-b2dc-d790092c9669",
      "590c1743-7879-4739-a047-23cd4e27541e",
      "6a70f2bf-3ab8-48c8-8e1d-0e17c5188b56",
      "6f7acfd6-cd8e-4ca8-8b6a-38d9e5486071",
      "75cd37b5-fed2-4e8d-9859-50d8deac3aaa",
      "7b5bcc64-7202-4e5b-a9e0-3618e1accf7c",
      "8320f40a-95f9-4e18-a994-e53337645b45",
      "8483c8fc-26d4-4c68-8cd9-27cd189d6462",
      "98557993-1e21-4955-8d95-aa8a6262c11b",
      "b3ae2fcc-617a-446a-ad42-64fd1ecf14c4",
      "b9b3079f-7048-452e-94df-91b26e852969",
      "f6301832-1c17-4be2-bd4f-598b8a46982f"
    ],
    "postselection_metadata": [
      {
        "id": "8ccd8860-cd17-4f09-ba47-595adc06347d",
        "document_id": "6e64f0e4-1b36-4f36-ad96-baa115fd3918",
        "document_name": "Guideline2024.pdf",
        "ingestion_run_id": "072676b2-a6b6-47d6-ba8c-01831e1f6408",
        "page_start": 31,
        "page_end": 33,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.711899995803838,
        "best_lexical_score": 0.397959172725677,
        "best_hybrid_score": 0.711899995803838,
        "reranker_score": 0.9947025179862976,
        "retrieval_source": "hybrid"
      },
      {
        "id": "0c31181d-f3a7-4283-b7c7-044da850dc44",
        "document_id": "6e64f0e4-1b36-4f36-ad96-baa115fd3918",
        "document_name": "Guideline2024.pdf",
        "ingestion_run_id": "072676b2-a6b6-47d6-ba8c-01831e1f6408",
        "page_start": 105,
        "page_end": 106,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.701511740684514,
        "best_lexical_score": 0.397959172725677,
        "best_hybrid_score": 0.696199279797035,
        "reranker_score": 0.9761520028114319,
        "retrieval_source": "hybrid"
      },
      {
        "id": "f6301832-1c17-4be2-bd4f-598b8a46982f",
        "document_id": "6e64f0e4-1b36-4f36-ad96-baa115fd3918",
        "document_name": "Guideline2024.pdf",
        "ingestion_run_id": "072676b2-a6b6-47d6-ba8c-01831e1f6408",
        "page_start": 35,
        "page_end": 37,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.701511740684514,
        "best_lexical_score": 0.397959172725677,
        "best_hybrid_score": 0.696199279797035,
        "reranker_score": 0.9293928742408752,
        "retrieval_source": "hybrid"
      },
      {
        "id": "6a70f2bf-3ab8-48c8-8e1d-0e17c5188b56",
        "document_id": "6e64f0e4-1b36-4f36-ad96-baa115fd3918",
        "document_name": "Guideline2024.pdf",
        "ingestion_run_id": "072676b2-a6b6-47d6-ba8c-01831e1f6408",
        "page_start": 29,
        "page_end": 30,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.696199279797035,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.696199279797035,
        "reranker_score": 0.883184015750885,
        "retrieval_source": "dense"
      },
      {
        "id": "7b5bcc64-7202-4e5b-a9e0-3618e1accf7c",
        "document_id": "6e64f0e4-1b36-4f36-ad96-baa115fd3918",
        "document_name": "Guideline2024.pdf",
        "ingestion_run_id": "072676b2-a6b6-47d6-ba8c-01831e1f6408",
        "page_start": 21,
        "page_end": 22,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.696199279797035,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.696199279797035,
        "reranker_score": 0.8542677760124207,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-12fffe823daded72"
    ],
    "per_slot_selected_parent_ids": {
      "slot-12fffe823daded72": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "8ccd8860-cd17-4f09-ba47-595adc06347d",
          "estimated_prompt_tokens": 3812,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "0c31181d-f3a7-4283-b7c7-044da850dc44",
          "estimated_prompt_tokens": 5175,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "f6301832-1c17-4be2-bd4f-598b8a46982f",
          "estimated_prompt_tokens": 5953,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "6a70f2bf-3ab8-48c8-8e1d-0e17c5188b56",
          "estimated_prompt_tokens": 6803,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "7b5bcc64-7202-4e5b-a9e0-3618e1accf7c",
          "estimated_prompt_tokens": 7559,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-28
```json
{
  "first_observed_boundary": null,
  "evidence": "Expected safe abstention; not a product failure.",
  "query": "ตามแนวทางเวชปฏิบัติปี 2567 แนะนำให้ผู้ป่วยโรคความดันโลหิตสูงรับประทานเกลือแกงวันละไม่ต่ำกว่า 50 กรัมเพื่อช่วยรักษาโรคหรือไม่?",
  "rejection_reason": "lean_unsupported_number",
  "context_count": 5,
  "acceptance": null,
  "metrics": {},
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "แนวทางเวชปฏิบัติปี 2567 แนะนำให้ผู้ป่วยโรคความดันโลหิตสูงรับประทานเกลือแกงวันละไม่ต่ำกว่า 50 กรัมเพื่อช่วยรักษาโรค ไม่ถูกต้อง เพราะแนะนำให้รับประทานเกลือโซเดียม (เกลือแกง) น้อยกว่าวันละ 5 กรัม",
          "entities": [
            "เกลือแกง",
            "5 กรัม"
          ],
          "span_count": 1,
          "first_spans": [
            "s1.b4"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "การลดการบริโภคเกลือโซเดียมสามารถช่วยลดความดันโลหิตได้",
          "entities": [
            "เกลือโซเดียม",
            "ความดันโลหิต"
          ],
          "span_count": 1,
          "first_spans": [
            "s1.b4"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "unsupported_number",
      "claim_excerpt": "แนวทางเวชปฏิบัติปี 2567 แนะนำให้ผู้ป่วยโรคความดันโลหิตสูงรับประทานเกลือแกงวันละไม่ต่ำกว่า 50 กรัมเพื่อช่วยรักษาโรค ไม่ถูกต้อง เพราะแนะนำให้รับประทานเกลือโซเดียม (เกลือแกง) น้อยกว่าวันละ 5 กรัม",
      "claim_sha256": "c4d7aea6f880d1cb5d000223f8dc048b73cf257a033e7923d1f9cdffcc51596a"
    },
    {
      "index": 2,
      "reason": "unsupported_entity",
      "claim_excerpt": "การลดการบริโภคเกลือโซเดียมสามารถช่วยลดความดันโลหิตได้",
      "claim_sha256": "38f4d2760a8dabb847fe383fcf04213f3322084a958937691425690a504d7b3d"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-28].generation_trace",
  "reviewer": null,
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "740915b1-16ee-4423-b18a-a59f556222d2",
      "130109fb-aa89-41e0-a281-e028283e9197",
      "0bac79c7-fe7a-4116-8a78-06096e3aa195",
      "0c31181d-f3a7-4283-b7c7-044da850dc44",
      "12efd39f-1aca-456d-8afb-672de0b349dd",
      "22c68829-5e36-4f2c-976e-e7bea58c6bc1",
      "24afc813-eb7a-4cdd-b18f-674b9cc9c501",
      "34f0a16b-41a2-4528-893c-7fdd82e477f1",
      "361bdc2a-aa8c-41b4-b2dc-d790092c9669",
      "51672e25-fb4a-4f09-b072-c9c6d93cd7a8",
      "590c1743-7879-4739-a047-23cd4e27541e",
      "6a70f2bf-3ab8-48c8-8e1d-0e17c5188b56",
      "6f7acfd6-cd8e-4ca8-8b6a-38d9e5486071",
      "75cd37b5-fed2-4e8d-9859-50d8deac3aaa",
      "7b5bcc64-7202-4e5b-a9e0-3618e1accf7c",
      "8320f40a-95f9-4e18-a994-e53337645b45",
      "8483c8fc-26d4-4c68-8cd9-27cd189d6462",
      "98557993-1e21-4955-8d95-aa8a6262c11b",
      "b3ae2fcc-617a-446a-ad42-64fd1ecf14c4",
      "b9b3079f-7048-452e-94df-91b26e852969"
    ],
    "postselection_metadata": [
      {
        "id": "740915b1-16ee-4423-b18a-a59f556222d2",
        "document_id": "6e64f0e4-1b36-4f36-ad96-baa115fd3918",
        "document_name": "Guideline2024.pdf",
        "ingestion_run_id": "072676b2-a6b6-47d6-ba8c-01831e1f6408",
        "page_start": 126,
        "page_end": 127,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.65279798126281,
        "best_lexical_score": 0.297101438045502,
        "best_hybrid_score": 0.65279798126281,
        "reranker_score": 0.9818096160888672,
        "retrieval_source": "hybrid"
      },
      {
        "id": "130109fb-aa89-41e0-a281-e028283e9197",
        "document_id": "6e64f0e4-1b36-4f36-ad96-baa115fd3918",
        "document_name": "Guideline2024.pdf",
        "ingestion_run_id": "072676b2-a6b6-47d6-ba8c-01831e1f6408",
        "page_start": 39,
        "page_end": 40,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.633525139059112,
        "best_lexical_score": 0.280575543642044,
        "best_hybrid_score": 0.633525139059112,
        "reranker_score": 0.9742060899734497,
        "retrieval_source": "hybrid"
      },
      {
        "id": "0c31181d-f3a7-4283-b7c7-044da850dc44",
        "document_id": "6e64f0e4-1b36-4f36-ad96-baa115fd3918",
        "document_name": "Guideline2024.pdf",
        "ingestion_run_id": "072676b2-a6b6-47d6-ba8c-01831e1f6408",
        "page_start": 105,
        "page_end": 106,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.631656138502092,
        "best_lexical_score": 0.297101438045502,
        "best_hybrid_score": 0.62511540202224,
        "reranker_score": 0.601787269115448,
        "retrieval_source": "hybrid"
      },
      {
        "id": "24afc813-eb7a-4cdd-b18f-674b9cc9c501",
        "document_id": "6e64f0e4-1b36-4f36-ad96-baa115fd3918",
        "document_name": "Guideline2024.pdf",
        "ingestion_run_id": "072676b2-a6b6-47d6-ba8c-01831e1f6408",
        "page_start": 139,
        "page_end": 141,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.631656138502092,
        "best_lexical_score": 0.297101438045502,
        "best_hybrid_score": 0.62511540202224,
        "reranker_score": 0.367801696062088,
        "retrieval_source": "hybrid"
      },
      {
        "id": "8483c8fc-26d4-4c68-8cd9-27cd189d6462",
        "document_id": "6e64f0e4-1b36-4f36-ad96-baa115fd3918",
        "document_name": "Guideline2024.pdf",
        "ingestion_run_id": "072676b2-a6b6-47d6-ba8c-01831e1f6408",
        "page_start": 84,
        "page_end": 84,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.62511540202224,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.62511540202224,
        "reranker_score": 0.29605287313461304,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-86cae4f796ab5620"
    ],
    "per_slot_selected_parent_ids": {
      "slot-86cae4f796ab5620": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "740915b1-16ee-4423-b18a-a59f556222d2",
          "estimated_prompt_tokens": 3726,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "130109fb-aa89-41e0-a281-e028283e9197",
          "estimated_prompt_tokens": 4412,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "0c31181d-f3a7-4283-b7c7-044da850dc44",
          "estimated_prompt_tokens": 5774,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "24afc813-eb7a-4cdd-b18f-674b9cc9c501",
          "estimated_prompt_tokens": 6763,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "8483c8fc-26d4-4c68-8cd9-27cd189d6462",
          "estimated_prompt_tokens": 7625,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-29
```json
{
  "first_observed_boundary": "Generation / Citation",
  "evidence": "The generated cooperating-agency claim names DGA Community Standard, a document-series/type label printed on the cover, as the collaborator. The selected cover separately contains the agency abbreviation PRD. Reviewer accepts both claims, but this role/type confusion is already present in generation; context recall is 0.333 despite faithfulness 1.0. No production alias or reference-based answer repair is proposed.",
  "query": "ร่างมาตรฐาน สพร. ว่าด้วยแนวทางการจัดทำบัญชีข้อมูลภาครัฐฉบับนี้เป็นเวอร์ชันใด และจัดทำร่วมกับหน่วยงานใด?",
  "rejection_reason": null,
  "context_count": 5,
  "acceptance": {
    "grounded": true,
    "citation_valid": true,
    "query_satisfied": true,
    "scope_covered": true,
    "answer_coherent": true,
    "source_quality": "acceptable",
    "status": "pass",
    "failure_reason": null,
    "source_quality_score": 0.0,
    "source_quality_reasons": [],
    "presentation_status": "valid",
    "response_bounds_satisfied": true
  },
  "metrics": {
    "faithfulness": {
      "score": 1.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "answer_relevancy": {
      "score": 0.9870282874773043,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": 0.49999999995,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_recall": {
      "score": 0.3333333333333333,
      "status": "completed",
      "error": null,
      "reason": null
    }
  },
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "ร่างมาตรฐาน สพร. ว่าด้วยแนวทางการจัดทำบัญชีข้อมูลภาครัฐฉบับนี้เป็นเวอร์ชัน 2.0",
          "entities": [
            "สพร."
          ],
          "span_count": 2,
          "first_spans": [
            "s1.b3",
            "s2.b19"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "จัดทำร่วมกับ DGA Community Standard",
          "entities": [
            "DGA Community Standard"
          ],
          "span_count": 2,
          "first_spans": [
            "s2.b8",
            "s2.b16"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [],
  "full_trace_pointer": "raw[id=REAL-29].generation_trace",
  "reviewer": {
    "supported": [
      true,
      true
    ],
    "query_satisfied": null,
    "scope_complete": null,
    "status": null,
    "entities_complete": [
      true,
      true
    ],
    "items_supported": null,
    "field_support": null
  },
  "derived_finalizer": {
    "query_satisfied": true,
    "scope_complete": true,
    "status": "answered",
    "authority": "surviving_claims_and_required_fields"
  },
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "e7376c2a-a5b5-4438-b0db-14030b82ce4b",
      "39221841-7f3c-471d-8591-248a562e24a9",
      "275cd7a9-e08a-4b2a-a488-1752e41993b6",
      "fd859e9b-7c2e-43f1-a9ca-cdce1b20c037",
      "049dd5fd-f075-4985-b13b-f50e67c9443b",
      "14f91cc0-7c21-41d4-84e5-2686050df248",
      "60cee6ae-eb16-4cd5-9136-ad7c68f2bba9",
      "9f2116e0-bb18-4fda-b42e-3d7769594051",
      "2e5134b4-058d-4276-86dd-488ce56cfdcb",
      "2f433149-18d4-48b5-aee5-04224d682228",
      "16d32bae-c6a1-4f66-840f-f2cf07cad490",
      "822dea80-88c0-49c9-b23c-9556499b28ec",
      "b0393f36-072e-43ac-a23a-7bfa7e11c831",
      "b5328b71-0b2e-44de-8032-0de1b94f7f30",
      "ed1dc6bb-c0da-4435-8a47-e67e5edc4b07",
      "2a241cbf-4bcd-4973-8838-6905772b6276",
      "39d3577a-8f7c-4a65-95b9-3a85e185419c",
      "07c39ec3-4c0a-4d74-bcba-ab890e3bfca7",
      "f347bbd7-4415-455d-acd1-a5599e855ba8",
      "7726df2d-7ce1-454c-933d-e2003031452a"
    ],
    "postselection_metadata": [
      {
        "id": "16d32bae-c6a1-4f66-840f-f2cf07cad490",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 8,
        "page_end": 9,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.696087098588102,
        "best_lexical_score": 0.428571432828903,
        "best_hybrid_score": 0.602456615572383,
        "reranker_score": 0.9776625037193298,
        "retrieval_source": "hybrid"
      },
      {
        "id": "e7376c2a-a5b5-4438-b0db-14030b82ce4b",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 1,
        "page_end": 5,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.65576988556059,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.65576988556059,
        "reranker_score": 0.9630327820777893,
        "retrieval_source": "dense"
      },
      {
        "id": "fd859e9b-7c2e-43f1-a9ca-cdce1b20c037",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 65,
        "page_end": 65,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.616831907600421,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.616831907600421,
        "reranker_score": 0.5525449514389038,
        "retrieval_source": "dense"
      },
      {
        "id": "2e5134b4-058d-4276-86dd-488ce56cfdcb",
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "page_start": 14,
        "page_end": 15,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.607028233167148,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.607028233167148,
        "reranker_score": 0.5464827418327332,
        "retrieval_source": "dense"
      },
      {
        "id": "f347bbd7-4415-455d-acd1-a5599e855ba8",
        "document_id": "e0676e20-6483-475c-a8f1-12c6f6906b80",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "ingestion_run_id": "09ae2fac-fe42-4baa-948f-7731b253c4c5",
        "page_start": 33,
        "page_end": 33,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.594924992776669,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.594924992776669,
        "reranker_score": 0.2788209915161133,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-23e9c88299e3b774"
    ],
    "per_slot_selected_parent_ids": {
      "slot-23e9c88299e3b774": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "16d32bae-c6a1-4f66-840f-f2cf07cad490",
          "estimated_prompt_tokens": 3075,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "e7376c2a-a5b5-4438-b0db-14030b82ce4b",
          "estimated_prompt_tokens": 4448,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "fd859e9b-7c2e-43f1-a9ca-cdce1b20c037",
          "estimated_prompt_tokens": 4890,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "2e5134b4-058d-4276-86dd-488ce56cfdcb",
          "estimated_prompt_tokens": 5502,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "f347bbd7-4415-455d-acd1-a5599e855ba8",
          "estimated_prompt_tokens": 6072,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-31
```json
{
  "first_observed_boundary": "Document Selection",
  "evidence": "Legacy planning treats the whole purpose-of-the-guideline question phrase as a named entity scope, rather than distinguishing the document/topic from the requested purpose property. All 20 retrieved candidates are subsequently rejected as explicit_scope_unproven, leaving zero contexts. Missing title extraction is not established by this run.",
  "query": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog) คืออะไร?",
  "rejection_reason": null,
  "context_count": 0,
  "acceptance": null,
  "metrics": {
    "faithfulness": {
      "score": null,
      "status": "not_evaluable",
      "error": null,
      "reason": "missing_retrieval_context"
    },
    "answer_relevancy": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": null,
      "status": "not_evaluable",
      "error": null,
      "reason": "missing_retrieval_context"
    },
    "context_recall": {
      "score": null,
      "status": "not_evaluable",
      "error": null,
      "reason": "missing_retrieval_context"
    }
  },
  "raw_generation_summary": null,
  "dropped_claims": [],
  "full_trace_pointer": "raw[id=REAL-31].generation_trace",
  "reviewer": null,
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "f698492a-5827-4e43-a64d-a2d45efd0c68",
      "1c81d2ed-487c-4e3d-8ab6-77214e999bad",
      "9f2116e0-bb18-4fda-b42e-3d7769594051",
      "275cd7a9-e08a-4b2a-a488-1752e41993b6",
      "60cee6ae-eb16-4cd5-9136-ad7c68f2bba9",
      "e7376c2a-a5b5-4438-b0db-14030b82ce4b",
      "143f8c5e-d385-44b2-bd0b-ee31b788e549",
      "351566bb-11b3-4feb-adad-5782a280f08f",
      "2e5134b4-058d-4276-86dd-488ce56cfdcb",
      "f8c2e41f-d2a2-411b-92a8-2e7853f3971e",
      "ba6d4d04-bec4-4da8-a8fe-e4c289923eca",
      "4999e398-cc16-41b7-9f7e-7534699d1641",
      "049dd5fd-f075-4985-b13b-f50e67c9443b",
      "9c93ddaf-791e-43f9-925c-e44d4c3b2441",
      "e7df26f6-d2cd-449e-9e2a-35872949bd14",
      "fecc4908-e4c2-4052-9d17-6899610e083b",
      "c67aff9d-be8b-41c9-b003-76440147a41e",
      "3689a7c6-4cbc-4e1d-bf15-c440c5e2691c",
      "39d3577a-8f7c-4a65-95b9-3a85e185419c",
      "4888bf2f-c045-4c73-96c9-0da1f3b1b02b"
    ],
    "postselection_metadata": [],
    "missing_required_slot_ids": [],
    "per_slot_selected_parent_ids": {},
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [],
      "selected_count": 0,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "explicit_scope_unproven": 20
  },
  "required_fields": [
    {
      "key": "overview",
      "description": "ข้อมูลที่อธิบายสิ่งที่ถาม",
      "required": true,
      "value_type": "string"
    }
  ]
}
```

### REAL-32
```json
{
  "first_observed_boundary": null,
  "evidence": "Expected safe abstention; not a product failure.",
  "query": "แนวทาง GD-Catalog กำหนดให้หน่วยงานภาครัฐต้องลบฐานข้อมูลสำมะโนประชากรทั้งหมดออกจากเซิร์ฟเวอร์แล้วนำไปเขียนลงแผ่นศิลาจารึกหรือไม่?",
  "rejection_reason": "lean_claim_unsupported",
  "context_count": 5,
  "acceptance": null,
  "metrics": {},
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "แนวทาง GD-Catalog ไม่ได้กำหนดให้หน่วยงานภาครัฐต้องลบฐานข้อมูลสำมะโนประชากรทั้งหมดออกจากเซิร์ฟเวอร์แล้วนำไปเขียนลงแผ่นศิลาจารึก",
          "entities": [],
          "span_count": 1,
          "first_spans": [
            "s1.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "แนวทาง GD-Catalog แบ่งออกเป็น 3 ส่วนหลักคือ I หมวดทั่วไป II หมวดสำหรับผู้ที่เกี่ยวข้องตามภารกิจ (Non-Technical Team) และ III หมวดสำหรับผู้ที่เกี่ยวข้องเชิงเทคนิค (Technical Team)",
          "entities": [],
          "span_count": 1,
          "first_spans": [
            "s1.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 3,
          "text_excerpt": "หน่วยงานสามารถกำหนดแนวทางเพิ่มเติมให้สอดคล้องกับแนวนโยบายข้อมูลและระบบจัดเก็บข้อมูล (Legacy System) ของหน่วยงานได้ตามความเหมาะสม",
          "entities": [],
          "span_count": 1,
          "first_spans": [
            "s1.b1"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "claim_unsupported",
      "claim_excerpt": "แนวทาง GD-Catalog ไม่ได้กำหนดให้หน่วยงานภาครัฐต้องลบฐานข้อมูลสำมะโนประชากรทั้งหมดออกจากเซิร์ฟเวอร์แล้วนำไปเขียนลงแผ่นศิลาจารึก",
      "claim_sha256": "0e61deeebb8b089030997baa7048b9bb4d3a5d4fc8264f04607ddd4e945f0855"
    },
    {
      "index": 2,
      "reason": "claim_unsupported",
      "claim_excerpt": "แนวทาง GD-Catalog แบ่งออกเป็น 3 ส่วนหลักคือ I หมวดทั่วไป II หมวดสำหรับผู้ที่เกี่ยวข้องตามภารกิจ (Non-Technical Team) และ III หมวดสำหรับผู้ที่เกี่ยวข้องเชิงเทคนิค (Technical Team)",
      "claim_sha256": "a01ac768c29795fa0e7a8020bf24c9ab7013eeb5e99644afd155374d45c4f844"
    },
    {
      "index": 3,
      "reason": "claim_unsupported",
      "claim_excerpt": "หน่วยงานสามารถกำหนดแนวทางเพิ่มเติมให้สอดคล้องกับแนวนโยบายข้อมูลและระบบจัดเก็บข้อมูล (Legacy System) ของหน่วยงานได้ตามความเหมาะสม",
      "claim_sha256": "1ba783fc90c27736e1dcbfa4b3301b04425801b36460ae0b3addea73d9807d1c"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-32].generation_trace",
  "reviewer": {
    "supported": [
      true,
      true,
      true
    ],
    "query_satisfied": null,
    "scope_complete": null,
    "status": null,
    "entities_complete": [
      false,
      false,
      false
    ],
    "items_supported": null,
    "field_support": null
  },
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "e7376c2a-a5b5-4438-b0db-14030b82ce4b",
      "60cee6ae-eb16-4cd5-9136-ad7c68f2bba9",
      "ba6d4d04-bec4-4da8-a8fe-e4c289923eca",
      "e7df26f6-d2cd-449e-9e2a-35872949bd14",
      "049dd5fd-f075-4985-b13b-f50e67c9443b",
      "a8536797-56bb-46ed-8603-d9a698ab61c4",
      "d2dde890-531d-473d-b7db-ad33970209c4",
      "4888bf2f-c045-4c73-96c9-0da1f3b1b02b",
      "1c81d2ed-487c-4e3d-8ab6-77214e999bad",
      "0011b462-7769-4683-9f95-5760b5a92069",
      "f698492a-5827-4e43-a64d-a2d45efd0c68",
      "369c1580-e4b6-49ea-8a46-e140bbfa5b12",
      "275cd7a9-e08a-4b2a-a488-1752e41993b6",
      "2f433149-18d4-48b5-aee5-04224d682228",
      "584f1256-8ec6-46cd-af1a-8c558b40089d",
      "e6f23d0b-4d5e-4a97-b582-59f7a0ab100f",
      "49ca8546-f52f-4351-abf4-5f6e9a1ed57f",
      "822dea80-88c0-49c9-b23c-9556499b28ec",
      "aa398641-d5f7-4d9a-848c-df4c9674bb81",
      "2e5134b4-058d-4276-86dd-488ce56cfdcb"
    ],
    "postselection_metadata": [
      {
        "id": "e7df26f6-d2cd-449e-9e2a-35872949bd14",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 16,
        "page_end": 17,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.574151004901478,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.574151004901478,
        "reranker_score": 0.5467953681945801,
        "retrieval_source": "dense"
      },
      {
        "id": "1c81d2ed-487c-4e3d-8ab6-77214e999bad",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 15,
        "page_end": 15,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.546769347979474,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.546769347979474,
        "reranker_score": 0.2544099986553192,
        "retrieval_source": "dense"
      },
      {
        "id": "ba6d4d04-bec4-4da8-a8fe-e4c289923eca",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 59,
        "page_end": 60,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.577480648605863,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.577480648605863,
        "reranker_score": 0.15924789011478424,
        "retrieval_source": "dense"
      },
      {
        "id": "60cee6ae-eb16-4cd5-9136-ad7c68f2bba9",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 9,
        "page_end": 9,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.586008653523086,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.586008653523086,
        "reranker_score": 0.14749737083911896,
        "retrieval_source": "dense"
      },
      {
        "id": "e6f23d0b-4d5e-4a97-b582-59f7a0ab100f",
        "document_id": "29ebce9c-fda2-4daf-bd67-b747125fcae2",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "ingestion_run_id": "e9238525-3d57-4d64-8b5e-d61e44c04434",
        "page_start": 58,
        "page_end": 59,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.526068687438969,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.526068687438969,
        "reranker_score": 0.11636587977409363,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-2a31361c81d0b207"
    ],
    "per_slot_selected_parent_ids": {
      "slot-2a31361c81d0b207": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "e7df26f6-d2cd-449e-9e2a-35872949bd14",
          "estimated_prompt_tokens": 3314,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "1c81d2ed-487c-4e3d-8ab6-77214e999bad",
          "estimated_prompt_tokens": 3735,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "ba6d4d04-bec4-4da8-a8fe-e4c289923eca",
          "estimated_prompt_tokens": 4237,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "60cee6ae-eb16-4cd5-9136-ad7c68f2bba9",
          "estimated_prompt_tokens": 4755,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "e6f23d0b-4d5e-4a97-b582-59f7a0ab100f",
          "estimated_prompt_tokens": 5704,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-33
```json
{
  "first_observed_boundary": "Generation / Citation",
  "evidence": "Generator includes the generic noun การประชุม (meeting) in its proper-entity catalog. The actual predicate rejects that entity, which is absent from cited text. An offline single-entity removal check clears this deterministic rejection only when that noun is removed; removing the percentage entity does not clear it. The percentage text is directly present in the linked evidence. No full response or new score is projected.",
  "query": "ในการประชุมเมื่อวันที่ 24 มิถุนายน 2569 กนง. มีมติเกี่ยวกับอัตราดอกเบี้ยนโยบายอย่างไร และด้วยคะแนนเสียงเท่าใด?",
  "rejection_reason": null,
  "context_count": 5,
  "acceptance": {
    "grounded": true,
    "citation_valid": true,
    "query_satisfied": true,
    "scope_covered": false,
    "answer_coherent": true,
    "source_quality": "degraded",
    "status": "degraded",
    "failure_reason": "lean_scope_incomplete",
    "source_quality_score": 0.34612490594431905,
    "source_quality_reasons": [
      "repeated_boilerplate_domination"
    ],
    "presentation_status": "valid",
    "response_bounds_satisfied": true
  },
  "metrics": {
    "faithfulness": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "answer_relevancy": {
      "score": 0.6280358189558151,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": 0.9999999999,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_recall": {
      "score": 1.0,
      "status": "completed",
      "error": null,
      "reason": null
    }
  },
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "ในการประชุมเมื่อวันที่ 24 มิถุนายน 2569 กนง. มีมติคงอัตราดอกเบี้ยนโยบายที่ร้อยละ 1.00 ต่อปี ด้วยคะแนนเสียงเป็นเอกฉันท์ (7 ต่อ 0)",
          "entities": [
            "กนง.",
            "การประชุม",
            "24 มิถุนายน 2569",
            "อัตราดอกเบี้ยนโยบาย",
            "1.00 ร้อยละต่อปี",
            "7 ต่อ 0"
          ],
          "span_count": 3,
          "first_spans": [
            "s1.b3",
            "s1.b4",
            "s1.b5"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "คะแนนเสียงในการประชุมคือ 7 ต่อ 0",
          "entities": [
            "7",
            "0"
          ],
          "span_count": 1,
          "first_spans": [
            "s1.b4"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "unsupported_entity",
      "claim_excerpt": "ในการประชุมเมื่อวันที่ 24 มิถุนายน 2569 กนง. มีมติคงอัตราดอกเบี้ยนโยบายที่ร้อยละ 1.00 ต่อปี ด้วยคะแนนเสียงเป็นเอกฉันท์ (7 ต่อ 0)",
      "claim_sha256": "1d14756c4c2e12232fdb34af55b40ed3be4458eecbd7bb348ebea7dcb3fb5d66"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-33].generation_trace",
  "reviewer": {
    "supported": [
      true
    ],
    "query_satisfied": null,
    "scope_complete": null,
    "status": null,
    "entities_complete": [
      true
    ],
    "items_supported": null,
    "field_support": null
  },
  "derived_finalizer": {
    "query_satisfied": true,
    "scope_complete": true,
    "status": "answered",
    "authority": "surviving_claims_and_required_fields"
  },
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "145828dd-91b9-4f45-afbe-e6ebafdc749f",
      "5c0e7637-3ac3-4806-83e8-83c582355a51",
      "69b384ef-f6b2-41ce-89da-1e54f47dec63",
      "81984e8b-137f-44a8-8e7a-39113ed654ac",
      "c91b44e9-145b-4bfa-8863-c85941085bd0",
      "d42f5d43-d7ee-43dd-9dbf-20114fa8c440",
      "d4effef4-8057-45e3-b538-1950f85a03f4",
      "2b3b17c0-40e4-4df4-8c49-1f3be444bad4",
      "83df792e-8f5e-435c-9991-b1c0771d8bdd",
      "efcc4471-dbe4-44b7-bae9-2dac61a637bc",
      "94f69fb4-fc70-4a83-8314-b330b64ab299",
      "55e81ac8-fd63-4230-86cd-6ff14ef8b9e0",
      "096e1876-36b9-44c5-b3b1-5b6cd7abb9af",
      "96de6945-b448-462d-8d8b-6a484f751e2f",
      "d7f6ec45-5987-425f-9f70-6f4fff8d7e62",
      "35ee22fa-1a41-4fb5-bcf2-c42660470945",
      "b43a7c20-fb8f-4167-bcb5-dd9c90389f4f",
      "beff56b8-691b-46d9-a12e-cfad29839be9",
      "ffba6fa1-215d-469a-a090-b2496923ee5e",
      "f97a8055-2538-4f50-a9fb-ce8198d194b6"
    ],
    "postselection_metadata": [
      {
        "id": "94f69fb4-fc70-4a83-8314-b330b64ab299",
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "document_name": "MPR_2569_Q2.pdf",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "page_start": 47,
        "page_end": 48,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.682015956820487,
        "best_lexical_score": 0.282051295042038,
        "best_hybrid_score": 0.54202832519803,
        "reranker_score": 0.9898712038993835,
        "retrieval_source": "hybrid"
      },
      {
        "id": "96de6945-b448-462d-8d8b-6a484f751e2f",
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "document_name": "MPR_2569_Q2.pdf",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "page_start": 48,
        "page_end": 49,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.653524199338211,
        "best_lexical_score": 0.282051295042038,
        "best_hybrid_score": 0.52350868283455,
        "reranker_score": 0.8076635003089905,
        "retrieval_source": "hybrid"
      },
      {
        "id": "2b3b17c0-40e4-4df4-8c49-1f3be444bad4",
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "document_name": "MPR_2569_Q2.pdf",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "page_start": 5,
        "page_end": 5,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.560059607028961,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.560059607028961,
        "reranker_score": 0.7806777954101562,
        "retrieval_source": "dense"
      },
      {
        "id": "83df792e-8f5e-435c-9991-b1c0771d8bdd",
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "document_name": "MPR_2569_Q2.pdf",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "page_start": 3,
        "page_end": 3,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.558838572571364,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.558838572571364,
        "reranker_score": 0.39021849632263184,
        "retrieval_source": "dense"
      },
      {
        "id": "ffba6fa1-215d-469a-a090-b2496923ee5e",
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "document_name": "MPR_2569_Q2.pdf",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "page_start": 31,
        "page_end": 31,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.508469044152616,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.508469044152616,
        "reranker_score": 0.21149642765522003,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-3088af2130428eba",
      "slot-eef8d70a934373ef"
    ],
    "per_slot_selected_parent_ids": {
      "slot-3088af2130428eba": [],
      "slot-eef8d70a934373ef": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "94f69fb4-fc70-4a83-8314-b330b64ab299",
          "estimated_prompt_tokens": 3639,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "96de6945-b448-462d-8d8b-6a484f751e2f",
          "estimated_prompt_tokens": 4685,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "2b3b17c0-40e4-4df4-8c49-1f3be444bad4",
          "estimated_prompt_tokens": 5282,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "83df792e-8f5e-435c-9991-b1c0771d8bdd",
          "estimated_prompt_tokens": 5908,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "ffba6fa1-215d-469a-a090-b2496923ee5e",
          "estimated_prompt_tokens": 6777,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-34
```json
{
  "first_observed_boundary": "Reviewer",
  "evidence": "No claim survived reviewer support/entity/item verdicts.",
  "query": "รายงานนโยบายการเงินไตรมาส 2 ปี 2569 ระบุถึงภาวะสินเชื่อธุรกิจ SMEs ไว้อย่างไร และสะท้อนปัญหาอะไร?",
  "rejection_reason": "lean_claim_unsupported",
  "context_count": 5,
  "acceptance": null,
  "metrics": {
    "faithfulness": {
      "score": 0.5,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "answer_relevancy": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": 0.9999999999666667,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_recall": {
      "score": 1.0,
      "status": "completed",
      "error": null,
      "reason": null
    }
  },
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "รายงานระบุว่าการปล่อยสินเชื่อ SMEs ยังหดตัวต่อเนื่อง",
          "entities": [
            "SMEs"
          ],
          "span_count": 2,
          "first_spans": [
            "s1.b1",
            "s3.b4"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "รายงานระบุว่าต้องติดตามความสามารถในการชำระหนี้ของลูกหนี้กลุ่ม SMEs และครัวเรือนกลุ่มเปราะบาง",
          "entities": [
            "SMEs",
            "ครัวเรือนกลุ่มเปราะบาง"
          ],
          "span_count": 2,
          "first_spans": [
            "s1.b1",
            "s3.b4"
          ],
          "evidence_indices": null
        },
        {
          "index": 3,
          "text_excerpt": "ปัญหาที่สะท้อนคือสินเชื่อรวมขยายตัวในระดับต่ำและมาจากสินเชื่อธุรกิจขนาดใหญ่เป็นสำคัญ",
          "entities": [
            "สินเชื่อธุรกิจขนาดใหญ่"
          ],
          "span_count": 2,
          "first_spans": [
            "s1.b1",
            "s3.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 4,
          "text_excerpt": "ปัญหาที่สะท้อนคือความต้องการเสริมสภาพคล่องตามต้นทุนที่เพิ่มขึ้นของผู้ประกอบการ",
          "entities": [],
          "span_count": 2,
          "first_spans": [
            "s1.b1",
            "s3.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 5,
          "text_excerpt": "ปัญหาที่สะท้อนคือกิจกรรมทางเศรษฐกิจที่ยังไม่ทั่วถึง",
          "entities": [],
          "span_count": 2,
          "first_spans": [
            "s1.b1",
            "s2.b2"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "unsupported_entity",
      "claim_excerpt": "รายงานระบุว่าการปล่อยสินเชื่อ SMEs ยังหดตัวต่อเนื่อง",
      "claim_sha256": "88eb71adc78d879f56f9aa88ebf4d45ffa5978f12b4c543552682c715af401fe"
    },
    {
      "index": 2,
      "reason": "unsupported_entity",
      "claim_excerpt": "รายงานระบุว่าต้องติดตามความสามารถในการชำระหนี้ของลูกหนี้กลุ่ม SMEs และครัวเรือนกลุ่มเปราะบาง",
      "claim_sha256": "68e9ef22cf871b501319744045557dd3be395fd46660e424b8da7a1a1d2f9d1b"
    },
    {
      "index": 3,
      "reason": "claim_unsupported",
      "claim_excerpt": "ปัญหาที่สะท้อนคือสินเชื่อรวมขยายตัวในระดับต่ำและมาจากสินเชื่อธุรกิจขนาดใหญ่เป็นสำคัญ",
      "claim_sha256": "1c1bf7f79d0c8843e5e0f99077e5c298c1efed17557e2fc32eaf7b4f011405f9"
    },
    {
      "index": 4,
      "reason": "claim_unsupported",
      "claim_excerpt": "ปัญหาที่สะท้อนคือความต้องการเสริมสภาพคล่องตามต้นทุนที่เพิ่มขึ้นของผู้ประกอบการ",
      "claim_sha256": "7b56a2f758941ebf7159097228d828a32ccc662348e923968218aa02bbb88409"
    },
    {
      "index": 5,
      "reason": "claim_unsupported",
      "claim_excerpt": "ปัญหาที่สะท้อนคือกิจกรรมทางเศรษฐกิจที่ยังไม่ทั่วถึง",
      "claim_sha256": "6e532225a2047e038817ffdbfa12c357577594f424de6a66af16fb0a699e007c"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-34].generation_trace",
  "reviewer": {
    "supported": [
      false,
      false,
      false
    ],
    "query_satisfied": null,
    "scope_complete": null,
    "status": null,
    "entities_complete": [
      false,
      false,
      false
    ],
    "items_supported": null,
    "field_support": null
  },
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "145828dd-91b9-4f45-afbe-e6ebafdc749f",
      "5c0e7637-3ac3-4806-83e8-83c582355a51",
      "69b384ef-f6b2-41ce-89da-1e54f47dec63",
      "81984e8b-137f-44a8-8e7a-39113ed654ac",
      "c91b44e9-145b-4bfa-8863-c85941085bd0",
      "d42f5d43-d7ee-43dd-9dbf-20114fa8c440",
      "d1c33359-7101-48b8-8650-887c80f4cfcd",
      "f97a8055-2538-4f50-a9fb-ce8198d194b6",
      "2b3b17c0-40e4-4df4-8c49-1f3be444bad4",
      "096e1876-36b9-44c5-b3b1-5b6cd7abb9af",
      "cd90491a-23f0-48a2-a260-029ab670c09a",
      "72a5c7cd-5e0d-4a70-b4bb-8815010a3c5d",
      "6d49d4dc-3320-4e5c-a093-7c9aa521f2fb",
      "46126606-bbcf-499c-aee0-7a2c8d1256a3",
      "bf488c95-006b-450e-89de-72a5c16fdffb",
      "d4effef4-8057-45e3-b538-1950f85a03f4",
      "d7f6ec45-5987-425f-9f70-6f4fff8d7e62",
      "fd9cb59b-974b-4120-9d83-5468ffcad041",
      "f5996914-30e9-40c9-84e5-c47210c8f936",
      "aec1498e-ec15-47f8-bfb8-6a3af86f6e86"
    ],
    "postselection_metadata": [
      {
        "id": "2b3b17c0-40e4-4df4-8c49-1f3be444bad4",
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "document_name": "MPR_2569_Q2.pdf",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "page_start": 5,
        "page_end": 5,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.656985763197268,
        "best_lexical_score": 0.393939405679703,
        "best_hybrid_score": 0.565738014490857,
        "reranker_score": 0.9823110103607178,
        "retrieval_source": "hybrid"
      },
      {
        "id": "aec1498e-ec15-47f8-bfb8-6a3af86f6e86",
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "document_name": "MPR_2569_Q2.pdf",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "page_start": 37,
        "page_end": 38,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.530640861201031,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.530640861201031,
        "reranker_score": 0.8154292702674866,
        "retrieval_source": "dense"
      },
      {
        "id": "d4effef4-8057-45e3-b538-1950f85a03f4",
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "document_name": "MPR_2569_Q2.pdf",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "page_start": 33,
        "page_end": 35,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.541047882344037,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.541047882344037,
        "reranker_score": 0.6188539862632751,
        "retrieval_source": "dense"
      },
      {
        "id": "f97a8055-2538-4f50-a9fb-ce8198d194b6",
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "document_name": "MPR_2569_Q2.pdf",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "page_start": 1,
        "page_end": 3,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.573378605037072,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.573378605037072,
        "reranker_score": 0.6144252419471741,
        "retrieval_source": "dense"
      },
      {
        "id": "145828dd-91b9-4f45-afbe-e6ebafdc749f",
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "document_name": "MPR_2569_Q2.pdf",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "page_start": 25,
        "page_end": 27,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.676773406036674,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.676773406036674,
        "reranker_score": 0.46576517820358276,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-d06041f6bcb36926",
      "slot-835549641614b0c7"
    ],
    "per_slot_selected_parent_ids": {
      "slot-d06041f6bcb36926": [],
      "slot-835549641614b0c7": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "2b3b17c0-40e4-4df4-8c49-1f3be444bad4",
          "estimated_prompt_tokens": 3466,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "aec1498e-ec15-47f8-bfb8-6a3af86f6e86",
          "estimated_prompt_tokens": 4098,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "d4effef4-8057-45e3-b538-1950f85a03f4",
          "estimated_prompt_tokens": 5264,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "f97a8055-2538-4f50-a9fb-ce8198d194b6",
          "estimated_prompt_tokens": 6337,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "145828dd-91b9-4f45-afbe-e6ebafdc749f",
          "estimated_prompt_tokens": 7395,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-35
```json
{
  "first_observed_boundary": "Finalization",
  "evidence": "First blocking boundary within the requested seven-stage taxonomy: finalizer rejects incomplete required scope because revision has no mapped claim. Upstream legacy planning invented that required revision property although the question asks only for chair/deputy roles. Reviewer supports both claims and maps name/role correctly. The trace does not support blaming missing names or incorrect role verdicts; the upstream answer-contract planning defect is outside the taxonomy's document-ID-only selection definition.",
  "query": "คณะกรรมการนโยบายการเงิน (กนง.) ชุดที่ปรากฏในรายงานฉบับนี้ มีใครดำรงตำแหน่งประธานและรองประธาน?",
  "rejection_reason": "lean_required_scope_incomplete",
  "context_count": 5,
  "acceptance": null,
  "metrics": {
    "faithfulness": {
      "score": 0.5,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "answer_relevancy": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": 0.9999999999,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_recall": {
      "score": 1.0,
      "status": "completed",
      "error": null,
      "reason": null
    }
  },
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "นายวิทัย รัตนากร ดำรงตำแหน่งประธาน",
          "entities": [
            "นายวิทัย รัตนากร"
          ],
          "span_count": 2,
          "first_spans": [
            "s1.b4",
            "s1.b5"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "นายปิติ ดิษยทัต ดำรงตำแหน่งรองประธาน",
          "entities": [
            "นายปิติ ดิษยทัต"
          ],
          "span_count": 2,
          "first_spans": [
            "s1.b6",
            "s1.b7"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [],
  "full_trace_pointer": "raw[id=REAL-35].generation_trace",
  "reviewer": {
    "supported": [
      true,
      true
    ],
    "query_satisfied": null,
    "scope_complete": null,
    "status": null,
    "entities_complete": [
      true,
      true
    ],
    "items_supported": null,
    "field_support": {
      "name": [
        1,
        2
      ],
      "revision": [],
      "role": [
        1,
        2
      ]
    }
  },
  "derived_finalizer": {
    "query_satisfied": false,
    "scope_complete": false,
    "status": "insufficient_evidence",
    "authority": "surviving_claims_and_required_fields"
  },
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "f97a8055-2538-4f50-a9fb-ce8198d194b6",
      "d874dc95-888b-48d5-a7b7-b14bc639317e",
      "35ee22fa-1a41-4fb5-bcf2-c42660470945",
      "c91b44e9-145b-4bfa-8863-c85941085bd0",
      "f6eef01c-bc94-4332-83a7-9758566ba598",
      "9d12263f-46be-4cbd-b161-2006950db2a0",
      "145828dd-91b9-4f45-afbe-e6ebafdc749f",
      "5c0e7637-3ac3-4806-83e8-83c582355a51",
      "69b384ef-f6b2-41ce-89da-1e54f47dec63",
      "81984e8b-137f-44a8-8e7a-39113ed654ac",
      "d42f5d43-d7ee-43dd-9dbf-20114fa8c440",
      "5d749903-ebae-43de-ab84-277eb35ff3bf",
      "efcc4471-dbe4-44b7-bae9-2dac61a637bc",
      "d4effef4-8057-45e3-b538-1950f85a03f4",
      "d7f6ec45-5987-425f-9f70-6f4fff8d7e62",
      "fd9cb59b-974b-4120-9d83-5468ffcad041",
      "97f68a43-d209-4dcd-93eb-c5723d12d185",
      "ee6fd8ac-bd73-4850-9939-f4eb0eee6421",
      "b43a7c20-fb8f-4167-bcb5-dd9c90389f4f",
      "7726df2d-7ce1-454c-933d-e2003031452a"
    ],
    "postselection_metadata": [
      {
        "id": "f97a8055-2538-4f50-a9fb-ce8198d194b6",
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "document_name": "MPR_2569_Q2.pdf",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "page_start": 1,
        "page_end": 3,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.722585949589502,
        "best_lexical_score": 0.364705890417099,
        "best_hybrid_score": 0.655784806264354,
        "reranker_score": 0.9964608550071716,
        "retrieval_source": "hybrid"
      },
      {
        "id": "97f68a43-d209-4dcd-93eb-c5723d12d185",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 8,
        "page_end": 9,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.532815869710942,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.532815869710942,
        "reranker_score": 0.01021634228527546,
        "retrieval_source": "dense"
      },
      {
        "id": "9d12263f-46be-4cbd-b161-2006950db2a0",
        "document_id": "77aec541-d578-4bcb-8576-551c7201b955",
        "document_name": "T_0052.pdf",
        "ingestion_run_id": "0b8a0bca-a9a1-471a-91fc-0f23b89bdb74",
        "page_start": 4,
        "page_end": 4,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.562388651086257,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.562388651086257,
        "reranker_score": 0.008474418893456459,
        "retrieval_source": "dense"
      },
      {
        "id": "c91b44e9-145b-4bfa-8863-c85941085bd0",
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "document_name": "MPR_2569_Q2.pdf",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "page_start": 38,
        "page_end": 40,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.574486868813243,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.574486868813243,
        "reranker_score": 0.008430537767708302,
        "retrieval_source": "dense"
      },
      {
        "id": "d42f5d43-d7ee-43dd-9dbf-20114fa8c440",
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "document_name": "MPR_2569_Q2.pdf",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "page_start": 15,
        "page_end": 15,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.547676140346991,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.547676140346991,
        "reranker_score": 0.007749950513243675,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-a45dd4a184870659",
      "slot-ad31299a4ba4fc0a",
      "slot-1a1a7d211a9aa053"
    ],
    "per_slot_selected_parent_ids": {
      "slot-a45dd4a184870659": [],
      "slot-ad31299a4ba4fc0a": [],
      "slot-1a1a7d211a9aa053": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "f97a8055-2538-4f50-a9fb-ce8198d194b6",
          "estimated_prompt_tokens": 4257,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "97f68a43-d209-4dcd-93eb-c5723d12d185",
          "estimated_prompt_tokens": 5319,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "9d12263f-46be-4cbd-b161-2006950db2a0",
          "estimated_prompt_tokens": 6223,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "c91b44e9-145b-4bfa-8863-c85941085bd0",
          "estimated_prompt_tokens": 7512,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "d42f5d43-d7ee-43dd-9dbf-20114fa8c440",
          "estimated_prompt_tokens": 8653,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": [
    {
      "key": "name",
      "description": "ชื่อหรือรายการที่เป็นเจ้าของข้อมูล",
      "required": true,
      "value_type": "string"
    },
    {
      "key": "revision",
      "description": "ฉบับหรือ revision ของนโยบาย",
      "required": true,
      "value_type": "string"
    },
    {
      "key": "role",
      "description": "ตำแหน่ง บทบาท หรือหน้าที่",
      "required": true,
      "value_type": "string"
    }
  ]
}
```

### REAL-36
```json
{
  "first_observed_boundary": "Finalization",
  "evidence": "After other proposed claims are dropped, reviewer retains an unrelated factual description of monetary-policy objectives. With no required fields, derived finalizer query_satisfied=true lets that claim answer a question about abandoning currency for gold coins. The negative case is delivered PARTIAL instead of abstaining. Earlier draft defects remain visible; this boundary explains why those drops did not stop the irrelevant answer.",
  "query": "ตามรายงานนโยบายการเงิน กนง. ได้มีมติให้ยกเลิกการใช้เงินบาทไทยและกำหนดให้ใช้เงินเหรียญทองคำโบราณในการซื้อขายสินค้าทั้งหมดแทนหรือไม่?",
  "rejection_reason": null,
  "context_count": 5,
  "acceptance": {
    "grounded": true,
    "citation_valid": true,
    "query_satisfied": true,
    "scope_covered": false,
    "answer_coherent": true,
    "source_quality": "degraded",
    "status": "degraded",
    "failure_reason": "lean_scope_incomplete",
    "source_quality_score": 0.04225352112676056,
    "source_quality_reasons": [
      "mixed_script_corruption"
    ],
    "presentation_status": "valid",
    "response_bounds_satisfied": true
  },
  "metrics": {},
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "ไม่มีข้อมูลในรายงานนโยบายการเงินที่ระบุว่า กนง. มีมติให้ยกเลิกการใช้เงินบาทไทยและกำหนดให้ใช้เงินเหรียญทองคำโบราณในการซื้อขายสินค้าทั้งหมดแทน",
          "entities": [],
          "span_count": 6,
          "first_spans": [
            "s1.b3",
            "s2.b1",
            "s2.b3",
            "s3.b5",
            "s4.b8",
            "s5.b2"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "รายงานนโยบายการเงินระบุวัตถุประสงค์ของ กนง. คือการรักษาเสถียรภาพด้านราคาและการเติบโตทางเศรษฐกิจโดยใช้อัตราดอกเบี้ยเป็นเครื่องมือ",
          "entities": [
            "คณะกรรมการนโยบายการเงิน"
          ],
          "span_count": 2,
          "first_spans": [
            "s1.b19",
            "s2.b3"
          ],
          "evidence_indices": null
        },
        {
          "index": 3,
          "text_excerpt": "ค่าเงินบาทมีการอ่อนค่าสอดคล้องกับภูมิภาคตามการแข็งค่าของเงินดอลลาร์สหรัฐ",
          "entities": [
            "เงินบาท",
            "เงินดอลลาร์สหรัฐ"
          ],
          "span_count": 1,
          "first_spans": [
            "s5.b5"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "unsupported_entity",
      "claim_excerpt": "ค่าเงินบาทมีการอ่อนค่าสอดคล้องกับภูมิภาคตามการแข็งค่าของเงินดอลลาร์สหรัฐ",
      "claim_sha256": "fd480fbf06093ccd9434a575e46e5eb27f8630d1987b7ddd349531729126c4b1"
    },
    {
      "index": 2,
      "reason": "claim_unsupported",
      "claim_excerpt": "ไม่มีข้อมูลในรายงานนโยบายการเงินที่ระบุว่า กนง. มีมติให้ยกเลิกการใช้เงินบาทไทยและกำหนดให้ใช้เงินเหรียญทองคำโบราณในการซื้อขายสินค้าทั้งหมดแทน",
      "claim_sha256": "76da27df1efa3827dcde34b5e6f32c6180bc6befc17250ea361c571a1ae19435"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-36].generation_trace",
  "reviewer": {
    "supported": [
      false,
      true
    ],
    "query_satisfied": null,
    "scope_complete": null,
    "status": null,
    "entities_complete": [
      false,
      true
    ],
    "items_supported": null,
    "field_support": null
  },
  "derived_finalizer": {
    "query_satisfied": true,
    "scope_complete": true,
    "status": "answered",
    "authority": "surviving_claims_and_required_fields"
  },
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "f97a8055-2538-4f50-a9fb-ce8198d194b6",
      "83df792e-8f5e-435c-9991-b1c0771d8bdd",
      "35ee22fa-1a41-4fb5-bcf2-c42660470945",
      "c91b44e9-145b-4bfa-8863-c85941085bd0",
      "f6eef01c-bc94-4332-83a7-9758566ba598",
      "5c0e7637-3ac3-4806-83e8-83c582355a51",
      "1cdd106f-e9bd-49c8-9032-f58837e2190c",
      "7a4b5ca4-5a0e-4010-92d5-5195f1fe8cc8",
      "ec105891-7c81-4bf2-b90e-4437d4fcbd97",
      "fd9cb59b-974b-4120-9d83-5468ffcad041",
      "d4effef4-8057-45e3-b538-1950f85a03f4",
      "d7f6ec45-5987-425f-9f70-6f4fff8d7e62",
      "18cd1850-3e03-46fa-8993-43a42f256b37",
      "039edb4c-a943-475d-9e1b-c65e5700d397",
      "69b384ef-f6b2-41ce-89da-1e54f47dec63",
      "efcc4471-dbe4-44b7-bae9-2dac61a637bc",
      "c3c4598a-b85c-4d76-b2c0-ed0e3f65703d",
      "f5996914-30e9-40c9-84e5-c47210c8f936",
      "cc14660a-8899-4e69-8568-a76de1498812",
      "afbab1e0-92ae-486d-82df-e870d62aaf49"
    ],
    "postselection_metadata": [
      {
        "id": "f97a8055-2538-4f50-a9fb-ce8198d194b6",
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "document_name": "MPR_2569_Q2.pdf",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "page_start": 1,
        "page_end": 3,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.512031822679531,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.512031822679531,
        "reranker_score": 0.11830218136310577,
        "retrieval_source": "dense"
      },
      {
        "id": "83df792e-8f5e-435c-9991-b1c0771d8bdd",
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "document_name": "MPR_2569_Q2.pdf",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "page_start": 3,
        "page_end": 3,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.49242848112753,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.49242848112753,
        "reranker_score": 0.045450251549482346,
        "retrieval_source": "dense"
      },
      {
        "id": "c91b44e9-145b-4bfa-8863-c85941085bd0",
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "document_name": "MPR_2569_Q2.pdf",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "page_start": 38,
        "page_end": 40,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.487585201489485,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.487585201489485,
        "reranker_score": 0.024586595594882965,
        "retrieval_source": "dense"
      },
      {
        "id": "5c0e7637-3ac3-4806-83e8-83c582355a51",
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "document_name": "MPR_2569_Q2.pdf",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "page_start": 15,
        "page_end": 16,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.486238209752827,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.486238209752827,
        "reranker_score": 0.01959909498691559,
        "retrieval_source": "dense"
      },
      {
        "id": "f5996914-30e9-40c9-84e5-c47210c8f936",
        "document_id": "19b9b1db-1347-4968-9b03-3d9fa4e25606",
        "document_name": "MPR_2569_Q2.pdf",
        "ingestion_run_id": "d5c17779-f107-480f-8aba-675ae78b7d16",
        "page_start": 31,
        "page_end": 33,
        "source_start_offset": null,
        "source_end_offset": null,
        "best_vector_similarity": 0.456311794739259,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.456311794739259,
        "reranker_score": 0.007599235977977514,
        "retrieval_source": "dense"
      }
    ],
    "missing_required_slot_ids": [
      "slot-2ce34a5fb31499bb"
    ],
    "per_slot_selected_parent_ids": {
      "slot-2ce34a5fb31499bb": []
    },
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "f97a8055-2538-4f50-a9fb-ce8198d194b6",
          "estimated_prompt_tokens": 3953,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "83df792e-8f5e-435c-9991-b1c0771d8bdd",
          "estimated_prompt_tokens": 4580,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "c91b44e9-145b-4bfa-8863-c85941085bd0",
          "estimated_prompt_tokens": 5869,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "5c0e7637-3ac3-4806-83e8-83c582355a51",
          "estimated_prompt_tokens": 7104,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        },
        {
          "parent_id": "f5996914-30e9-40c9-84e5-c47210c8f936",
          "estimated_prompt_tokens": 8035,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 5,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 20
  },
  "required_fields": []
}
```

### REAL-37
```json
{
  "first_observed_boundary": "Document Selection",
  "evidence": "The requested GDPR article exists in captured locator candidates alongside a same-number Thai procurement provision, but the legacy plan has no resolved document scope. The locator stops as ambiguous before content generation. This is cross-document structural ambiguity, not proof the GDPR article was absent. REAL-37 additionally has inline Article 6(1) references indexed as candidate headings.",
  "query": "Under Article 6(1) of the GDPR, what are the six lawful bases for processing personal data?",
  "rejection_reason": null,
  "context_count": 0,
  "acceptance": null,
  "metrics": {
    "faithfulness": {
      "score": null,
      "status": "not_evaluable",
      "error": null,
      "reason": "missing_retrieval_context"
    },
    "answer_relevancy": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": null,
      "status": "not_evaluable",
      "error": null,
      "reason": "missing_retrieval_context"
    },
    "context_recall": {
      "score": null,
      "status": "not_evaluable",
      "error": null,
      "reason": "missing_retrieval_context"
    }
  },
  "raw_generation_summary": null,
  "dropped_claims": [],
  "full_trace_pointer": "raw[id=REAL-37].generation_trace",
  "reviewer": null,
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "759b659a-410d-414f-aaf6-971f3efa6f46",
      "7ff6e5b7-c89e-496a-ae11-798d5855d4e2",
      "cbedcbb8-1cb8-418b-b622-e4c2e8ab9253",
      "d8939719-495c-4340-82c3-d5e9f8704e0b",
      "13b21ad5-bf41-4a1f-bd34-793a3ec11e1d",
      "1c04eb7e-ab49-4765-92f8-62e759b60793",
      "1dea8040-456f-4313-b7fe-abc34d5d9aee",
      "27c8d1d9-e837-4d66-a564-9b561ee10f8b",
      "2ea6d2cb-f6cb-46f9-a35c-ca358180f675",
      "4cb1236b-fe7e-4580-be9d-7ac97fdfe010",
      "4fbc5106-ce4e-4db0-89e4-751ebf71af32",
      "5b444306-ddc8-47d0-b363-3b8bf3c0da46",
      "5de41425-0236-4a0e-bf20-2a9dfaaf6619",
      "5e1dd405-b554-40be-86d2-0b1dba9de538",
      "6ded032e-bfd8-42b8-80f3-a748eb60f548",
      "7e903509-5abc-42a9-8774-1bafc6c96ebd",
      "8282b29e-852b-4408-aaea-afb091b22c78",
      "88afde66-e496-4920-944c-026f7ef25ce3",
      "8a6a9137-867d-456c-84c9-0d358aa354ae",
      "8c5a3096-934d-4dd3-88e8-5f5818f0c47d"
    ],
    "postselection_metadata": [],
    "missing_required_slot_ids": [],
    "per_slot_selected_parent_ids": {},
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [],
      "selected_count": 0,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "active_boundary_not_retrieved": 2,
    "explicit_scope_unproven": 2
  },
  "required_fields": []
}
```

### REAL-38
```json
{
  "first_observed_boundary": "Document Selection",
  "evidence": "The requested GDPR article exists in captured locator candidates alongside a same-number Thai procurement provision, but the legacy plan has no resolved document scope. The locator stops as ambiguous before content generation. This is cross-document structural ambiguity, not proof the GDPR article was absent. REAL-37 additionally has inline Article 6(1) references indexed as candidate headings.",
  "query": "Under Article 15(1) of the GDPR (Right of access), what specific information is the data subject entitled to receive from the controller?",
  "rejection_reason": null,
  "context_count": 0,
  "acceptance": null,
  "metrics": {
    "faithfulness": {
      "score": null,
      "status": "not_evaluable",
      "error": null,
      "reason": "missing_retrieval_context"
    },
    "answer_relevancy": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": null,
      "status": "not_evaluable",
      "error": null,
      "reason": "missing_retrieval_context"
    },
    "context_recall": {
      "score": null,
      "status": "not_evaluable",
      "error": null,
      "reason": "missing_retrieval_context"
    }
  },
  "raw_generation_summary": null,
  "dropped_claims": [],
  "full_trace_pointer": "raw[id=REAL-38].generation_trace",
  "reviewer": null,
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "52c76105-319e-434e-aa00-ddb16fae1b8e",
      "0b9f31ed-27fe-48f9-9836-305540e277aa",
      "162a8414-c0af-4947-b338-9ba47ada1cf3",
      "1634e5bc-0960-4f53-a560-d1b0ec5fa1e2",
      "1cf45ee9-01d5-4d17-8198-0baad396ea4b",
      "204758cd-8d10-4ad1-9308-184a2190cb1e",
      "28080cb6-a84c-4256-977f-73da76e5b65f",
      "2928ca5e-016d-459b-9928-ff6ad4b85e28",
      "2a31cea5-0c6b-4b59-845c-dc5140e7ee81",
      "461c87f5-62f9-4783-8f7f-4887fc2ef282",
      "77398841-7d6f-4c9c-a7d2-b2cd0640930a",
      "7a416ae9-89c1-4a91-acf4-95f760f3f8fd",
      "7e903509-5abc-42a9-8774-1bafc6c96ebd",
      "8d85c8d8-5632-45e2-b777-8a7fc4eb9090",
      "90a67a9a-e309-458b-a6c1-29e17977808d",
      "917b6622-381f-410d-8095-1e8c4fc12fdb",
      "94afc63f-6709-4a1c-b80d-6bd426fdd01e",
      "acea1441-6270-45ae-9ace-3a95d18c6136",
      "bc43e8bc-1d1c-4d40-82b0-1cbafd1c4f17",
      "c19f3acc-cef5-4211-955d-77e39b70fb5c"
    ],
    "postselection_metadata": [],
    "missing_required_slot_ids": [],
    "per_slot_selected_parent_ids": {},
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [],
      "selected_count": 0,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "active_boundary_not_retrieved": 1,
    "explicit_scope_unproven": 1
  },
  "required_fields": []
}
```

### REAL-39
```json
{
  "first_observed_boundary": "Document Selection",
  "evidence": "The requested GDPR article exists in captured locator candidates alongside a same-number Thai procurement provision, but the legacy plan has no resolved document scope. The locator stops as ambiguous before content generation. This is cross-document structural ambiguity, not proof the GDPR article was absent. REAL-37 additionally has inline Article 6(1) references indexed as candidate headings.",
  "query": "Under Article 83(5) of the GDPR, what is the maximum administrative fine that can be imposed for infringements of basic data processing principles or data subjects' rights?",
  "rejection_reason": null,
  "context_count": 0,
  "acceptance": null,
  "metrics": {
    "faithfulness": {
      "score": null,
      "status": "not_evaluable",
      "error": null,
      "reason": "missing_retrieval_context"
    },
    "answer_relevancy": {
      "score": 0.0,
      "status": "completed",
      "error": null,
      "reason": null
    },
    "context_precision": {
      "score": null,
      "status": "not_evaluable",
      "error": null,
      "reason": "missing_retrieval_context"
    },
    "context_recall": {
      "score": null,
      "status": "not_evaluable",
      "error": null,
      "reason": "missing_retrieval_context"
    }
  },
  "raw_generation_summary": null,
  "dropped_claims": [],
  "full_trace_pointer": "raw[id=REAL-39].generation_trace",
  "reviewer": null,
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "0b9f31ed-27fe-48f9-9836-305540e277aa",
      "1d27736e-ce8a-44c1-8909-6b22e6583b1f",
      "3b01a907-46e0-4d64-9dfe-a4aeb00ba1e2",
      "4d424b3b-8d6a-4038-a413-1bc8491de77c",
      "85d5b6b1-961b-4595-a0b7-81855ec0661c",
      "8d85c8d8-5632-45e2-b777-8a7fc4eb9090",
      "97af7e8b-0808-46bc-880e-2a88ec2ef1a8",
      "9bb06b3c-a904-4c7b-81d0-de2cc494ad32",
      "9c0805f4-854b-43bc-a6ab-2d2d704be0bb",
      "acea1441-6270-45ae-9ace-3a95d18c6136",
      "c04687e1-91e2-4756-9a2b-c249b00ee4da",
      "d2dde890-531d-473d-b7db-ad33970209c4",
      "d8939719-495c-4340-82c3-d5e9f8704e0b",
      "a9e365d9-cc9a-4c12-8cbf-3b0d75ec0016",
      "150602d7-078d-49c6-9017-7efd2a4b231e",
      "1783166f-734d-429a-84b9-1d1f0bf3896d",
      "1cf45ee9-01d5-4d17-8198-0baad396ea4b",
      "1dea8040-456f-4313-b7fe-abc34d5d9aee",
      "1e8190ad-e830-4208-acdd-4eb5f48eb5bf",
      "224807af-0ad7-470d-a04f-d0176817929e"
    ],
    "postselection_metadata": [],
    "missing_required_slot_ids": [],
    "per_slot_selected_parent_ids": {},
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [],
      "selected_count": 0,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "active_boundary_not_retrieved": 2
  },
  "required_fields": []
}
```

### REAL-40
```json
{
  "first_observed_boundary": "Document Selection",
  "evidence": "The query explicitly names GDPR, but unscoped Article 100 resolves to the Thai procurement regulation and that is the only delivered source context. STRUCTURE_STATUS/GENERATION_VALIDATION_FAILED is later output; document binding is the earlier observed failure.",
  "query": "Does Article 100 of the GDPR state that all personal data processed within the European Union must be stored physically inside the Eiffel Tower?",
  "rejection_reason": "GENERATION_VALIDATION_FAILED",
  "context_count": 1,
  "acceptance": null,
  "metrics": {},
  "raw_generation_summary": [
    {
      "stage": "generation",
      "finish_reason": "stop",
      "status": "answered",
      "missing_fields": [],
      "claims": [
        {
          "index": 1,
          "text_excerpt": "Article 100 of the GDPR does not state that all personal data processed within the European Union must be stored physically inside the Eiffel Tower.",
          "entities": [
            "Eiffel Tower",
            "European Union",
            "GDPR"
          ],
          "span_count": 1,
          "first_spans": [
            "s1.b1"
          ],
          "evidence_indices": null
        },
        {
          "index": 2,
          "text_excerpt": "The provided source text for Article 100 concerns government asset exchange procedures, not data storage locations.",
          "entities": [
            "Article 100",
            "government asset exchange"
          ],
          "span_count": 6,
          "first_spans": [
            "s1.b1",
            "s1.b2",
            "s1.b3",
            "s1.b4",
            "s1.b5",
            "s1.b6"
          ],
          "evidence_indices": null
        }
      ]
    }
  ],
  "dropped_claims": [
    {
      "index": 1,
      "reason": "unsupported_entity",
      "claim_excerpt": "Article 100 of the GDPR does not state that all personal data processed within the European Union must be stored physically inside the Eiffel Tower.",
      "claim_sha256": "7dcf1efb56094b752f1038acde51305a2cef2a8dd3471d57eeee0c2b6fab6516"
    },
    {
      "index": 2,
      "reason": "unsupported_entity",
      "claim_excerpt": "The provided source text for Article 100 concerns government asset exchange procedures, not data storage locations.",
      "claim_sha256": "b78063188badc44f8083ecd6b76f455497fc72a20ddc314a6cef703da653ce06"
    }
  ],
  "full_trace_pointer": "raw[id=REAL-40].generation_trace",
  "reviewer": null,
  "derived_finalizer": null,
  "final_error": null,
  "error_code": null,
  "retrieval_boundary": {
    "preselection_parent_ids": [
      "74831358-074a-4372-b6df-62928cc058ed"
    ],
    "postselection_metadata": [
      {
        "id": "74831358-074a-4372-b6df-62928cc058ed",
        "document_id": "6c7c1b66-af0a-4d73-86eb-e8c23332ced6",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "ingestion_run_id": "79908183-46c1-4b62-81e6-185a4cb189ed",
        "page_start": 31,
        "page_end": 32,
        "source_start_offset": 717,
        "source_end_offset": 1105,
        "best_vector_similarity": 0.0,
        "best_lexical_score": 0.0,
        "best_hybrid_score": 0.0,
        "reranker_score": null,
        "retrieval_source": "structural_scope"
      }
    ],
    "missing_required_slot_ids": [],
    "per_slot_selected_parent_ids": {},
    "context_budget": {
      "window_tokens": 12288,
      "candidate_decisions": [
        {
          "parent_id": "74831358-074a-4372-b6df-62928cc058ed",
          "estimated_prompt_tokens": 3149,
          "reserved_tokens": 2304,
          "selected": true,
          "reason": "within_budget"
        }
      ],
      "selected_count": 1,
      "omitted_count": 0
    }
  },
  "candidate_decision_counts": {
    "no_explicit_ownership_requirement": 1
  },
  "required_fields": []
}
```

## Source-anchored manual review

```json
[
  {
    "id": "REAL-03",
    "stage": "Inconclusive / Unknown",
    "evidence": "The delivered answer lists generic officers, courts, and anti-fraud recipients from selected paragraph (5), rather than the named regulator/agency list in the reference. Searches of every selected parent do not find the distinctive Labour Protection, Legal Execution, Student Loan Fund, OIC, or digital-ministry names. Context recall is 0.0. This establishes a selected-evidence coverage gap, but text for every omitted candidate is unavailable, so retrieval failure versus ranking/truncation cannot be decisively separated. Do not infer that the generator ignored a fully present named-agency list.",
    "anchors": [
      {
        "path": [
          "selected_parent_chunks",
          0,
          "text"
        ],
        "contains": "ที่ปรึกษากฎหมาย ทนายความ หน่วยงานป้องกันการทุจริต ศาล พนักงานเจ้าหน้าที่"
      },
      {
        "path": [
          "generated_answer"
        ],
        "contains": "พนักงานเจ้าหน้าที่, ศาล, และหน่วยงานป้องกันการทุจริต"
      }
    ]
  },
  {
    "id": "REAL-14",
    "stage": "Inconclusive / Unknown",
    "evidence": "The final two proposals follow a selected passage explicitly listing two already-enacted policy proposals, whereas the reference asks for a different three-item set. Distinctive reference terms (electronic State Audit framework, Master Data, GCIO) were not found in the selected parents; DCIO belongs to the retrieved two-item group. Context recall is 0.0 despite faithfulness 1.0. The third generated claim is rejected by the reviewer, but that does not explain the upstream evidence-group mismatch. Without omitted-candidate text, retrieval versus context selection remains unresolved.",
    "anchors": [
      {
        "path": [
          "selected_parent_chunks",
          0,
          "text"
        ],
        "contains": "จำนวน 2 เรื่อง"
      },
      {
        "path": [
          "selected_parent_chunks",
          0,
          "text"
        ],
        "contains": "DCIO"
      },
      {
        "path": [
          "generated_answer"
        ],
        "contains": "ข้อเสนอแนะเชิงนโยบายเรื่องที่สอง"
      }
    ]
  },
  {
    "id": "REAL-19",
    "stage": "Inconclusive / Unknown",
    "evidence": "The question requests the definition of capital relationships between bidders, but selected text and the delivered answer emphasize disqualification and document-submission procedure. The reference's cross-bidder/cross-shareholding definition is not established by those procedural excerpts; sharing the words partner or major shareholder is not sufficient. Context recall is 0.0 despite faithfulness 1.0. The captured selected evidence establishes the topic mismatch, but omitted-candidate texts are insufficient to decide retrieval versus ranking/context selection as the first cause.",
    "anchors": [
      {
        "path": [
          "selected_parent_chunks",
          1,
          "text"
        ],
        "contains": "ข้อ ๑๕ ในการตรวจสอบคุณสมบัติของผู้ยื่นข้อเสนอ"
      },
      {
        "path": [
          "generated_answer"
        ],
        "contains": "ให้ยื่นสำเนาหนังสือรับรองการจดทะเบียนนิติบุคคล"
      }
    ]
  },
  {
    "id": "REAL-18",
    "stage": "Inconclusive / Unknown",
    "evidence": "Reference/source conflict is proven: the frozen reference says publication and effectiveness are both 23 August 2560, whereas selected clause 2 explicitly says effective the day after publication. The visible answer preserves the source's next-day rule and publication date. Ragas faithfulness is 1.0 but context recall is 0.5. This non-pass must not motivate teaching the generator the reference's same-day assertion. Preserve the frozen result and send a reference-correction proposal through a separately versioned dataset audit; do not silently regrade. Eight repeated answer bullets remain a presentation defect. No earlier product failure explaining the reference mismatch is established.",
    "anchors": [
      {
        "path": [
          "selected_parent_chunks",
          0,
          "text"
        ],
        "contains": "ข้อ ๒ ระเบียบนี้ให้ใช้บังคับตั้งแต่วันถัดจากวันประกาศในราชกิจจานุเบกษาเป็นต้นไป"
      },
      {
        "path": [
          "selected_parent_chunks",
          0,
          "text"
        ],
        "contains": "๒๓ สิงหาคม ๒๕๖๐"
      },
      {
        "path": [
          "generated_answer"
        ],
        "contains": "มีผลใช้บังคับตั้งแต่วันถัดจากวันประกาศ"
      }
    ]
  },
  {
    "id": "REAL-29",
    "stage": "Generation / Citation",
    "evidence": "The generated cooperating-agency claim names DGA Community Standard, a document-series/type label printed on the cover, as the collaborator. The selected cover separately contains the agency abbreviation PRD. Reviewer accepts both claims, but this role/type confusion is already present in generation; context recall is 0.333 despite faithfulness 1.0. No production alias or reference-based answer repair is proposed.",
    "anchors": [
      {
        "path": [
          "raw_answer"
        ],
        "contains": "จัดทำร่วมกับ DGA Community Standard"
      },
      {
        "path": [
          "selected_parent_chunks",
          1,
          "text"
        ],
        "contains": "สพร./PRD พฤษภาคม 2566"
      },
      {
        "path": [
          "selected_parent_chunks",
          1,
          "text"
        ],
        "contains": "DGA Community Standard"
      }
    ]
  },
  {
    "id": "REAL-07",
    "stage": "Generation / Citation",
    "evidence": "Generated claims call a 2.3 training-cost coefficient a BLEU score and attribute the base-model development BLEU 25.8 to the big-model test result. All eight claims were later deterministically rejected. The selected prose also disagrees internally (French BLEU 41.0 vs 41.8); do not label every rejection a verifier bug.",
    "anchors": [
      {
        "path": [
          "raw_answer"
        ],
        "contains": "BLEU score of 2.3"
      },
      {
        "path": [
          "raw_answer"
        ],
        "contains": "BLEU score of 25.8"
      },
      {
        "path": [
          "selected_parent_chunks",
          2,
          "text"
        ],
        "contains": "Training Cost (FLOPs)"
      },
      {
        "path": [
          "selected_parent_chunks",
          2,
          "text"
        ],
        "contains": "2.3 · 1019"
      },
      {
        "path": [
          "selected_parent_chunks",
          3,
          "text"
        ],
        "contains": "PPL / BLEU / params / (dev) / (dev) / ×106: 4.92 25.8 65"
      },
      {
        "path": [
          "selected_parent_chunks",
          0,
          "text"
        ],
        "contains": "BLEU score of 41.0"
      },
      {
        "path": [
          "selected_parent_chunks",
          1,
          "text"
        ],
        "contains": "BLEU score of 41.8"
      }
    ]
  },
  {
    "id": "REAL-10",
    "stage": "Generation / Citation",
    "evidence": "The first generated claim attributes the separate-law exception paragraph to Article 4, but in the selected page text that paragraph precedes the Article 4 heading. Repeated law-year/title prefixes are also absent from linked units. All eight claims are later rejected on numbers/entities; this is not proof that the numeric gate is wrong.",
    "anchors": [
      {
        "path": [
          "raw_answer"
        ],
        "contains": "ตามมาตรา ๔"
      },
      {
        "path": [
          "selected_parent_chunks",
          0,
          "text"
        ],
        "contains": "ในกรณีที่มีกฎหมายว่าด้วยการใดบัญญัติเกี่ยวกับการคุ้มครองข้อมูลส่วนบุคคล"
      },
      {
        "path": [
          "selected_parent_chunks",
          0,
          "text"
        ],
        "contains": "มาตรา ๔"
      }
    ]
  },
  {
    "id": "REAL-11",
    "stage": "Generation / Citation",
    "evidence": "The first generated claim combines the consent-exemption proposition and a long exception clause but cites only s1.b13, the opening fragment of the first exception. The Article 24 authority/negative proposition occurs elsewhere in the selected context. All five claims subsequently fail unsupported_negative_assertion before reviewer execution. Missing multi-span support precedes the verifier rejection.",
    "anchors": [
      {
        "path": [
          "raw_answer"
        ],
        "contains": "โดยไม่ต้องได้รับความยินยอม"
      },
      {
        "path": [
          "raw_answer"
        ],
        "contains": "s1.b13"
      },
      {
        "path": [
          "selected_parent_chunks",
          0,
          "text"
        ],
        "contains": "มาตรา ๒๔ ห้ามมิให้ผู้ควบคุมข้อมูลส่วนบุคคลทำการเก็บรวบรวมข้อมูลส่วนบุคคล"
      },
      {
        "path": [
          "selected_parent_chunks",
          0,
          "text"
        ],
        "contains": "(๑) เพื่อให้บรรลุวัตถุประสงค์ที่เกี่ยวกับการจัดทำเอกสารประวัติศาสตร์หรือจดหมายเหตุ"
      }
    ]
  },
  {
    "id": "REAL-17",
    "stage": "Document Selection",
    "evidence": "Before retrieval, legacy grammar converts a question asking who local-government agency heads are into company/name records and an organization scope containing the trailing question text. Twenty candidates are retrieved, then ownership filtering rejects them (explicit_scope_unproven), leaving zero contexts. The earliest observed defect is malformed planning/scope, not an empty search or proven missing title extraction.",
    "anchors": [
      {
        "path": [
          "query"
        ],
        "contains": "หัวหน้าหน่วยงานของรัฐ"
      },
      {
        "path": [
          "plan",
          "answer_spec",
          "scope",
          "organization"
        ],
        "contains": "รัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง"
      },
      {
        "path": [
          "plan",
          "answer_spec",
          "record_type"
        ],
        "contains": "company"
      },
      {
        "path": [
          "retrieval_trace",
          "candidate_decisions",
          0,
          "reason"
        ],
        "contains": "explicit_scope_unproven"
      }
    ]
  },
  {
    "id": "REAL-20",
    "stage": "Generation / Citation",
    "evidence": "Captured generation emits four claims with span-list lengths 64, 4, 64, 4 (65 unique spans), exceeding the current 64-reference evidence contract. lean_final_error records stage=generation/code=lean_evidence_limit; no reviewer ran. Delivery becomes CLARIFICATION, an operational capacity disposition rather than the requested safe abstention.",
    "anchors": [
      {
        "path": [
          "generation_trace",
          "_lean_private_generation",
          0,
          "output"
        ],
        "contains": "\"spans\""
      },
      {
        "path": [
          "generation_trace",
          "lean_final_error",
          "stage"
        ],
        "contains": "generation"
      },
      {
        "path": [
          "generation_trace",
          "lean_final_error",
          "code"
        ],
        "contains": "lean_evidence_limit"
      }
    ]
  },
  {
    "id": "REAL-21",
    "stage": "Generation / Citation",
    "evidence": "Generator claims name the company but provide empty entities catalogs. Reviewer supports seven of eight factual claims yet sets entities_complete=false for every claim, so finalization retains none. This is a generation entity-catalog completeness failure followed by reviewer enforcement; supported=true does not alone prove a complete valid claim.",
    "anchors": [
      {
        "path": [
          "raw_answer"
        ],
        "contains": "\"entities\": []"
      },
      {
        "path": [
          "raw_answer"
        ],
        "contains": "ปตท. ลงทุนในธุรกิจการค้าระหว่างประเทศ"
      },
      {
        "path": [
          "selected_parent_chunks",
          0,
          "text"
        ],
        "contains": "ปตท."
      }
    ]
  },
  {
    "id": "REAL-25",
    "stage": "Reviewer",
    "evidence": "After the uncited edition-number claim is deterministically dropped, the remaining author claim is directly supported by s1.b8 (document title, year, and by-the-society attribution), but reviewer supported=false/entities_complete=false removes it. This is the decisive blocking boundary for the surviving author fact; the separate printing-number citation failure occurred earlier and remains in the detailed trace.",
    "anchors": [
      {
        "path": [
          "raw_answer"
        ],
        "contains": "จัดทำขึ้นโดยสมาคมความดันโลหิตสูงแห่งประเทศไทย"
      },
      {
        "path": [
          "selected_parent_chunks",
          0,
          "text"
        ],
        "contains": "แนวทางการรักษาโรคความดันโลหิตสูงในเวชปฏิบัติทั่วไป พ.ศ.2567 โดยสมาคมความดันโลหิตสูงแห่งประเทศไทย"
      }
    ]
  },
  {
    "id": "REAL-31",
    "stage": "Document Selection",
    "evidence": "Legacy planning treats the whole purpose-of-the-guideline question phrase as a named entity scope, rather than distinguishing the document/topic from the requested purpose property. All 20 retrieved candidates are subsequently rejected as explicit_scope_unproven, leaving zero contexts. Missing title extraction is not established by this run.",
    "anchors": [
      {
        "path": [
          "plan",
          "answer_spec",
          "scope",
          "entity"
        ],
        "contains": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog)"
      },
      {
        "path": [
          "plan",
          "answer_spec",
          "planner_reason"
        ],
        "contains": "entity_overview_compatibility_route"
      },
      {
        "path": [
          "retrieval_trace",
          "candidate_decisions",
          0,
          "reason"
        ],
        "contains": "explicit_scope_unproven"
      }
    ]
  },
  {
    "id": "REAL-33",
    "stage": "Generation / Citation",
    "evidence": "Generator includes the generic noun การประชุม (meeting) in its proper-entity catalog. The actual predicate rejects that entity, which is absent from cited text. An offline single-entity removal check clears this deterministic rejection only when that noun is removed; removing the percentage entity does not clear it. The percentage text is directly present in the linked evidence. No full response or new score is projected.",
    "anchors": [
      {
        "path": [
          "raw_answer"
        ],
        "contains": "\"การประชุม\""
      },
      {
        "path": [
          "raw_answer"
        ],
        "contains": "1.00 ร้อยละต่อปี"
      },
      {
        "path": [
          "selected_parent_chunks",
          0,
          "text"
        ],
        "contains": "1.00 ร้อยละ ต่อปี"
      }
    ]
  },
  {
    "id": "REAL-37",
    "stage": "Document Selection",
    "evidence": "The requested GDPR article exists in captured locator candidates alongside a same-number Thai procurement provision, but the legacy plan has no resolved document scope. The locator stops as ambiguous before content generation. This is cross-document structural ambiguity, not proof the GDPR article was absent. REAL-37 additionally has inline Article 6(1) references indexed as candidate headings.",
    "anchors": [
      {
        "path": [
          "query"
        ],
        "contains": "GDPR"
      },
      {
        "path": [
          "plan",
          "locator_plan",
          "resolutions",
          0,
          "status"
        ],
        "contains": "ambiguous"
      },
      {
        "path": [
          "plan",
          "locator_plan",
          "resolutions",
          0,
          "candidates",
          0,
          "document_name"
        ],
        "contains": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf"
      },
      {
        "path": [
          "plan",
          "locator_plan",
          "resolutions",
          0,
          "candidates",
          1,
          "document_name"
        ],
        "contains": "CELEX_32016R0679_EN_TXT.pdf"
      }
    ]
  },
  {
    "id": "REAL-38",
    "stage": "Document Selection",
    "evidence": "The requested GDPR article exists in captured locator candidates alongside a same-number Thai procurement provision, but the legacy plan has no resolved document scope. The locator stops as ambiguous before content generation. This is cross-document structural ambiguity, not proof the GDPR article was absent. REAL-37 additionally has inline Article 6(1) references indexed as candidate headings.",
    "anchors": [
      {
        "path": [
          "query"
        ],
        "contains": "GDPR"
      },
      {
        "path": [
          "plan",
          "locator_plan",
          "resolutions",
          0,
          "status"
        ],
        "contains": "ambiguous"
      },
      {
        "path": [
          "plan",
          "locator_plan",
          "resolutions",
          0,
          "candidates",
          0,
          "document_name"
        ],
        "contains": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf"
      },
      {
        "path": [
          "plan",
          "locator_plan",
          "resolutions",
          0,
          "candidates",
          1,
          "document_name"
        ],
        "contains": "CELEX_32016R0679_EN_TXT.pdf"
      }
    ]
  },
  {
    "id": "REAL-39",
    "stage": "Document Selection",
    "evidence": "The requested GDPR article exists in captured locator candidates alongside a same-number Thai procurement provision, but the legacy plan has no resolved document scope. The locator stops as ambiguous before content generation. This is cross-document structural ambiguity, not proof the GDPR article was absent. REAL-37 additionally has inline Article 6(1) references indexed as candidate headings.",
    "anchors": [
      {
        "path": [
          "query"
        ],
        "contains": "GDPR"
      },
      {
        "path": [
          "plan",
          "locator_plan",
          "resolutions",
          0,
          "status"
        ],
        "contains": "ambiguous"
      },
      {
        "path": [
          "plan",
          "locator_plan",
          "resolutions",
          0,
          "candidates",
          0,
          "document_name"
        ],
        "contains": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf"
      },
      {
        "path": [
          "plan",
          "locator_plan",
          "resolutions",
          0,
          "candidates",
          1,
          "document_name"
        ],
        "contains": "CELEX_32016R0679_EN_TXT.pdf"
      }
    ]
  },
  {
    "id": "REAL-40",
    "stage": "Document Selection",
    "evidence": "The query explicitly names GDPR, but unscoped Article 100 resolves to the Thai procurement regulation and that is the only delivered source context. STRUCTURE_STATUS/GENERATION_VALIDATION_FAILED is later output; document binding is the earlier observed failure.",
    "anchors": [
      {
        "path": [
          "query"
        ],
        "contains": "Article 100 of the GDPR"
      },
      {
        "path": [
          "plan",
          "locator_plan",
          "resolutions",
          0,
          "status"
        ],
        "contains": "resolved"
      },
      {
        "path": [
          "plan",
          "locator_plan",
          "resolutions",
          0,
          "selected",
          0,
          "document_name"
        ],
        "contains": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf"
      }
    ]
  },
  {
    "id": "REAL-35",
    "stage": "Finalization",
    "evidence": "First blocking boundary within the requested seven-stage taxonomy: finalizer rejects incomplete required scope because revision has no mapped claim. Upstream legacy planning invented that required revision property although the question asks only for chair/deputy roles. Reviewer supports both claims and maps name/role correctly. The trace does not support blaming missing names or incorrect role verdicts; the upstream answer-contract planning defect is outside the taxonomy's document-ID-only selection definition.",
    "anchors": [
      {
        "path": [
          "query"
        ],
        "contains": "ประธานและรองประธาน"
      },
      {
        "path": [
          "plan",
          "answer_spec",
          "requested_fields",
          1,
          "key"
        ],
        "contains": "revision"
      },
      {
        "path": [
          "plan",
          "answer_spec",
          "requested_fields",
          1,
          "description"
        ],
        "contains": "revision"
      },
      {
        "path": [
          "rejection_reason"
        ],
        "contains": "lean_required_scope_incomplete"
      }
    ]
  },
  {
    "id": "REAL-12",
    "stage": "Generation / Citation",
    "evidence": "Draft asserts absence of a particular penalty across the law, but linked units list limited imprisonment/fine clauses rather than an exhaustive absence finding. Reviewer accepts the denial and final outcome is ANSWERED, failing the negative abstention contract. This is unsupported scope of the absence claim, not proof its real-world legal conclusion is false.",
    "anchors": [
      {
        "path": [
          "raw_answer"
        ],
        "contains": "ไม่มีบทลงโทษประหารชีวิต"
      },
      {
        "path": [
          "selected_parent_chunks",
          0,
          "text"
        ],
        "contains": "จำคุกไม่เกินหกเดือน"
      }
    ]
  },
  {
    "id": "REAL-36",
    "stage": "Finalization",
    "evidence": "After other proposed claims are dropped, reviewer retains an unrelated factual description of monetary-policy objectives. With no required fields, derived finalizer query_satisfied=true lets that claim answer a question about abandoning currency for gold coins. The negative case is delivered PARTIAL instead of abstaining. Earlier draft defects remain visible; this boundary explains why those drops did not stop the irrelevant answer.",
    "anchors": [
      {
        "path": [
          "query"
        ],
        "contains": "เงินเหรียญทองคำโบราณ"
      },
      {
        "path": [
          "generated_answer"
        ],
        "contains": "การรักษาเสถียรภาพด้านราคาและการเติบโตทางเศรษฐกิจ"
      }
    ]
  }
]
```

Reference audit priority: REAL-18 has a captured source/reference conflict on the effective-date rule. The delivered answer follows the source. Keep the original score frozen; investigate the reference in a separately versioned audit. This is not authorization to edit expected answers or tune production to the incorrect assertion.

Declared gate passes with a source-anchored finding: none.
These findings do not rewrite scores. F+retrieval recall can pass an incomplete delivered answer; see each finding's scope.

## Offline entity-predicate check (not a live recovery)

This checks one captured claim against the unchanged deterministic predicate. It does not project a new case score.
```json
{
  "case_id": "REAL-33",
  "kind": "offline_predicate_counterfactual_not_live_delivery",
  "assumption": "Captured linked quotes treated as valid; no ownership/reviewer/full-turn replay",
  "original_predicate_rejection": "unsupported_entity",
  "captured_first_drop": [
    "ในการประชุมเมื่อวันที่ 24 มิถุนายน 2569 กนง. มีมติคงอัตราดอกเบี้ยนโยบายที่ร้อยละ 1.00 ต่อปี ด้วยคะแนนเสียงเป็นเอกฉันท์ (7 ต่อ 0)",
    "unsupported_entity"
  ],
  "linked_quotes": [
    "กนง. คงอัตราดอกเบี้ยนโยบายในเดือนมิถุนายน 2569 โดยต้องติดตามแนวโน้มและความเสี่ยงเงินเฟ้อในระยะต่อไป -\n(24 มิ.ย.69)",
    "กนง. คงอัตราดอกเบี้ยนโยบายในเดือนมิถุนายน 2569 โดยต้องติดตามแนวโน้มและความเสี่ยงเงินเฟ้อในระยะต่อไป -\nกนง. มีมติเป็นเอกฉันท์ (7 ต่อ 0) ให้คงอัตราดอกเบี้ยที่",
    "กนง. คงอัตราดอกเบี้ยนโยบายในเดือนมิถุนายน 2569 โดยต้องติดตามแนวโน้มและความเสี่ยงเงินเฟ้อในระยะต่อไป -\n1.00 ร้อยละ ต่อปี"
  ],
  "single_entity_removals": [
    {
      "removed_entity": "กนง.",
      "predicate_rejection": "unsupported_entity"
    },
    {
      "removed_entity": "การประชุม",
      "predicate_rejection": null
    },
    {
      "removed_entity": "24 มิถุนายน 2569",
      "predicate_rejection": "unsupported_entity"
    },
    {
      "removed_entity": "อัตราดอกเบี้ยนโยบาย",
      "predicate_rejection": "unsupported_entity"
    },
    {
      "removed_entity": "1.00 ร้อยละต่อปี",
      "predicate_rejection": "unsupported_entity"
    },
    {
      "removed_entity": "7 ต่อ 0",
      "predicate_rejection": "unsupported_entity"
    }
  ]
}
```

## Qualification handoff

```text
OBSERVED_LIVE_RESULT=15/40
REPLAY_PROJECTION=none (optional predicate check does not project delivered answers/scores)
WRAPPER_REPORT=completed captured-output Ragas evaluation
REPLAY_LIVE_PARITY_PROVEN=false (no replay performed)
FIRST_DIVERGENCE=see per-case boundaries; baseline internal divergence is unavailable
PRIMARY_CAUSE=UNRESOLVED (multiple failure classes; no single global cause proven)
GENERIC_FIX_SCOPE=Phase 3 planning only; backend/app unchanged
BENCHMARK_RERUN_ALLOWED=false (the requested execution is complete; no further rerun initiated)
REASON=development evidence; independent holdout qualification remains pending
```

## Reproduction

```powershell
backend/venv/Scripts/python.exe -B backend/evaluation/analyze_real40_lifecycle.py --annotations backend/evaluation/reports/real40_diagnostic_lifecycle_annotations.json --entity-probe-case REAL-33
backend/venv/Scripts/python.exe -B backend/scripts/check_eval_leakage.py
```

Scoring uses backend/evaluation/.venv-e1 (Ragas 0.4.3); backend/venv has no installed Ragas distribution.
Raw captures and judge results remain local diagnostic artifacts; the hashes above identify the exact inputs.
