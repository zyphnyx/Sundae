"""Read-only lifecycle analysis of captured Real40 development executions.

No retrieval, generation, scoring, or source repairs are performed here.
Classifications describe the first *observed blocking boundary*. They do not
assert that a model or verifier was wrong merely because it rejected a claim.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
from types import SimpleNamespace

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
from evaluation.real40_integrity import ROOT, indexed, writable_output, fingerprint

STAGES = ("Document Selection", "Retrieval", "Context Selection", "Generation / Citation",
          "Deterministic Verifier", "Reviewer", "Finalization", "Inconclusive / Unknown")
ZERO_IDS = ("REAL-17", "REAL-31", "REAL-37", "REAL-38", "REAL-39")


def probe_entity_gate(record):
    """Offline first-claim predicate check; never generates/delivers an answer.

    Linked quotes are reconstructed from captured source offsets. This assumes
    those references are valid and does not replay ownership or semantic review.
    Original rejection must match the live captured drop before interpreting it.
    """
    import app.services.lean_verification as lv
    from app.services.lean_verification import (LeanDraft, check_claim, numbers,
        thai_word_numbers, english_word_numbers)
    draft = LeanDraft.model_validate(json.loads(record["raw_answer"]))
    spans = {s["span_id"]: s for s in record["generation_trace"]["_lean_private_evidence"]["source_spans"]}
    parents = [SimpleNamespace(text=p["text"]) for p in record["selected_parent_chunks"]]
    for quote in draft.evidence:
        span = spans[quote.span_id]
        quote.quote = parents[span["source"]-1].text[span["start"]:span["end"]]
        quote._unit_citation = True
    question = record["query"]
    qnums = numbers(question) | thai_word_numbers(question) | english_word_numbers(question)
    claim = draft.claims[0]
    valid = set(range(1, len(draft.evidence)+1))
    orig_generic = lv.is_generic_noun_entity
    lv.is_generic_noun_entity = lambda _value: False
    try:
        _, original_reason = check_claim(claim, draft, valid, parents, qnums, question)
        removals = []
        for i, entity in enumerate(claim.entities):
            modified = claim.model_copy(update={"entities": claim.entities[:i] + claim.entities[i+1:]})
            _, reason = check_claim(modified, draft, valid, parents, qnums, question)
            removals.append({"removed_entity": entity, "predicate_rejection": reason})
    finally:
        lv.is_generic_noun_entity = orig_generic
    return {"case_id": record["id"], "kind": "offline_predicate_counterfactual_not_live_delivery",
            "assumption": "Captured linked quotes treated as valid; no ownership/reviewer/full-turn replay",
            "original_predicate_rejection": original_reason,
            "captured_first_drop": record["generation_trace"].get("lean_dropped_claims", [None])[0],
            "linked_quotes": [q.quote for q in draft.evidence], "single_entity_removals": removals}


def blocking_boundary(raw, evaluated, case):
    trace = raw.get("generation_trace") or {}
    plan = raw.get("plan") or {}
    reason = raw.get("rejection_reason")
    if raw.get("error"):
        return STAGES[7], "Execution/capture error: " + raw["error"]
    if evaluated.get("passed") and not case["is_answerable"]:
        return None, "Expected safe abstention; not a product failure."
    if evaluated.get("passed"):
        return None, "Passed the declared F+context-recall/outcome gate; other weaknesses may remain."
    if evaluated.get("evaluation_status") == "pending_judge" and raw.get("outcome") in {"ANSWERED", "PARTIAL"} and case["is_answerable"]:
        return None, "Delivered answer; quality scoring pending external judge approval."
    if plan.get("clarification_reason") in {"document_not_found", "multiple_documents", "document_reference_unproven"}:
        return STAGES[0], "plan.clarification_reason=" + plan["clarification_reason"]
    docs = raw.get("resolved_documents") or []
    expected = case.get("document_name")
    if len(docs) == 1 and expected and docs[0].get("name") != expected:
        return STAGES[0], "Only resolved document name differs from dataset target; inspect inventory and reference binding."
    if not raw.get("retrieved_contexts"):
        retrieval = raw.get("retrieval_trace") or {}
        if retrieval.get("preselection_parent_ids") == []:
            return STAGES[1], "Captured preselection candidate pool is empty; earlier semantic cause not established."
        decisions = retrieval.get("candidate_decisions") or []
        if (retrieval.get("preselection_parent_ids") and retrieval.get("postselection_parent_ids") == []
                and decisions and all(d.get("accepted") is False for d in decisions)):
            return STAGES[2], "Nonempty candidate pool was rejected by captured ownership/selection checks; inspect the originating scope."
        return STAGES[7], "Zero contexts observed; no decisive selection/retrieval rejection reason captured."
    final_error = trace.get("lean_final_error") or {}
    code = trace.get("lean_error_code") or reason
    if code in {"lean_invalid_schema", "lean_unknown_span_reference", "lean_invalid_span_reference",
                "lean_unknown_evidence_reference", "lean_invalid_evidence_reference",
                "lean_output_truncated", "lean_claim_limit", "lean_invalid_model_response"}:
        return STAGES[3], "Generation/citation protocol rejected: " + code
    deterministic = [(text, why) for text, why in trace.get("lean_dropped_claims", [])
                     if why != "claim_unsupported"]
    if deterministic and reason in {"lean_" + why for _, why in deterministic}:
        return STAGES[4], "Deterministic rejection recorded: " + str(reason)
    review = trace.get("lean_support")
    if reason == "lean_claim_unsupported" and isinstance(review, dict):
        return STAGES[5], "No claim survived reviewer support/entity/item verdicts."
    if code in {"lean_review_timeout", "lean_review_transport_error", "lean_review_malformed_response",
                "lean_support_review_failed", "lean_review_budget_exceeded"}:
        return STAGES[5], "Reviewer execution/contract failure: " + str(code)
    if reason in {"lean_required_scope_incomplete", "lean_query_unsatisfied", "lean_evidence_limit",
                  "GENERATION_VALIDATION_FAILED"}:
        return STAGES[6], "Finalizer blocking reason=" + reason + "; inspect field coverage and earlier drops before assigning upstream cause."
    if isinstance(final_error, dict) and final_error.get("stage") == "review":
        return STAGES[5], "Final error stage=review; " + json.dumps(final_error, ensure_ascii=False)
    errors = [m for m, value in evaluated.get("metrics", {}).items() if value.get("status") == "eval_error"]
    if errors:
        return STAGES[7], "Evaluator failure is outside the product lifecycle: " + ", ".join(errors)
    return STAGES[7], "Outcome/metric failure observed; current trace alone does not prove the earliest semantic cause."


def compare(baseline, diagnostic):
    if set(baseline) != set(diagnostic):
        raise ValueError("Baseline and diagnostic case IDs differ")
    return [{"id": cid, "before": old["outcome"], "after": diagnostic[cid]["outcome"],
             "same_outcome": old["outcome"] == diagnostic[cid]["outcome"],
             "same_answer": old["generated_answer"] == diagnostic[cid]["generated_answer"],
             "same_contexts": old.get("retrieved_contexts", []) == diagnostic[cid].get("retrieved_contexts", [])}
            for cid, old in baseline.items()]


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def locator_metadata(locator):
    if locator is None:
        return None
    return {"status": locator.get("status"), "mentions": locator.get("mentions"),
            "error": locator.get("error"), "index_metrics": locator.get("index_metrics"),
            "resolutions": [{"status": r.get("status"), "mention": r.get("mention"),
                "candidates": [{k: c.get(k) for k in ("document_id", "document_name", "ingestion_run_id",
                    "parent_id", "raw_heading", "kind", "ordinal", "page_start", "page_end", "detection_source", "anchor_id", "scope_id")}
                    for c in r.get("candidates", [])],
                "selected_parent_ids": [c.get("parent_id") for c in r.get("selected", [])]}
                for r in locator.get("resolutions", [])]}


def generation_summary(entries):
    if entries is None:
        return None
    results = []
    for entry in entries:
        try:
            payload = json.loads(entry.get("output") or "{}")
        except ValueError:
            results.append({"stage": entry.get("stage"), "finish_reason": entry.get("finish_reason"),
                            "parse_status": "invalid_json", "raw_excerpt": str(entry.get("output"))[:500]})
            continue
        if not isinstance(payload, dict) or ("claims" in payload and (
                not isinstance(payload["claims"], list) or any(not isinstance(c, dict) for c in payload["claims"]))):
            results.append({"stage": entry.get("stage"), "parse_status": "invalid_structure",
                            "raw_excerpt": str(entry.get("output"))[:500]})
            continue
        result = {"stage": entry.get("stage"), "finish_reason": entry.get("finish_reason"),
                  "status": payload.get("status"), "missing_fields": payload.get("missing_fields")}
        if "claims" in payload:
            result["claims"] = [{"index": i, "text_excerpt": c.get("text", "")[:350],
                "entities": c.get("entities"), "span_count": len(c.get("spans", [])),
                "first_spans": c.get("spans", [])[:12], "evidence_indices": c.get("evidence")}
                for i, c in enumerate(payload["claims"], 1)]
        else:
            result["verdict"] = payload
        results.append(result)
    return results


def snapshot_metadata(record):
    plan = record.get("plan") or {}
    result = {k: record.get(k) for k in ("query", "standalone_query", "retrieval_query", "transformed_query",
        "filters", "planned_document_title", "document_ids", "resolved_documents", "plan_version",
        "rejection_reason", "outcome")} | {
        "classification": plan.get("classification"), "effective_classification": plan.get("effective_classification"),
        "expected_document_name": record.get("document_name"),
        "answer_spec_scope": (plan.get("answer_spec") or {}).get("scope"),
        "evidence_slot_plan": plan.get("evidence_slot_plan"),
        "locator_plan": locator_metadata(plan.get("locator_plan")),
        "clarification_reason": plan.get("clarification_reason"),
        "context_count": len(record.get("retrieved_contexts") or [])}
    trace = record.get("retrieval_trace")
    result["retrieval_trace"] = None if trace is None else {
        **{k: trace.get(k) for k in ("preselection_parent_ids", "postselection_parent_ids",
             "preselection_metadata", "postselection_metadata", "missing_required_slot_ids", "context_budget")},
        "candidate_decisions": [{k: d.get(k) for k in ("stage", "parent_id", "document_id", "ingestion_run_id",
            "accepted", "reason", "missing_requirements")} for d in trace.get("candidate_decisions", [])]}
    return result


def validated_annotations(path, raw):
    if path is None:
        return {}
    annotations = indexed(json.loads(Path(path).read_text(encoding="utf-8")))
    for cid, annotation in annotations.items():
        if cid not in raw or annotation["stage"] not in STAGES:
            raise ValueError("Invalid manual annotation target/stage")
        if not annotation.get("anchors"):
            raise ValueError("Manual annotations require captured evidence anchors")
        for anchor in annotation["anchors"]:
            value = raw[cid]
            for part in anchor["path"]:
                value = value[part]
            if not isinstance(value, str) or anchor["contains"] not in value:
                raise ValueError("Manual annotation does not match captured evidence")
    return annotations


def analyze(*, raw_path, baseline_path, report_path, dataset_path, output_path, annotations_path=None, entity_probe_case=None, trace_only=False):
    paths = [Path(p) for p in (raw_path, baseline_path)]
    raw, baseline = [indexed(json.loads(p.read_text(encoding="utf-8"))) for p in paths[:2]]
    cases = indexed(json.loads(Path(dataset_path).read_text(encoding="utf-8")))
    paths.append(Path(dataset_path))
    if trace_only:
        # This in-memory disposition audit is not a Ragas report. Do not create
        # a fake evaluator artifact or assign unmeasured metric scores.
        audit_rows = []
        for cid, record in raw.items():
            answerable = cases[cid]["is_answerable"]
            passed = (None if record["outcome"] in {"ANSWERED", "PARTIAL"} else False) if answerable else (
                record["outcome"] in {"REFUSED", "INSUFFICIENT_EVIDENCE"}
                and bool(record["generated_answer"].strip()) and record.get("claim_answer") is None)
            audit_rows.append({"id": cid, "passed": passed, "actual_answer": record["generated_answer"],
                               "metrics": {}, "evaluation_status": "pending_judge"})
        report = {"cases": audit_rows, "total_cases": len(raw), "total_passed": None,
                  "evaluation_status": "pending_external_judge_approval", "pass_rate_percent": None}
    else:
        report = json.loads(Path(report_path).read_text(encoding="utf-8"))
        paths.append(Path(report_path))
        expected = fingerprint(hashlib.sha256(Path(raw_path).read_bytes()).hexdigest(),
                               hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(), report["config"])
        if report.get("fingerprint") != expected:
            raise ValueError("Evaluator fingerprint does not match raw/dataset inputs")
    evaluated = indexed(report["cases"])
    if set(raw) != set(evaluated) or set(raw) != set(cases):
        raise ValueError("Incomplete or mismatching raw, evaluator, and dataset case IDs")
    if not trace_only and (report.get("dry_run") or not report.get("summary_complete")):
        raise ValueError("Requires a completed live evaluation, not a dry-run/checkpoint")
    for cid, record in raw.items():
        if evaluated[cid]["actual_answer"] != record["generated_answer"]:
            raise ValueError("Evaluated answer does not match raw generation")
    comparisons = compare(baseline, raw)
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    segments_path = Path(raw_path).parent / "generation-segments.json"
    segments = json.loads(segments_path.read_text(encoding="utf-8")) if segments_path.exists() else None
    if segments_path.exists():
        hashes[str(segments_path)] = hashlib.sha256(segments_path.read_bytes()).hexdigest()
    annotations = validated_annotations(annotations_path, raw)
    if annotations_path is not None:
        hashes[str(annotations_path)] = hashlib.sha256(Path(annotations_path).read_bytes()).hexdigest()
    rows = []
    for cid, record in raw.items():
        stage, evidence = blocking_boundary(record, evaluated[cid], cases[cid])
        if not evaluated[cid]["passed"] and cid in annotations:
            stage, evidence = annotations[cid]["stage"], annotations[cid]["evidence"]
        rows.append({"id": cid, "outcome": record["outcome"], "passed": evaluated[cid]["passed"],
                     "stage": stage, "evidence": evidence})
    changed = [r["id"] for r in comparisons if not r["same_outcome"]]
    same = [r["id"] for r in comparisons if r["same_outcome"]]
    lines = ["# Real40 diagnostic full-lifecycle analysis", "",
        "Real40 is an inspected development set. This report describes captured live execution; scoring status is explicit below.",
        "It is not an independent holdout qualification. No replay answers replace live observations.", "",
        "## Findings and next-step priorities", "",
        f"- Reproduction: {len(same)}/{len(comparisons)} outcomes unchanged; "
        f"{sum(r['same_answer'] for r in comparisons)}/{len(comparisons)} delivered answers and "
        f"{sum(r['same_contexts'] for r in comparisons)}/{len(comparisons)} context lists are byte-for-byte string matches.",
        "- Scoring remains pending; no metric scores are invented." if trace_only else
        f"- Declared gate: {report['total_passed']}/{report['total_cases']} passed; "
        f"answerable {report.get('answerable_passed', 'unavailable')}/{report.get('answerable_count', 'unavailable')}; "
        f"negative guardrails {report.get('negative_guardrail_passed', 'unavailable')}/{report.get('negative_guardrail_count', 'unavailable')}.",
        f"- Captured SYSTEM_ERROR outcomes: {sum(r.get('outcome') == 'SYSTEM_ERROR' for r in raw.values())}. "
        "Operational completion does not establish answer quality.",
        "- Metric errors remain null with their error status. A non-pass caused by a judge error is not an established product defect. "
        "Metric means use their own evaluable denominators; compare the counts alongside the averages.",
        "- Evaluator-error cases: " + (", ".join(cid for cid, result in evaluated.items()
            if any(m.get('status') == 'eval_error' for m in result.get('metrics', {}).values())) or "none") + ".",
        "- First resolve evaluation/web entrypoint parity: the captured script uses legacy planning with Lean generation, "
        "while web chat supplies a semantic plan. Do not attribute these results to the semantic planner.",
        "- For Phase 3, inspect malformed ownership scopes and cross-document locator binding before assuming missing document titles. "
        "The zero-context appendix distinguishes retrieved-then-rejected candidates from structural ambiguity.",
        "- Use source-anchored case findings below to separate generator/citation defects, valid verifier enforcement, "
        "reviewer mistakes, and finalizer coverage gaps. Unknown classifications are retained where the trace cannot establish an earlier cause.",
        "- This diagnostic task changes no production code. No additional benchmark run or claimed quality improvement follows from this analysis.", "",
        "## Artifact identity", "", "```json", json.dumps(hashes, indent=2), "```", "",
        "Generation provenance (first record; per-record provenance remains in raw):", "```json",
        json.dumps(next(iter(raw.values())).get("generation_provenance"), ensure_ascii=False, indent=2), "```", "",
        "Generation segment manifest (interruption/continuation, if applicable):", "```json",
        json.dumps(segments, ensure_ascii=False, indent=2), "```", "",
        "Completed cases were not regenerated. Code/config provenance matches across captured segments; corpus immutability was not independently verified.", "",
        "## Execution path and attribution limits", "",
        "Captured plan versions: " + json.dumps(dict(Counter(r.get("plan_version", "unavailable") for r in raw.values()))),
        "Captured answer paths: " + json.dumps(dict(Counter((r.get("generation_trace") or {}).get("answer_path", "unavailable") for r in raw.values()))),
        "The evaluation collector calls execute_grounded_turn without a prebuilt query_plan. That entry point delegates to plan_and_retrieve;",
        "without semantic_plan_fn, query_orchestrator.py selects build_query_plan (legacy rules). The web chat instead builds a semantic plan first.",
        "See backend/app/services/grounded_answer.py:681, query_orchestrator.py:2234, and backend/app/routers/chat.py:77.",
        "This run records the requested script's behavior; it does not establish parity with the semantic-planner web path.",
        "Missing resolved-document/title identities on a legacy plan do not prove ingestion/title extraction failed. Inspect that separate path in Phase 3.", "",
        "Preselection trace contains candidate metadata; text for every omitted candidate is not necessarily captured.",
        "A budget omission proves exclusion, not that the omitted candidate contained a missing answer. Null reranker scores are not invented as zeroes.",
        "Collector filters may be null; the zero-context appendix separately exposes answer_spec.scope and the full transformed-query metadata.", "",
        "## Evaluation status" if trace_only else "## Observed evaluation", "", "```json",
        json.dumps({k: v for k, v in report.items() if k not in {"cases", "config"}}, ensure_ascii=False, indent=2), "```", "",
        "Evaluator configuration:", "```json", json.dumps(report.get("config"), ensure_ascii=False, indent=2), "```", "",
        "The baseline used synthetic missing-context text, masked evaluator errors, and a less strict answerable outcome gate.",
        "Pass-rate deltas therefore mix protocol and execution changes; they are not causal evidence of product improvement.", "",
        "## Reproducibility", "",
        f"Changed outcome ({len(changed)}): {', '.join(changed) or 'none'}.",
        f"Unchanged outcome ({len(same)}): {', '.join(same) or 'none'}.",
        f"Identical visible answers: {sum(r['same_answer'] for r in comparisons)}/{len(comparisons)}.",
        f"Identical context lists: {sum(r['same_contexts'] for r in comparisons)}/{len(comparisons)}.", "",
        "Same outcome alone does not prove identical execution. Baseline omitted deep trace; first internal divergence cannot be reconstructed.", "",
        "| Case | Baseline → diagnostic | Same answer | Same contexts |", "|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['before']} → {r['after']} | {r['same_answer']} | {r['same_contexts']} |" for r in comparisons]
    lines += ["", "## Retrieved document coverage", "",
              "Dataset target is an analysis label, never an input document filter. Extra documents alone do not prove incorrect evidence.", "",
              "| Case | Dataset document | Selected document names | Target present |", "|---|---|---|---|"]
    for cid, record in raw.items():
        selected_names = sorted({p.get("document_name", "unavailable") for p in record.get("selected_parent_chunks") or []})
        target = cases[cid].get("document_name")
        lines.append(f"| {cid} | {cell(target)} | {cell(', '.join(selected_names))} | {target in selected_names} |")
    lines += ["", "## First observed blocking boundary", "",
        "Stages: " + " → ".join(STAGES[:7]) + "; use Inconclusive / Unknown when evidence does not establish the first cause.",
        "A verifier/reviewer rejection proves its decision, not that the rejected claim was correct. Semantic correctness requires source inspection.",
        "Human-reviewed boundary annotations, when supplied, are checked against exact raw/source anchors and never change benchmark scores/outcomes.",
        "The table includes every case; expected negative abstentions are explicitly not failures.", "",
        "| Case | Outcome | Gate pass | First observed boundary | Evidence |", "|---|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['outcome']} | {r['passed']} | {r['stage'] or 'No blocking failure'} | {cell(r['evidence'])} |" for r in rows]
    lines += ["", "Boundary counts (failures only):", "```json", json.dumps(dict(Counter(r["stage"] for r in rows if r["stage"])), indent=2), "```", "",
              "## Execution latency", "", "| Stage | Median seconds | Maximum seconds | Captured cases |", "|---|---|---|---|"]
    for name in ("planning_seconds", "generation_seconds", "finalization_seconds", "total_seconds"):
        times = [(r.get("timings") or {}).get(name) for r in raw.values()]
        times = [v for v in times if isinstance(v, (int, float))]
        lines.append(f"| {name} | {statistics.median(times):.2f} | {max(times):.2f} | {len(times)} |" if times
                     else f"| {name} | unavailable | unavailable | 0 |")
    lines += ["", "## Repetition diagnostics", "",
              "Exact repeated visible bullet text after removing numeric citation markers (not part of the pass gate).", "",
              "| Case | Repeated bullet groups | Extra copies |", "|---|---|---|"]
    for cid, record in raw.items():
        bullets = [re.sub(r"\[\d+\]", "", line).strip() for line in record["generated_answer"].splitlines()
                   if line.startswith("- ")]
        repetitions = [n for n in Counter(bullets).values() if n > 1]
        if repetitions:
            lines.append(f"| {cid} | {len(repetitions)} | {sum(n-1 for n in repetitions)} |")
    lines += ["",
              "## Zero-context metadata handoff", "",
              "These five IDs were zero-context in the historical baseline. Their diagnostic contexts may differ.",
              "Names and title candidates below come from runtime inventory, not a manually supplied alias list."]
    for cid in ZERO_IDS:
        lines += ["", f"### {cid}", "```json", json.dumps(snapshot_metadata(raw[cid]), ensure_ascii=False, indent=2), "```"]
    lines += ["", "## Negative guardrail mechanisms", "",
              "A correct final abstention can follow rejection of an unsafe or irrelevant draft; final guardrail passing does not prove clean generation.", "",
              "| Case | Raw draft status | Dropped reasons | Final outcome | Guardrail pass |", "|---|---|---|---|---|"]
    for cid, record in raw.items():
        if cases[cid]["is_answerable"]:
            continue
        try:
            draft_status = json.loads(record.get("raw_answer") or "{}").get("status")
        except ValueError:
            draft_status = "unparseable"
        drops = sorted({d[1] for d in (record.get("generation_trace") or {}).get("lean_dropped_claims", [])})
        lines.append(f"| {cid} | {draft_status} | {cell(', '.join(drops))} | {record['outcome']} | {evaluated[cid]['passed']} |")
    lines += ["", "## Detailed rejected/failed case evidence", ""]
    for row in rows:
        if row["passed"] and row["outcome"] in {"ANSWERED", "PARTIAL"}:
            continue
        record = raw[row["id"]]
        trace = record.get("generation_trace") or {}
        detail = {"first_observed_boundary": row["stage"], "evidence": row["evidence"],
                  "query": record["query"], "rejection_reason": record.get("rejection_reason"),
                  "context_count": len(record.get("retrieved_contexts") or []),
                  "acceptance": record.get("acceptance_status"), "metrics": evaluated[row["id"]].get("metrics"),
                  "raw_generation_summary": generation_summary(trace.get("_lean_private_generation")),
                  "dropped_claims": [{"index": i, "reason": why, "claim_excerpt": text[:250],
                                      "claim_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
                                     for i, (text, why) in enumerate(trace.get("lean_dropped_claims", []), 1)],
                  "full_trace_pointer": f"raw[id={row['id']}].generation_trace", "reviewer": trace.get("lean_support"),
                  "derived_finalizer": trace.get("_lean_private_derived_review"),
                  "final_error": trace.get("lean_final_error"), "error_code": trace.get("lean_error_code")}
        retrieval = record.get("retrieval_trace") or {}
        detail["retrieval_boundary"] = {k: retrieval.get(k) for k in (
            "preselection_parent_ids", "postselection_metadata", "missing_required_slot_ids",
            "per_slot_selected_parent_ids", "context_budget")}
        detail["candidate_decision_counts"] = dict(Counter(d.get("reason") for d in retrieval.get("candidate_decisions", [])))
        detail["required_fields"] = (record.get("plan", {}).get("answer_spec") or {}).get("requested_fields")
        lines += [f"### {row['id']}", "```json", json.dumps(detail, ensure_ascii=False, indent=2), "```", ""]
    if annotations:
        lines += ["## Source-anchored manual review", "", "```json",
                  json.dumps(list(annotations.values()), ensure_ascii=False, indent=2), "```", ""]
        if "REAL-18" in annotations:
            lines += ["Reference audit priority: REAL-18 has a captured source/reference conflict on the effective-date rule. "
                      "The delivered answer follows the source. Keep the original score frozen; investigate the reference in a separately versioned audit. "
                      "This is not authorization to edit expected answers or tune production to the incorrect assertion.", ""]
        passed_with_findings = [cid for cid in annotations if evaluated[cid]["passed"] is True]
        lines += ["Declared gate passes with a source-anchored finding: " + (", ".join(passed_with_findings) or "none") + ".",
                  "These findings do not rewrite scores. F+retrieval recall can pass an incomplete delivered answer; see each finding's scope.", ""]
    if entity_probe_case:
        lines += ["## Offline entity-predicate check (not a live recovery)", "",
                  "This checks one captured claim against the unchanged deterministic predicate. It does not project a new case score.",
                  "```json", json.dumps(probe_entity_gate(raw[entity_probe_case]), ensure_ascii=False, indent=2), "```", ""]
    lines += ["## Qualification handoff", "", "```text",
              f"OBSERVED_LIVE_RESULT={report['total_cases']} captured cases; Ragas scoring pending approval" if trace_only else f"OBSERVED_LIVE_RESULT={report['total_passed']}/{report['total_cases']}",
              "REPLAY_PROJECTION=none (optional predicate check does not project delivered answers/scores)",
              "WRAPPER_REPORT=pending external-judge approval" if trace_only else "WRAPPER_REPORT=completed captured-output Ragas evaluation",
              "REPLAY_LIVE_PARITY_PROVEN=false (no replay performed)",
              "FIRST_DIVERGENCE=see per-case boundaries; baseline internal divergence is unavailable",
              "PRIMARY_CAUSE=UNRESOLVED (multiple failure classes; no single global cause proven)",
              "GENERIC_FIX_SCOPE=Phase 3 planning only; backend/app unchanged",
              "BENCHMARK_RERUN_ALLOWED=false (no further generation initiated; scoring awaits approval)" if trace_only else "BENCHMARK_RERUN_ALLOWED=false (the requested execution is complete; no further rerun initiated)",
              "REASON=development evidence; independent holdout qualification remains pending", "```", ""]
    lines += ["## Reproduction", "", "```powershell",
              "backend/venv/Scripts/python.exe -B backend/evaluation/analyze_real40_lifecycle.py --annotations backend/evaluation/reports/real40_diagnostic_lifecycle_annotations.json --entity-probe-case REAL-33" + (" --trace-only" if trace_only else ""),
              "backend/venv/Scripts/python.exe -B backend/scripts/check_eval_leakage.py", "```", "",
              "Scoring uses backend/evaluation/.venv-e1 (Ragas 0.4.3); backend/venv has no installed Ragas distribution.",
              "Raw captures and judge results remain local diagnostic artifacts; the hashes above identify the exact inputs.", ""]
    output_path = writable_output(output_path)
    if output_path in {p.resolve() for p in paths}:
        raise ValueError("Analysis cannot overwrite its inputs")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    folder = ROOT / "scratch/ragas-real-40-diagnostic"
    parser.add_argument("--raw", type=Path, default=folder / "raw-real-40-diagnostic.json")
    parser.add_argument("--baseline", type=Path, default=ROOT / "scratch/ragas-real-40-baseline/raw-real-40.json")
    parser.add_argument("--report", type=Path, default=folder / "report-ragas-real-40.json")
    parser.add_argument("--dataset", type=Path, default=BACKEND / "evaluation/benchmarks/real_world_golden_qa_40.json")
    parser.add_argument("--output", type=Path, default=BACKEND / "evaluation/reports/real40_diagnostic_lifecycle_analysis.md")
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--entity-probe-case")
    parser.add_argument("--trace-only", action="store_true", help="Produce an unscored trace/disposition audit; no synthetic Ragas report")
    args = parser.parse_args()
    rows = analyze(raw_path=args.raw, baseline_path=args.baseline, report_path=args.report,
                   dataset_path=args.dataset, output_path=args.output, annotations_path=args.annotations,
                   entity_probe_case=args.entity_probe_case, trace_only=args.trace_only)
    print(json.dumps(dict(Counter(r["stage"] or "no_blocking_boundary" for r in rows)), indent=2))


if __name__ == "__main__":
    main()
