"""Offline synthetic planning/binding/finalization checks; never calls a model.

Sources and candidate wording are injected. No retrieval, structural navigation,
OCR, tenant filtering, or transport is exercised. Results are not live quality.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from app.services.grounded_answer import finalize_generated_answer
from app.services.query_orchestrator import PlannedRetrieval, build_query_plan
from app.services.query_transformer import fallback_transformed_query
from app.services.rag_pipeline import RerankedResult, annotate_result_with_slot_plan
from app.services.vector_search import RetrievedParentChunk
from scripts.concise_answers_diagnosis import payload


def _presentation_surface(text):
    """Ignore citation placement and list formatting, preserving lexical order."""
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"(?m)^\s*[-*]\s+", "", text)
    return " ".join(text.casefold().split())


def check_expected(expected, answer, parents, strategy):
    """Independent surface checks, not production acceptance as its own oracle."""
    errors = []
    mode = expected["mode"]
    has_answer = bool(parents)
    if mode == "answer" and not has_answer:
        errors.append("required_answer_not_delivered")
    if mode in {"abstain", "clarify"} and has_answer:
        errors.append("unexpected_answer_sources")
    if mode == "clarify" and strategy != "deterministic_clarification":
        errors.append("clarification_not_delivered")
    if mode == "abstain" and strategy not in {
        "no_evidence", "insufficient_evidence", "structure_status", "source_quality_degraded",
    }:
        errors.append("abstention_not_delivered")
    if mode == "answer" or (mode == "answer_or_abstain" and has_answer):
        for phrase in expected.get("contains", []):
            if _presentation_surface(phrase) not in _presentation_surface(answer):
                errors.append("missing:" + phrase)
    for phrase in expected.get("forbidden", []):
        if _presentation_surface(phrase) in _presentation_surface(answer):
            errors.append("forbidden:" + phrase)
    if "max_chars" in expected and len(answer) > expected["max_chars"]:
        errors.append("too_long")
    citations = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
    if has_answer and not citations:
        errors.append("missing_citation")
    if any(n < 1 or n > len(parents) for n in citations):
        errors.append("invalid_citation_index")
    owner = expected.get("citation_source_contains")
    if owner and has_answer:
        if not any(1 <= n <= len(parents) and owner.casefold() in parents[n-1].text.casefold() for n in citations):
            errors.append("wrong_citation_owner")
    return errors


def evaluate(case):
    plan = build_query_plan(case["query"], previous_query=case.get("previous_query"))
    parents = [RetrievedParentChunk(
        id=f"source-{n}", document_id=f"document-{n}", document_name=f"Synthetic source {n}", text=text,
    ) for n, text in enumerate(case["sources"], 1)]
    before = RerankedResult(parent_chunks=parents, surviving_texts=list(case["sources"]))
    bound = annotate_result_with_slot_plan(before, plan.evidence_slot_plan)
    planned = PlannedRetrieval(
        plan=plan, transformed_query=fallback_transformed_query(case["query"], "synthetic_offline"),
        query_embedding=[], rag_result=bound, locator_plan=plan.locator_plan,
    )
    final = finalize_generated_answer(case["candidate"], planned)
    errors = check_expected(case["expected"], final.answer, final.parent_chunks, final.strategy.value)
    return {
        "id": case["id"], "family": case["family"], "passed": not errors, "errors": errors,
        "plan": payload(plan), "injected_sources": payload(parents), "binding": payload(bound),
        "candidate": case["candidate"], "final": payload(final), "limitation": case.get("limitation"),
        "earliest_observed_boundary": (
            "binding_rejected_injected_sources" if errors and parents and not bound.parent_chunks
            else "finalization_or_expected_surface_mismatch" if errors else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output path; results must not be overwritten")
    raw = args.cases.read_bytes()
    cases = json.loads(raw)["cases"]
    rows = [evaluate(case) for case in cases]
    root = Path(__file__).resolve().parents[1]
    report = {
        "execution_kind": "fresh_synthetic_offline_boundary_evaluation",
        "live_quality_proven": False, "blind_holdout": False,
        "utc": datetime.now(timezone.utc).isoformat(),
        "cases_sha256": hashlib.sha256(raw).hexdigest(),
        "production_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / "app").rglob("*.py")},
        "limitations": ["Injected sources and candidate answers", "No retrieval, OCR, structural navigation, tenant isolation, live generation, or transport", "Surface assertions are incomplete semantic quality checks", "Cases become regression evidence after diagnosis"],
        "passed": sum(row["passed"] for row in rows), "total": len(rows), "cases": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
    print(json.dumps({"passed": report["passed"], "total": len(rows), "failures": [{"id": r["id"], "errors": r["errors"], "boundary": r["earliest_observed_boundary"]} for r in rows if not r["passed"]]}, ensure_ascii=True))


if __name__ == "__main__":
    main()
