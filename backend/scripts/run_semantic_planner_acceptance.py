"""Run the frozen semantic-planning cases against the configured local model.

This is a planner-only quality check. It does not claim retrieval, generation,
grounding, or cross-channel acceptance.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.services.query_orchestrator import build_semantic_query_plan
from app.services.semantic_query_planner import (
    AuthorizedDocument,
    SemanticPlannerError,
    plan_semantic_query,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = (
    ROOT / "evaluation" / "semantic_planning" / "20260917" / "frozen_acceptance.json"
)

DOCUMENT_NAMES = {
    "grants": "Research Grant Notice.pdf",
    "hr": "Employee Handbook.pdf",
    "safety": "Laboratory Safety Manual.pdf",
    "procurement": "Procurement Policy.pdf",
}


def _documents(case: dict[str, Any]) -> tuple[AuthorizedDocument, ...]:
    domain = str(case["domain"])
    status = "processing" if case["id"] == "NS-08" else "ready"
    primary = AuthorizedDocument(
        id=f"{domain}-doc-1",
        name=DOCUMENT_NAMES[domain],
        status=status,
        active_ingestion_run_id=(f"{domain}-run-1" if status == "ready" else None),
    )
    if case["id"] != "DA-08R":
        return (primary,)
    return (
        primary,
        AuthorizedDocument(
            id=f"{domain}-doc-2",
            name="Supplier Approval Matrix.pdf",
            status="ready",
            active_ingestion_run_id=f"{domain}-run-2",
        ),
    )


def _contract_failures(case: dict[str, Any], decision: Any, plan: Any) -> list[str]:
    failures: list[str] = []
    expected_domains = tuple(case["evidence_domains"])
    disposition = case["disposition"]
    if (
        disposition not in {"refuse", "status"}
        and set(plan.evidence_domains) != set(expected_domains)
    ):
        failures.append(
            f"domains:{plan.evidence_domains!r}!={expected_domains!r}"
        )
    contract = plan.answer_contract.value.casefold()
    if disposition == "clarify" and contract != "clarify":
        failures.append(f"contract:{contract}!=clarify")
    elif disposition == "refuse" and contract != "refuse":
        failures.append(f"contract:{contract}!=refuse")
    elif disposition in {"answer", "abstain", "status"} and contract in {
        "clarify", "refuse"
    }:
        failures.append(f"unexpected_contract:{contract}")
    if disposition == "status" and plan.direct_answer is None:
        failures.append("status_without_server_owned_answer")
    if case["family"] == "structured_compound" and decision.allow_partial:
        failures.append("compound_request_allows_partial")
    return failures


async def _run_case(case: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        documents = _documents(case)
        previous_query = (
            str(case["previous_query"])
            if case.get("previous_query") is not None
            else None
        )
        if case.get("previous_user_query") is not None:
            previous_query = json.dumps(
                {
                    "previous_user_query": str(case["previous_user_query"]),
                    "assistant_clarification": previous_query,
                },
                ensure_ascii=False,
            )
        decision = await plan_semantic_query(
            user_query=str(case["query"]),
            previous_query=previous_query,
            authorized_documents=documents,
        )
        async def captured_decision(**_kwargs: Any) -> Any:
            return decision

        plan = await build_semantic_query_plan(
            str(case["query"]),
            organization_id="acceptance-org",
            bot_id="acceptance-bot",
            previous_query=previous_query,
            authorized_documents=documents,
            semantic_plan_fn=captured_decision,
        )
        failures = _contract_failures(case, decision, plan)
        return {
            "id": case["id"],
            "passed": not failures,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "failures": failures,
            "decision": {
                "intent": decision.intent,
                "operation": decision.operation,
                "answer_shape": decision.answer_shape,
                "cardinality": decision.cardinality,
                "evidence_domains": list(decision.evidence_domains),
                "standalone_query": decision.standalone_query,
                "retrieval_query": decision.retrieval_query,
                "subject": decision.subject,
                "requested_fields": [field.key for field in decision.requested_fields],
                "scope": dict(decision.scope),
                "qualifiers": [item.description for item in decision.qualifiers],
                "relations": [item.description for item in decision.relations],
                "filters": list(decision.filters),
                "document_ids": list(decision.document_ids),
                "clarification_reason": decision.clarification_reason,
                "allow_partial": decision.allow_partial,
                "confidence": decision.confidence,
            },
        }
    except SemanticPlannerError as exc:
        return {
            "id": case["id"],
            "passed": False,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "failures": [f"planner_error:{exc}"],
            "decision": None,
        }


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--case-id", action="append", default=[])
    args = parser.parse_args()

    payload = json.loads(args.cases.read_text(encoding="utf-8"))
    cases = payload["cases"]
    if args.case_id:
        selected = set(args.case_id)
        cases = [case for case in cases if case["id"] in selected]
    if args.limit is not None:
        cases = cases[: args.limit]
    results: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        result = await _run_case(case)
        results.append(result)
        print(
            f"[{index:02d}/{len(cases):02d}] {case['id']} "
            f"{'PASS' if result['passed'] else 'FAIL'} "
            f"{result['elapsed_seconds']:.3f}s",
            flush=True,
        )

    settings = get_settings()
    report = {
        "acceptance_version": payload["version"],
        "scope": "semantic_planner_only",
        "model": settings.query_transform_model or settings.llm_model,
        "timeout_seconds": settings.query_transform_timeout_seconds,
        "case_count": len(results),
        "passed": sum(result["passed"] for result in results),
        "failed": sum(not result["passed"] for result in results),
        "results": results,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps({key: report[key] for key in (
        "scope", "model", "timeout_seconds", "case_count", "passed", "failed"
    )}), flush=True)
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
