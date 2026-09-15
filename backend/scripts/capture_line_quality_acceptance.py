"""Capture frozen synthetic cases through production planning and finalization.

No model, database, transport, or network calls. Factual retrieval and document
selection are injected; whole-document coverage uses the real coverage selector.
Outputs require independent source/answer review, not the pipeline pass flag.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.grounded_answer import finalize_generated_answer
from app.services.locator_navigation import navigate_locator_plan
from app.services.locator_resolver import resolve_locator_plan_against_parents
from app.services.query_orchestrator import plan_and_retrieve
from app.services.query_transformer import fallback_transformed_query
from app.services.rag_pipeline import RerankedResult, retrieve_and_rerank
from app.services.retrieval_rollout import RetrievalRolloutMode
from app.services.vector_search import ActiveParentPage, RetrievedParentChunk
from scripts.concise_answers_diagnosis import payload


async def capture(case):
    selected = [s for s in case["sources"]
                if s["document_id"] in case["selected_document_ids"]]
    indices = {s["source_id"]: index for index, s in enumerate(selected, 1)}
    parents = []
    positions = {}
    for source in selected:
        doc = source["document_id"]
        position = positions.get(doc, 0)
        positions[doc] = position + 1
        parents.append(RetrievedParentChunk(
            id=source["source_id"], document_id=doc,
            document_name=doc, ingestion_run_id="synthetic-frozen-run",
            chunk_index=position, text=source["text"],
        ))

    async def retrieve(**kwargs):
        intent = kwargs.get("query_intent")
        if getattr(intent, "value", intent) in {"DOCUMENT_OUTLINE", "DOCUMENT_SUMMARY"}:
            return await retrieve_and_rerank(**kwargs)
        return RerankedResult(parent_chunks=parents,
                              surviving_texts=[p.text for p in parents])

    async def resolve(plan, **kwargs):
        return resolve_locator_plan_against_parents(plan, parents)

    async def page(*, anchor, start_chunk_index, limit, **kwargs):
        rows = [p for p in parents if p.document_id == anchor.document_id
                and p.chunk_index >= start_chunk_index]
        return ActiveParentPage(parents=tuple(rows[:limit]),
                                reached_document_end=len(rows) <= limit)

    async def navigate(plan, **kwargs):
        return await navigate_locator_plan(plan, fetch_page_fn=page, **kwargs)

    query = case["query"]
    with patch("app.services.rag_pipeline.fetch_document_overview_chunks",
               AsyncMock(return_value=[replace(p, retrieval_source="document_coverage")
                                       for p in parents])):
        planned = await plan_and_retrieve(
            user_query=query, previous_query=case.get("previous_user_question"),
            load_history=False, organization_id="synthetic-org", bot_id="synthetic-bot",
            transform_fn=AsyncMock(return_value=fallback_transformed_query(query, "offline")),
            embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1])),
            retrieve_fn=retrieve, locator_resolver_fn=resolve,
            locator_navigation_fn=navigate, rollout_mode=RetrievalRolloutMode.CANDIDATE,
            rollout_percent=100,
        )
    candidate = re.sub(r"\[([^\]]+)\]",
                       lambda m: f"[{indices.get(m.group(1), 999)}]",
                       case["candidate_answer"])
    final = finalize_generated_answer(candidate, planned)
    # This is only a mechanical disposition check. Facts and qualifications
    # are reviewed against the frozen source contract outside production code.
    observed = ("answer" if final.parent_chunks else "clarify"
                if final.strategy.value == "deterministic_clarification" else "abstain")
    return {"id": case["id"], "expected_disposition": case["expected_disposition"],
            "observed_disposition": observed,
            "disposition_matches": observed == case["expected_disposition"],
            "candidate": candidate, "planned": payload(planned), "final": payload(final),
            "source_contract_review": "pending"}


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output path; historical results are immutable")
    raw = args.cases.read_bytes()
    rows = [await capture(case) for case in json.loads(raw)["cases"]]
    root = Path(__file__).resolve().parents[1]
    report = {
        "execution_kind": "synthetic_production_stage_capture",
        "live_quality_proven": False, "source_contract_review": "pending",
        "utc": datetime.now(timezone.utc).isoformat(),
        "cases_sha256": hashlib.sha256(raw).hexdigest(),
        "production_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (root / "app").rglob("*.py")},
        "limitations": ["Injected factual retrieval, selected documents, prior question, and model wording",
                        "No live generation, database isolation, OCR, delivery, or latency proof",
                        "Disposition match is not answer-quality acceptance"],
        "cases": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps({"captured": len(rows), "review": "pending",
                      "disposition_mismatches": [r["id"] for r in rows if not r["disposition_matches"]]}))


if __name__ == "__main__":
    asyncio.run(main())
