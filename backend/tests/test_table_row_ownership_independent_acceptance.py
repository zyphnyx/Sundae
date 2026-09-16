"""Frozen acceptance cases for ingestion-owned table records."""

import hashlib
import json
from pathlib import Path

import pytest

from app.services.grounded_answer import finalize_generated_answer
from app.services.query_orchestrator import (
    PlannedRetrieval,
    _materialize_application_collection_ownership,
    build_query_plan,
)
from app.services.query_transformer import fallback_transformed_query
from app.services.rag_pipeline import RerankedResult, annotate_result_with_slot_plan
from app.services.vector_search import RetrievedParentChunk


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = (
    ROOT
    / "evaluation"
    / "answer_acceptance"
    / "20260916"
    / "table_row_ownership_independent.json"
)
EXPECTED_SHA256 = "7c38dcfb327b9f6088148100ad5ef85312664d77248b9b713322e88f518fe245"
CASES = json.loads(MANIFEST.read_text(encoding="utf-8"))["cases"]


def test_frozen_table_row_manifest_is_unchanged():
    assert hashlib.sha256(MANIFEST.read_bytes()).hexdigest() == EXPECTED_SHA256
    assert len(CASES) == 12
    assert len({case["id"] for case in CASES}) == 12
    assert len({case["domain"] for case in CASES}) == 3


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_frozen_table_row_acceptance(case):
    plan = build_query_plan(case["query"])
    parents = [
        RetrievedParentChunk(
            id=f"{case['id']}-p{index}",
            document_id=f"{case['domain']}-doc",
            ingestion_run_id=f"{case['domain']}-run",
            chunk_index=source["chunk_index"],
            text=source["text"],
        )
        for index, source in enumerate(case["sources"], start=1)
    ]
    result = RerankedResult(
        parent_chunks=parents,
        surviving_texts=[parent.text for parent in parents],
        retrieval_count=len(parents),
        evidence_count=len(parents),
    )
    plan, result, failure = _materialize_application_collection_ownership(
        plan, result
    )
    if case["expected_disposition"] == "abstain":
        assert failure == "application_collection_incomplete"
        assert result.parent_chunks == []
        return

    assert failure is None
    result = annotate_result_with_slot_plan(result, plan.evidence_slot_plan)
    planned = PlannedRetrieval(
        plan=plan,
        query_embedding=[],
        rag_result=result,
        transformed_query=fallback_transformed_query(case["query"], "offline"),
    )
    finalized = finalize_generated_answer(f"{case['required'][0]} [1]", planned)
    assert finalized.parent_chunks
    for phrase in case["required"]:
        assert phrase in finalized.answer
    for phrase in case["forbidden"]:
        assert phrase not in finalized.answer
