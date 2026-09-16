"""Frozen acceptance cases judged from visible output and source contracts."""

import hashlib
import json
from pathlib import Path

import pytest

from app.services.answer_spec import AnswerShape, classify_application_request
from app.services.grounded_answer import finalize_generated_answer
from app.services.llm_generator import build_clarification_response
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
    / "application_requests_independent.json"
)
EXPECTED_SHA256 = "e51169c56f958a2b2585b6f528b64cd815f285d8f416da80de6c45e66fe58f6f"
CASES = json.loads(MANIFEST.read_text(encoding="utf-8"))["cases"]


def test_frozen_application_manifest_is_unchanged():
    assert hashlib.sha256(MANIFEST.read_bytes()).hexdigest() == EXPECTED_SHA256
    assert len(CASES) == 12
    assert len({case["id"] for case in CASES}) == 12
    assert len({case["domain"] for case in CASES}) == 3


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_frozen_application_acceptance(case):
    plan = build_query_plan(case["query"], previous_query=case["previous_query"])
    disposition = case["expected_disposition"]

    if disposition == "clarify":
        visible = build_clarification_response(plan.standalone_query)
        assert plan.answer_contract.value == "CLARIFY"
    elif disposition == "scalar-plan":
        assert plan.answer_spec.answer_shape is AnswerShape.SCALAR
        assert classify_application_request(plan.standalone_query).value == "none"
        return
    else:
        parents = [
            RetrievedParentChunk(
                id=f"{case['id']}-p{index}",
                document_id=source["document_id"],
                ingestion_run_id=source["run_id"],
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
        if disposition == "abstain":
            assert failure is not None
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
        seed = case["required_phrases"][0]
        finalized = finalize_generated_answer(f"{seed} [1]", planned)
        assert finalized.parent_chunks
        visible = finalized.answer

    for phrase in case["required_phrases"]:
        assert phrase in visible
    for phrase in case["forbidden_phrases"]:
        assert phrase not in visible
