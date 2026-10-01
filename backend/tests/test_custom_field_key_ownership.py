"""A bound answer must not depend on how the planner names its internal field key.

Live channels use the LLM semantic planner, which invents keys such as
``repair_notice_deadline``. The source-owned binding already proves which
requirement a Thai claim answers; the English key need not appear in the claim.
Synthetic, domain-neutral text only.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.citation_utils import finalize_grounded_answer_detailed
from app.services.evidence_slots import SlotEvidenceBinding
from app.services.grounded_answer import execute_grounded_turn
from app.services.query_orchestrator import build_semantic_query_plan, plan_and_retrieve
from app.services.rag_pipeline import RerankedResult
from app.services.retrieval_rollout import RetrievalRolloutMode
from app.services.semantic_query_planner import AuthorizedDocument, PlannedField, SemanticDecision
from app.services.vector_search import RetrievedParentChunk

DOC = AuthorizedDocument(id="doc-1", name="manual.pdf", status="ready", active_ingestion_run_id="run-1")


def _ollama_returning(content: str) -> AsyncMock:
    response = MagicMock()
    response.json.return_value = {"message": {"content": content}, "done": True}
    response.raise_for_status = MagicMock()
    client = AsyncMock()
    client.post.return_value = response
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    return client


async def _legacy_turn(query: str, key: str, description: str, source: str, model_answer: str, subject=None):
    async def planner(**_kwargs):
        return SemanticDecision(
            intent="fact_qa", operation="extract", answer_shape="scalar", cardinality="one",
            evidence_domains=("document_content",), retrieval_query=query, standalone_query=query,
            document_ids=(), confidence=0.95, subject=subject, scope={"subject": subject} if subject else {},
            requested_fields=(PlannedField(key, description),),
        )

    plan = await build_semantic_query_plan(query, organization_id="org-1", bot_id="bot-1",
                                           authorized_documents=(DOC,), semantic_plan_fn=planner)
    parent = RetrievedParentChunk(id="parent-1", document_id="doc-1", document_name="manual.pdf", text=source,
                                  page_start=1, page_end=1, best_child_similarity=0.9, ingestion_run_id="run-1")

    async def plan_fn(**kwargs):
        kwargs.pop("retrieve_fn", None)
        embedding = SimpleNamespace(
            embed_query=AsyncMock(return_value=[0.1]),
        )
        kwargs["embedding_service_factory"] = lambda: embedding
        return await plan_and_retrieve(
            **kwargs, retrieve_fn=AsyncMock(return_value=RerankedResult([parent], [source])),
            rollout_mode=RetrievalRolloutMode.CANDIDATE, rollout_percent=100,
        )

    with patch("app.services.llm_generator.httpx.AsyncClient", return_value=_ollama_returning(model_answer)):
        return await execute_grounded_turn(user_query=query, organization_id="org-1", bot_id="bot-1",
                                           query_plan=plan, load_history=False, plan_and_retrieve_fn=plan_fn,
                                           answer_path="legacy")


@pytest.mark.asyncio
@pytest.mark.parametrize("key,description", [
    ("repair_notice_deadline", "ระยะเวลาแจ้งซ่อม"),
    ("notice_period_days", "จำนวนวันที่ต้องแจ้งซ่อม"),
    ("answer", "ต้องแจ้งซ่อมภายในกี่วัน"),
])
@pytest.mark.parametrize("model_answer", [
    "- ต้องแจ้งซ่อมภายใน 7 วันนับจากวันที่พบปัญหา [1]",
    "ต้องแจ้งซ่อมภายใน 7 วัน [1]",
])
async def test_bound_thai_answer_is_accepted_for_any_planner_field_key(key, description, model_answer):
    turn = await _legacy_turn("ต้องแจ้งซ่อมภายในกี่วัน", key, description,
                              "ผู้ใช้ต้องแจ้งซ่อมภายใน 7 วันนับจากวันที่พบปัญหา", model_answer)
    assert turn.answer_strategy.value in {"validated_model", "extractive_fallback"}, turn.answer_rejection_reason
    assert "7 วัน" in turn.answer


@pytest.mark.asyncio
async def test_value_owned_by_another_entity_is_still_refused():
    turn = await _legacy_turn("ค่าธรรมเนียมของหลักสูตรปริญญาโทเท่าไร", "tuition_fee", "ค่าธรรมเนียมของหลักสูตรปริญญาโท",
                              "ค่าธรรมเนียมของการจอดรถในมหาวิทยาลัย วันละ 20 บาท", "- ค่าธรรมเนียม 20 บาท [1]",
                              subject="หลักสูตรปริญญาโท")
    assert turn.answer_strategy.value not in {"validated_model", "extractive_fallback"}
    assert "20" not in turn.answer


@pytest.mark.asyncio
async def test_broad_span_with_two_slot_owners_does_not_guess_which_field_won():
    query = "ต้องแจ้งซ่อมและขอคืนเงินภายในกี่วัน"

    async def planner(**_kwargs):
        return SemanticDecision(
            intent="fact_qa", operation="extract", answer_shape="scalar", cardinality="one",
            evidence_domains=("document_content",), retrieval_query=query, standalone_query=query,
            document_ids=(), confidence=0.95,
            requested_fields=(
                PlannedField("repair_notice_deadline", "ระยะเวลาแจ้งซ่อม"),
                PlannedField("refund_request_deadline", "ระยะเวลาขอคืนเงิน"),
            ),
        )

    plan = await build_semantic_query_plan(
        query,
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(DOC,),
        semantic_plan_fn=planner,
    )
    source = "ผู้ใช้ต้องแจ้งซ่อมภายใน 7 วัน และขอคืนเงินภายใน 30 วัน"
    parent = RetrievedParentChunk(
        id="parent-ambiguous",
        document_id="doc-1",
        document_name="manual.pdf",
        text=source,
        slot_evidence_bindings=tuple(
            SlotEvidenceBinding(
                slot_id=slot.slot_id,
                evidence_id="parent-ambiguous",
                source_unit_id="broad-shared-unit",
                parent_id="parent-ambiguous",
                source_index=1,
                raw_surface=source,
                document_id="doc-1",
            )
            for slot in plan.evidence_slot_plan.required_slots
        ),
    )

    result = finalize_grounded_answer_detailed(
        "- ผู้ใช้ต้องแจ้งซ่อมภายใน 7 วัน [1]",
        [source],
        query_text=query,
        answer_spec=plan.answer_spec,
        evidence_slot_plan=plan.evidence_slot_plan,
        source_metadata=[parent],
    )

    assert result.answer is None


@pytest.mark.asyncio
async def test_single_owned_broad_span_does_not_admit_an_unrelated_claim():
    query = "ต้องแจ้งซ่อมภายในกี่วัน"

    async def planner(**_kwargs):
        return SemanticDecision(
            intent="fact_qa", operation="extract", answer_shape="scalar", cardinality="one",
            evidence_domains=("document_content",), retrieval_query=query, standalone_query=query,
            document_ids=(), confidence=0.95,
            requested_fields=(PlannedField("repair_notice_deadline", "ระยะเวลาแจ้งซ่อม"),),
        )

    plan = await build_semantic_query_plan(
        query,
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(DOC,),
        semantic_plan_fn=planner,
    )
    source = "ผู้ใช้ต้องแจ้งซ่อมภายใน 7 วัน และโรงอาหารเปิด 20 ชั่วโมงต่อวัน"
    slot = plan.evidence_slot_plan.required_slots[0]
    parent = RetrievedParentChunk(
        id="parent-broad",
        document_id="doc-1",
        document_name="manual.pdf",
        text=source,
        slot_evidence_bindings=(
            SlotEvidenceBinding(
                slot_id=slot.slot_id,
                evidence_id="parent-broad",
                source_unit_id="broad-source-unit",
                parent_id="parent-broad",
                source_index=1,
                raw_surface=source,
                document_id="doc-1",
            ),
        ),
    )

    result = finalize_grounded_answer_detailed(
        "- ผู้ใช้ต้องแจ้งซ่อมภายใน 7 วัน [1]\n- โรงอาหารเปิด 20 ชั่วโมงต่อวัน [1]",
        [source],
        query_text=query,
        answer_spec=plan.answer_spec,
        evidence_slot_plan=plan.evidence_slot_plan,
        source_metadata=[parent],
    )

    assert "20 ชั่วโมง" not in (result.answer or "")
