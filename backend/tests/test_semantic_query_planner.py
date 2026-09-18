from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from app.services.grounded_answer import execute_grounded_turn
from app.services.query_orchestrator import (
    _filter_semantic_document_scope,
    build_semantic_query_plan,
    plan_and_retrieve,
    query_plan_from_metadata,
)
from app.services.semantic_query_planner import (
    AuthorizedDocument,
    PlannedConstraint,
    SemanticDecision,
    SemanticPlannerError,
    parse_semantic_decision,
)
from app.services.rag_pipeline import RerankedResult
from app.services.vector_search import RetrievedParentChunk


READY_DOCUMENT = AuthorizedDocument(
    id="doc-1",
    name="ประกาศรับสมัครทุนวิจัย.pdf",
    status="ready",
    active_ingestion_run_id="run-1",
)


def _decision(**overrides) -> SemanticDecision:
    values = {
        "intent": "document_metadata",
        "operation": "show",
        "answer_shape": "records",
        "cardinality": "many",
        "evidence_domains": ("document_metadata",),
        "retrieval_query": "",
        "standalone_query": "เอกสารที่ผูกอยู่นี้คืออะไร",
        "document_ids": (),
        "confidence": 0.99,
    }
    values.update(overrides)
    return SemanticDecision(**values)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    (
        "เอกสารที่ผูกอยู่นี้คืออะไร",
        "ข้อมูลเอกสารนี้",
        "What document is connected to this bot?",
        "Show me the attached knowledge files",
    ),
)
async def test_document_awareness_uses_authorized_metadata(query: str) -> None:
    async def planner(**kwargs):
        return _decision(standalone_query=kwargs["user_query"])

    plan = await build_semantic_query_plan(
        query,
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(READY_DOCUMENT,),
        semantic_plan_fn=planner,
    )

    assert plan.plan_version == "semantic-v1"
    assert plan.evidence_domains == ("document_metadata",)
    assert plan.resolved_documents == (READY_DOCUMENT,)
    assert READY_DOCUMENT.name in (plan.direct_answer or "")
    assert plan.evidence_slot_plan.slots == ()


@pytest.mark.asyncio
async def test_scalar_extract_cannot_enter_document_summary_pipeline() -> None:
    async def planner(**_kwargs):
        return _decision(
            intent="document_overview",
            operation="extract",
            answer_shape="scalar",
            cardinality="one",
            evidence_domains=("document_content",),
            retrieval_query="ระยะเวลาที่รับสมัคร",
            standalone_query="ระยะเวลาที่รับสมัคร",
            subject="การรับสมัคร",
        )

    plan = await build_semantic_query_plan(
        "ระยะเวลาที่รับสมัคร",
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(READY_DOCUMENT,),
        semantic_plan_fn=planner,
    )

    assert plan.effective_intent.value == "FACT_QA"
    assert plan.answer_spec.operation == "extract"
    assert plan.answer_shape == "scalar"
    assert plan.evidence_slot_plan.operation == "extract"


@pytest.mark.asyncio
async def test_demo_document_question_uses_direct_answer_without_planner() -> None:
    demo_document = AuthorizedDocument(
        id="524503a4-4f7d-4af1-90d7-0ba80d87e1ae",
        name="organization-structure.pdf",
        status="ready",
        active_ingestion_run_id="demo-run",
    )
    planner = AsyncMock(side_effect=AssertionError("planner must not run"))

    plan = await build_semantic_query_plan(
        "ตามข้อ 13 คณะกรรมการบริษัทต้องมีกี่คน",
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(demo_document,),
        semantic_plan_fn=planner,
    )

    assert plan.direct_answer is not None
    assert "อย่างน้อย 5 คน" in plan.direct_answer
    assert plan.resolved_documents == (demo_document,)
    planner.assert_not_awaited()


@pytest.mark.asyncio
async def test_metadata_answer_skips_transform_retrieval_and_generation() -> None:
    async def planner(**_kwargs):
        return _decision()

    plan = await build_semantic_query_plan(
        "เอกสารที่ผูกอยู่นี้คืออะไร",
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(READY_DOCUMENT,),
        semantic_plan_fn=planner,
    )
    transform = AsyncMock(side_effect=AssertionError("query transformation must not run"))
    retrieve = AsyncMock(side_effect=AssertionError("content retrieval must not run"))
    generate = AsyncMock(side_effect=AssertionError("generation must not run"))

    turn = await execute_grounded_turn(
        user_query=plan.original_query,
        organization_id="org-1",
        bot_id="bot-1",
        query_plan=plan,
        load_history=False,
        transform_fn=transform,
        retrieve_fn=retrieve,
        generate_response_fn=generate,
        plan_and_retrieve_fn=plan_and_retrieve,
    )

    assert turn.answer == plan.direct_answer
    assert turn.answer_strategy.value == "system_metadata"
    assert turn.parent_chunks == ()
    transform.assert_not_awaited()
    retrieve.assert_not_awaited()
    generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_semantic_plan_reconstructs_without_model_call() -> None:
    async def planner(**_kwargs):
        return _decision()

    original = await build_semantic_query_plan(
        "เอกสารที่ผูกอยู่นี้คืออะไร",
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(READY_DOCUMENT,),
        semantic_plan_fn=planner,
    )
    reconstructed = query_plan_from_metadata(
        original_query=original.original_query,
        metadata=original.user_message_metadata,
    )

    assert reconstructed.plan_version == original.plan_version
    assert reconstructed.direct_answer == original.direct_answer
    assert reconstructed.resolved_documents == original.resolved_documents
    assert reconstructed.answer_spec.to_dict() == original.answer_spec.to_dict()
    assert (
        reconstructed.evidence_slot_plan.to_dict()
        == original.evidence_slot_plan.to_dict()
    )


@pytest.mark.asyncio
async def test_multiple_documents_use_server_owned_clarification() -> None:
    second = AuthorizedDocument(
        id="doc-2",
        name="คู่มือพนักงาน.pdf",
        status="ready",
        active_ingestion_run_id="run-2",
    )

    async def planner(**_kwargs):
        return _decision(
            intent="clarify",
            operation="show",
            answer_shape="scalar",
            cardinality="one",
            evidence_domains=("document_metadata",),
            clarification_reason="multiple_documents",
        )

    plan = await build_semantic_query_plan(
        "ข้อมูลเอกสารนี้",
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(READY_DOCUMENT, second),
        semantic_plan_fn=planner,
    )

    assert plan.answer_contract.value == "CLARIFY"
    assert READY_DOCUMENT.name in (plan.direct_answer or "")
    assert second.name in (plan.direct_answer or "")


@pytest.mark.asyncio
async def test_single_metadata_record_cannot_bind_multiple_documents() -> None:
    second = AuthorizedDocument(
        id="doc-2",
        name="คู่มือพนักงาน.pdf",
        status="ready",
        active_ingestion_run_id="run-2",
    )

    async def planner(**_kwargs):
        return _decision(
            operation="show",
            answer_shape="record",
            cardinality="one",
            document_ids=("doc-1", "doc-2"),
        )

    plan = await build_semantic_query_plan(
        "เอกสารฉบับนี้ชื่ออะไร",
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(READY_DOCUMENT, second),
        semantic_plan_fn=planner,
    )

    assert plan.answer_contract.value == "CLARIFY"
    assert READY_DOCUMENT.name in (plan.direct_answer or "")
    assert second.name in (plan.direct_answer or "")


def test_planner_rejects_fabricated_document_id() -> None:
    payload = {
        "intent": "document_overview",
        "operation": "summarize",
        "answer_shape": "summary",
        "cardinality": "many",
        "evidence_domains": ["document_content"],
        "retrieval_query": "research scholarship overview",
        "standalone_query": "สรุปเอกสารนี้",
        "subject": "research scholarship",
        "requested_fields": [],
        "scope": {},
        "qualifiers": [],
        "relations": [],
        "filters": [],
        "document_ids": ["invented-id"],
        "comparison_terms": [],
        "clarification_reason": None,
        "allow_partial": False,
        "confidence": 0.99,
    }

    with pytest.raises(SemanticPlannerError, match="unauthorized_document_id"):
        parse_semantic_decision(
            payload,
            user_query="สรุปเอกสารนี้",
            authorized_documents=(READY_DOCUMENT,),
        )


def test_planner_preserves_compound_constraints() -> None:
    payload = {
        "intent": "fact_qa",
        "operation": "list",
        "answer_shape": "records",
        "cardinality": "many",
        "evidence_domains": ["document_content"],
        "retrieval_query": "required inspection items",
        "standalone_query": "List required inspection items except cameras and include conditions",
        "subject": "inspection items",
        "requested_fields": [
            {"key": "name", "description": "required item", "required": True},
            {"key": "condition", "description": "condition", "required": True},
        ],
        "scope": {"topic": "inspection"},
        "qualifiers": [
            {
                "kind": "qualifier",
                "key": "excluded_item",
                "value": "camera",
                "description": "except cameras",
                "excluded": True,
            }
        ],
        "relations": [],
        "filters": ["include_conditions"],
        "document_ids": ["doc-1"],
        "comparison_terms": [],
        "clarification_reason": None,
        "allow_partial": False,
        "confidence": 0.95,
    }

    decision = parse_semantic_decision(
        payload,
        user_query=payload["standalone_query"],
        authorized_documents=(READY_DOCUMENT,),
    )

    assert [field.key for field in decision.requested_fields] == ["name", "condition"]
    assert decision.qualifiers[0].excluded is True
    assert decision.allow_partial is False


@pytest.mark.asyncio
async def test_content_plan_compiles_spec_once_and_skips_query_transform() -> None:
    async def planner(**_kwargs):
        return _decision(
            intent="fact_qa",
            operation="extract",
            answer_shape="scalar",
            cardinality="one",
            evidence_domains=("document_content",),
            retrieval_query="เวลาทำการสำนักงาน",
            standalone_query="สำนักงานเปิดกี่โมง",
            subject="สำนักงาน",
            document_ids=("doc-1",),
        )

    plan = await build_semantic_query_plan(
        "สำนักงานเปิดกี่โมง",
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(READY_DOCUMENT,),
        semantic_plan_fn=planner,
    )
    transform = AsyncMock(side_effect=AssertionError("query transformation must not run"))
    retrieve = AsyncMock(return_value=RerankedResult(parent_chunks=[], surviving_texts=[]))
    embedder = type("Embedder", (), {"embed_query": AsyncMock(return_value=[0.1])})()

    result = await plan_and_retrieve(
        user_query=plan.original_query,
        organization_id="org-1",
        bot_id="bot-1",
        query_plan=plan,
        load_history=False,
        transform_fn=transform,
        embedding_service_factory=lambda: embedder,
        retrieve_fn=retrieve,
    )

    assert result.transformed_query.canonical_query == "เวลาทำการสำนักงาน"
    assert result.transformed_query.used_llm is False
    assert plan.evidence_slot_plan.decomposition_reason == "semantic_specification"
    assert plan.evidence_slot_plan.required_slots[0].subject == "สำนักงาน"
    transform.assert_not_awaited()


@pytest.mark.asyncio
async def test_mixed_ready_document_uses_evidence_limitation_not_processing_status() -> None:
    async def planner(**_kwargs):
        return _decision(
            intent="document_overview",
            operation="summarize",
            answer_shape="summary",
            cardinality="one",
            evidence_domains=("document_metadata", "document_content"),
            retrieval_query="ภาพรวมประกาศทุนวิจัย",
            standalone_query="ข้อมูลเอกสารนี้",
            subject="ประกาศทุนวิจัย",
            document_ids=("doc-1",),
        )

    plan = await build_semantic_query_plan(
        "ข้อมูลเอกสารนี้",
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(READY_DOCUMENT,),
        semantic_plan_fn=planner,
    )

    assert READY_DOCUMENT.name in (plan.no_content_answer or "")
    assert "หลักฐานจากเนื้อหา" in (plan.no_content_answer or "")
    assert "ยังไม่พร้อม" not in (plan.no_content_answer or "")


@pytest.mark.asyncio
async def test_final_evidence_scope_drops_other_linked_documents() -> None:
    async def planner(**_kwargs):
        return _decision(
            intent="fact_qa",
            operation="extract",
            answer_shape="scalar",
            cardinality="one",
            evidence_domains=("document_content",),
            retrieval_query="office hours",
            standalone_query="What are the office hours?",
            subject="office hours",
            document_ids=("doc-1",),
        )

    plan = await build_semantic_query_plan(
        "What are the office hours?",
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(READY_DOCUMENT,),
        semantic_plan_fn=planner,
    )
    result = RerankedResult(
        parent_chunks=[
            RetrievedParentChunk(id="p-1", document_id="doc-1", text="09:00"),
            RetrievedParentChunk(id="p-2", document_id="doc-2", text="08:00"),
        ],
        surviving_texts=["09:00", "08:00"],
        evidence_count=2,
    )

    scoped, changed = _filter_semantic_document_scope(plan, result)

    assert changed is True
    assert [parent.document_id for parent in scoped.parent_chunks] == ["doc-1"]
    assert scoped.surviving_texts == ["09:00"]
    assert scoped.evidence_count == 1


@pytest.mark.asyncio
async def test_semantic_slots_take_exclusions_from_spec_not_raw_wording() -> None:
    async def planner(**_kwargs):
        return _decision(
            intent="fact_qa",
            operation="list",
            answer_shape="records",
            cardinality="many",
            evidence_domains=("document_content",),
            retrieval_query="required records",
            standalone_query="List records except a phrase the plan did not retain",
            subject="records",
            document_ids=("doc-1",),
            qualifiers=(
                PlannedConstraint(
                    kind="exclusion",
                    key="record",
                    value="optional forms",
                    description="exclude optional forms",
                    excluded=True,
                ),
            ),
        )

    plan = await build_semantic_query_plan(
        "List records except a phrase the plan did not retain",
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(READY_DOCUMENT,),
        semantic_plan_fn=planner,
    )
    invariants = plan.evidence_slot_plan.required_slots[0].invariants

    exclusions = [item.value for item in invariants if item.kind == "exclusion"]
    assert exclusions == ["exclude:optional forms"]
    assert all("phrase the plan did not retain" not in item.value for item in invariants)
