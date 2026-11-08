from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services.grounded_answer import execute_grounded_turn
from app.services.query_orchestrator import (
    _filter_semantic_document_scope,
    _source_proven_scalar_alternative,
    build_semantic_query_plan,
    plan_and_retrieve,
    query_plan_from_metadata,
)
from app.services.evidence_slots import SlotAcquisitionTrace, SlotEvidenceState, SlotStatus
from app.services.semantic_query_planner import (
    AuthorizedDocument,
    PlannedConstraint,
    PlannedField,
    SemanticDecision,
    SemanticPlannerError,
    parse_semantic_decision,
    plan_semantic_query,
    authorized_document_handles,
    reconcile_document_selection,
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


def _planner_payload(**overrides):
    payload = {
        "intent": "fact_qa",
        "operation": "extract",
        "answer_shape": "scalar",
        "cardinality": "one",
        "evidence_domains": ["document_content"],
        "retrieval_query": "synthetic maintenance window",
        "standalone_query": "What is the synthetic maintenance window?",
        "subject": "Synthetic Relay",
        "requested_fields": [
            {"key": "window", "description": "maintenance window", "required": True}
        ],
        "scope": {},
        "qualifiers": [],
        "relations": [],
        "filters": [],
        "document_ids": ["doc-1"],
        "comparison_terms": [],
        "clarification_reason": None,
        "allow_partial": False,
        "confidence": 0.98,
        "document_reference": {"kind": "none", "text": None},
    }
    payload.update(overrides)
    return payload


def _planner_wire_payload(*, authorized_documents=(READY_DOCUMENT,), **overrides):
    """Model fixture uses issued handles; direct parser fixtures retain IDs.

    Unknown addresses are deliberately preserved as invalid handles, so tests
    cannot hide an attempted authorization expansion by filtering it out.
    """
    payload = _planner_payload(**overrides)
    by_id = {value: key for key, value in authorized_document_handles(authorized_documents).items()}
    payload['document_handles'] = [by_id.get(value, value) for value in payload.pop('document_ids')]
    return payload


class _PlannerResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return {"message": {"content": json.dumps(self._payload)}}


class _PlannerClient:
    def __init__(self, responses, *, block_after: int | None = None):
        self.responses = list(responses)
        self.block_after = block_after
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def post(self, url, *, json):
        self.calls.append((url, json))
        if self.block_after is not None and len(self.calls) > self.block_after:
            await asyncio.Event().wait()
        return _PlannerResponse(self.responses.pop(0))


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["en", "th"])
@pytest.mark.parametrize("domain", ["document_metadata", "document_content"])
@pytest.mark.parametrize("contradictory_domain", [False, True])
async def test_synthetic_inventory_content_decisions_control_slot_acquisition(monkeypatch, language, domain, contradictory_domain):
    """PLANNER_EVIDENCE_DOMAIN_VARIATION: fixture decisions, not model accuracy."""
    from app.services import semantic_query_planner as module, lean_retrieval
    subject = "Workshop tools" if language == "en" else "เครื่องมือโรงฝึกงาน"
    inventory_query = "Which documents are connected to this bot?" if language == "en" else "มีเอกสารใดผูกกับบอตนี้บ้าง"
    content_query = "How long are workshop tool inspection records retained?" if language == "en" else "เก็บบันทึกการตรวจเครื่องมือโรงฝึกงานนานเท่าใด"
    content = domain == "document_content"
    query = content_query if content else inventory_query
    doc = AuthorizedDocument(id="synthetic-workshop", name="WorkshopManual.pdf", status="ready",
                             active_ingestion_run_id="synthetic-revision")
    payload = _planner_wire_payload(authorized_documents=(doc,), document_ids=[doc.id],
        intent="fact_qa" if content else "document_metadata", operation="extract" if content else "show",
        answer_shape="scalar" if content else "records", cardinality="one" if content else "many",
        evidence_domains=[("document_metadata" if content else "document_content") if contradictory_domain else domain],
        standalone_query=query, retrieval_query=query if content else "",
        subject=subject if content else None,
        requested_fields=[{"key":"duration", "description":"inspection record retention period", "required":True}] if content else [])
    client = _PlannerClient([payload])
    monkeypatch.setattr(module, "get_settings", lambda: _planner_settings())
    monkeypatch.setattr(module.httpx, "AsyncClient", lambda **_: client)
    plan = await build_semantic_query_plan(query, organization_id="synthetic-org", bot_id="synthetic-bot",
                                          authorized_documents=(doc,))
    assert len(client.calls) == 1
    expected_domains = ("document_metadata", "document_content") if content and contradictory_domain else (domain,)
    assert plan.evidence_domains == expected_domains
    assert plan.resolved_documents == (doc,)
    assert len(plan.evidence_slot_plan.required_slots) == (1 if content else 0)
    assert (plan.direct_answer is None) == content
    # Exercise the real acquisition branch using transport/service doubles only.
    parent = RetrievedParentChunk(id="synthetic-parent", document_id=doc.id, document_name=doc.name,
        ingestion_run_id=doc.active_ingestion_run_id, text=subject + " inspection records remain for seven months.")
    fetch = AsyncMock(return_value=[parent])
    rerank = AsyncMock(return_value=[SimpleNamespace(original_index=0, score=0.9)])
    monkeypatch.setattr(lean_retrieval, "fetch_document_overview_chunks", fetch)
    monkeypatch.setattr(lean_retrieval, "get_reranker_service", lambda: SimpleNamespace(rerank=rerank))
    trace = {"candidate_decisions": []}
    result, _ = await lean_retrieval._retrieve_missing_slots(plan=plan, parents=[parent],
        owned_document_ids={doc.id}, organization_id="synthetic-org", bot_id="synthetic-bot",
        supabase=object(), authorized_document_ids=[doc.id], trace=trace, proof_context={})
    assert all(p.document_id == doc.id and p.ingestion_run_id == doc.active_ingestion_run_id for p in result)
    if content:
        fetch.assert_awaited_once()
        assert fetch.await_args.kwargs["document_ids"] == [doc.id]
        rerank.assert_awaited_once()
        assert rerank.await_args.kwargs["passages"] == [parent.text]
        assert len(trace["per_slot_acquisition_queries"]) == 1
        slot_id = plan.evidence_slot_plan.required_slots[0].slot_id
        assert any(slot_id in p.evidence_slot_ids for p in result)
    else:
        fetch.assert_not_awaited()
        rerank.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("query", [
    "Does the workshop manual require inspection before storage?",
    "คู่มือโรงฝึกงานกำหนดให้ตรวจอุปกรณ์ก่อนเก็บหรือไม่",
])
async def test_metadata_only_fact_decision_preserves_content_acquisition(monkeypatch, query):
    """Intent/domain reconciliation intentionally replaces the old no-recovery contract.

    This is the authorized behavior change for PLANNER_EVIDENCE_DOMAIN_VARIATION;
    it does not assert that an LLM will choose the correct intent on live inputs.
    """
    from app.services import semantic_query_planner as module
    doc = AuthorizedDocument(id="synthetic-manual", name="WorkshopManual.pdf", status="ready",
                             active_ingestion_run_id="synthetic-revision")
    payload = _planner_wire_payload(authorized_documents=(doc,), document_ids=[doc.id],
        intent="fact_qa", evidence_domains=["document_metadata"], standalone_query=query,
        retrieval_query=query, subject="Workshop tools")
    client = _PlannerClient([payload])
    monkeypatch.setattr(module, "get_settings", lambda: _planner_settings())
    monkeypatch.setattr(module.httpx, "AsyncClient", lambda **_: client)
    plan = await build_semantic_query_plan(query, organization_id="synthetic-org", bot_id="synthetic-bot",
                                          authorized_documents=(doc,))
    assert len(client.calls) == 1
    assert plan.evidence_domains == ("document_metadata", "document_content")
    assert len(plan.evidence_slot_plan.required_slots) == 1
    assert plan.no_content_answer is not None


@pytest.mark.parametrize("intent", [
    "fact_qa", "document_overview", "document_outline", "section_lookup", "comparison",
    "document_metadata", "clarify", "refuse",
])
def test_evidence_domain_reconciliation_is_idempotent_and_preserves_other_fields(intent):
    from dataclasses import replace
    decision = _decision(intent=intent, evidence_domains=("document_metadata",),
        document_ids=(READY_DOCUMENT.id,), document_reference_kind="named",
        document_reference_text=READY_DOCUMENT.name,
        requested_fields=(PlannedField("duration", "synthetic inspection interval", True),),
        qualifiers=(PlannedConstraint("period", "year", "2033", "synthetic year"),),
        allow_partial=False)
    expected_domains = (("document_metadata",) if intent in {"document_metadata", "clarify", "refuse"}
                        else ("document_metadata", "document_content"))
    observed = reconcile_document_selection(decision, user_query=READY_DOCUMENT.name,
                                            authorized_documents=(READY_DOCUMENT,))
    assert observed == replace(decision, evidence_domains=expected_domains)
    assert reconcile_document_selection(observed, user_query=READY_DOCUMENT.name,
                                        authorized_documents=(READY_DOCUMENT,)) == observed


def _planner_settings(*, timeout: float = 1.0):
    return SimpleNamespace(
        query_transform_model=None,
        llm_model="synthetic-model",
        query_transform_timeout_seconds=timeout,
        ollama_num_ctx=8192,
        ollama_base_url="http://synthetic.invalid",
    )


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
async def test_document_fact_question_uses_planner_without_hardcoded_answer() -> None:
    demo_document = AuthorizedDocument(
        id="524503a4-4f7d-4af1-90d7-0ba80d87e1ae",
        name="organization-structure.pdf",
        status="ready",
        active_ingestion_run_id="demo-run",
    )
    planner = AsyncMock(return_value=_decision(
        intent="fact_qa",
        operation="extract",
        answer_shape="scalar",
        cardinality="one",
        evidence_domains=("document_content",),
        retrieval_query="ข้อ 13 คณะกรรมการบริษัท จำนวนกรรมการ",
        standalone_query="ตามข้อ 13 คณะกรรมการบริษัทต้องมีกี่คน",
        subject="คณะกรรมการบริษัท",
        requested_fields=(PlannedField("จำนวนกรรมการ", "จำนวนกรรมการตามข้อ 13", True),),
        document_ids=(demo_document.id,),
    ))

    plan = await build_semantic_query_plan(
        "ตามข้อ 13 คณะกรรมการบริษัทต้องมีกี่คน",
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(demo_document,),
        semantic_plan_fn=planner,
    )

    assert plan.direct_answer is None
    assert plan.answer_spec.operation == "extract"
    assert plan.resolved_documents == (demo_document,)
    planner.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field_key", "description", "expected"),
    (
        ("ผู้อนุมัติ", "ผู้อนุมัติบันทึกข้อความ", "approval"),
        ("ข้อสังเกตหรือเงื่อนไขเพิ่มเติม", "ข้อสังเกตหรือเงื่อนไขเพิ่มเติม", "effective_condition"),
        ("วันที่", "วันที่บันทึกข้อความ", "date"),
        ("ผู้เสนอเรื่อง", "ผู้เสนอเรื่อง", "proposer"),
        ("จำนวน", "จำนวน Key Architecture Pillars", "count"),
        ("ชื่อ", "ชื่อ Key Architecture Pillars", "name"),
        ("budget", "งบประมาณโครงการ", "budget"),
        ("total_budget", "Total budget amount for Cloud Server procurement", "total_budget"),
        ("ผู้ลงนาม", "ผู้ลงนามประกาศ", "signatory"),
        ("วันที่ประกาศ", "วันที่ประกาศข้อบังคับ", "date"),
    ),
)
async def test_semantic_field_aliases_compile_to_source_properties(
    field_key: str, description: str, expected: str,
) -> None:
    async def planner(**kwargs):
        return _decision(
            intent="fact_qa", operation="extract", answer_shape="scalar",
            cardinality="one", evidence_domains=("document_content",),
            retrieval_query=kwargs["user_query"],
            standalone_query=kwargs["user_query"],
            requested_fields=(PlannedField(field_key, description, True),),
        )

    plan = await build_semantic_query_plan(
        description,
        organization_id="org-1", bot_id="bot-1",
        authorized_documents=(READY_DOCUMENT,), semantic_plan_fn=planner,
    )
    assert plan.evidence_slot_plan.slots[0].property == expected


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
async def test_descriptive_content_query_defers_multiple_documents_clarification() -> None:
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
            evidence_domains=("document_content",),
            clarification_reason="multiple_documents",
            retrieval_query="ข้อกำหนดโครงการ รหัสระบบ",
        )

    plan = await build_semantic_query_plan(
        "เอกสารข้อกำหนดโครงการพัฒนาระบบ มีรหัสอะไร และกำหนดให้เชื่อมต่อกับระบบใดบ้าง",
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(READY_DOCUMENT, second),
        semantic_plan_fn=planner,
    )

    assert plan.direct_answer is None
    assert plan.clarification_reason is None
    assert plan.classification.intent.value == "FACT_QA"
    # Searches all authorized documents without locking into a guess
    assert len(plan.resolved_documents) == 2


@pytest.mark.asyncio
async def test_conversational_deictic_queries_retain_multiple_documents_clarification() -> None:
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
            evidence_domains=("document_content",),
            clarification_reason="multiple_documents",
            retrieval_query="",
        )

    for deictic_q in ("ช่วยสรุปเอกสารนี้หน่อยครับ", "สรุปเนื้อหาของเอกสารนี้", "what is this document about?"):
        plan = await build_semantic_query_plan(
            deictic_q,
            organization_id="org-1",
            bot_id="bot-1",
            authorized_documents=(READY_DOCUMENT, second),
            semantic_plan_fn=planner,
        )
        assert plan.answer_contract.value == "CLARIFY"
        assert plan.clarification_reason == "multiple_documents"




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


def test_planner_accepts_single_valid_evidence_domain_as_scalar() -> None:
    decision = parse_semantic_decision(
        {
            "intent": "fact_qa",
            "operation": "extract",
            "answer_shape": "scalar",
            "cardinality": "one",
            "evidence_domains": "document_content",
            "standalone_query": "What is the revenue?",
            "retrieval_query": "revenue",
        },
        user_query="What is the revenue?",
        authorized_documents=(READY_DOCUMENT,),
    )

    assert decision.evidence_domains == ("document_content",)


@pytest.mark.asyncio
async def test_semantic_plan_preserves_planner_subject_and_scope() -> None:
    query = "Which maintenance window applies to Relay Node after certification?"
    subject = "Relay Node after certification"

    async def planner(**_kwargs):
        return _decision(
            intent="fact_qa",
            operation="extract",
            answer_shape="scalar",
            cardinality="one",
            evidence_domains=("document_content",),
            retrieval_query=query,
            standalone_query=query,
            subject=subject,
            scope={"subject": subject},
            requested_fields=(PlannedField("maintenance_window", "maintenance window"),),
        )

    plan = await build_semantic_query_plan(
        query,
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(READY_DOCUMENT,),
        semantic_plan_fn=planner,
    )

    assert plan.answer_spec.scope == {"subject": subject}
    assert plan.answer_spec.requested_fields[0].key == "maintenance_window"


@pytest.mark.asyncio
async def test_plan_and_retrieve_rejects_unknown_answer_path() -> None:
    with pytest.raises(ValueError, match="answer_path"):
        await plan_and_retrieve(
            user_query="What is the maintenance window?",
            organization_id="org-1",
            bot_id="bot-1",
            load_history=False,
            answer_path="experimental",
        )


@pytest.mark.asyncio
async def test_scalar_or_uses_only_source_acquired_alternative() -> None:
    async def planner(**kwargs):
        return _decision(
            intent="fact_qa",
            operation="extract",
            answer_shape="scalar",
            cardinality="one",
            evidence_domains=("document_content",),
            retrieval_query=kwargs["user_query"],
            standalone_query=kwargs["user_query"],
            subject="Cloud Group",
            requested_fields=(
                PlannedField("budget", "budget", True),
                PlannedField("revenue", "revenue", True),
            ),
        )

    query = "What was the budget or revenue of Cloud Group?"
    plan = await build_semantic_query_plan(
        query,
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(READY_DOCUMENT,),
        semantic_plan_fn=planner,
    )
    revenue_slot = next(
        slot for slot in plan.evidence_slot_plan.slots
        if slot.property == "revenue"
    )
    missing = RerankedResult(
        parent_chunks=[],
        surviving_texts=[],
        decision="required_slot_unavailable",
        retrieval_count=2,
        evidence_count=1,
        slot_acquisition_trace=SlotAcquisitionTrace(states=(
            SlotEvidenceState(
                slot_id=revenue_slot.slot_id,
                status=SlotStatus.ACQUIRED,
                evidence_ids=("parent-1",),
            ),
        )),
    )

    narrowed = _source_proven_scalar_alternative(plan, missing)
    assert narrowed is not None
    assert [slot.property for slot in narrowed.evidence_slot_plan.slots] == ["revenue"]
    assert [field.key for field in narrowed.answer_spec.requested_fields] == ["revenue"]
    assert _source_proven_scalar_alternative(
        plan.__class__(**{**plan.__dict__, "original_query": query.replace(" or ", " and ")}),
        missing,
    ) is None

    thai_plan = plan.__class__(**{
        **plan.__dict__,
        "original_query": "งบประมาณหรือรายได้ของ Cloud Group เป็นเท่าไหร่",
    })
    assert _source_proven_scalar_alternative(thai_plan, missing) is not None


@pytest.mark.asyncio
async def test_thai_day_count_compiles_to_duration_slot() -> None:
    async def planner(**kwargs):
        return _decision(
            intent="fact_qa",
            operation="extract",
            answer_shape="scalar",
            cardinality="one",
            evidence_domains=("document_content",),
            retrieval_query=kwargs["user_query"],
            standalone_query=kwargs["user_query"],
            subject="ระบบอัตโนมัติ",
            requested_fields=(PlannedField("จำนวนวัน", "ระยะเวลาที่กำหนด", True),),
        )

    plan = await build_semantic_query_plan(
        "ระบบอัตโนมัติต้องดำเนินการภายในกี่วัน",
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(READY_DOCUMENT,),
        semantic_plan_fn=planner,
    )
    assert [slot.property for slot in plan.evidence_slot_plan.slots] == ["duration"]


@pytest.mark.asyncio
async def test_scalar_plan_does_not_invent_document_scope() -> None:
    query = "What is the approved amount for the Relay Node request?"
    subject = "Relay Node request"

    async def planner(**_kwargs):
        return _decision(
            intent="fact_qa",
            operation="extract",
            answer_shape="scalar",
            cardinality="one",
            evidence_domains=("document_content",),
            retrieval_query=query,
            standalone_query=query,
            subject=subject,
            requested_fields=(PlannedField("approved_amount", "approved amount"),),
        )

    plan = await build_semantic_query_plan(
        query,
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(READY_DOCUMENT,),
        semantic_plan_fn=planner,
    )
    assert plan.answer_spec.scope == {"subject": subject}
    slot = plan.evidence_slot_plan.required_slots[0]
    assert slot.subject == subject
    assert not any(
        item.kind in {"scope.document_type", "scope.topic"}
        for item in slot.source_constraints
    )


@pytest.mark.asyncio
async def test_overview_uses_document_id_not_filename_as_content_topic() -> None:
    slide = AuthorizedDocument(
        id="slide-1",
        name="slide-deck.pdf",
        status="ready",
        active_ingestion_run_id="run-1",
    )

    async def planner(**_kwargs):
        return _decision(
            intent="document_overview",
            operation="summarize",
            answer_shape="summary",
            cardinality="one",
            evidence_domains=("document_content",),
            retrieval_query="slide-deck.pdf",
            standalone_query="slide-deck.pdf",
            subject="slide-deck",
            requested_fields=(PlannedField("summary", "key points", True),),
            document_ids=(slide.id,),
        )

    question = "เอกสาร slide-deck เกี่ยวกับเรื่องอะไร สรุปสาระสำคัญให้ที"
    plan = await build_semantic_query_plan(
        question,
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(slide,),
        semantic_plan_fn=planner,
    )
    assert plan.standalone_query == question
    assert plan.retrieval_query == question
    assert plan.answer_spec.scope == {}
    assert plan.resolved_documents == (slide,)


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
            document_reference_kind="deictic",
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


def test_planner_skips_blank_constraints_and_preserves_zero_and_exclusions() -> None:
    decision = parse_semantic_decision(
        _planner_payload(
            qualifiers=[
                {"kind": " ", "key": None, "value": "", "description": ""},
                {
                    "kind": "threshold",
                    "key": "minimum_delay",
                    "value": 0,
                    "description": "zero-day threshold",
                    "excluded": False,
                },
                {
                    "kind": "exclusion",
                    "key": "status",
                    "value": "retired",
                    "description": "exclude retired units",
                    "excluded": True,
                },
            ]
        ),
        user_query="What is the synthetic maintenance window?",
        authorized_documents=(READY_DOCUMENT,),
    )

    assert [(item.key, item.value) for item in decision.qualifiers] == [
        ("minimum_delay", "0"),
        ("status", "retired"),
    ]
    assert decision.qualifiers[-1].excluded is True


@pytest.mark.parametrize("label", ("qualifiers", "relations"))
def test_partially_populated_optional_constraint_requires_repair(label) -> None:
    payload = _planner_payload(**{
        label: [{
            "kind": "period",
            "key": "quarter",
            "value": "",
            "description": "requested quarter",
            "excluded": False,
        }]
    })

    with pytest.raises(SemanticPlannerError, match=f"incomplete_{label}_constraint"):
        parse_semantic_decision(
            payload,
            user_query="What is the synthetic maintenance window?",
            authorized_documents=(READY_DOCUMENT,),
        )


@pytest.mark.parametrize("label", ["qualifiers", "relations"])
def test_blank_core_with_exclusion_flag_requires_repair(label):
    payload = _planner_payload(**{label: [{"kind": "", "key": "", "value": "", "excluded": True}]})
    with pytest.raises(SemanticPlannerError, match=f"incomplete_{label}_constraint"):
        parse_semantic_decision(payload, user_query="Exclude archived equipment", authorized_documents=(READY_DOCUMENT,))


def test_repair_cannot_append_unrequested_constraints():
    from app.services.semantic_query_planner import _validate_constraint_repair
    original = _planner_payload(qualifiers=[{"kind": "number", "key": "capacity", "value": ""}])
    repaired = _planner_payload(qualifiers=[{"kind": "number", "key": "capacity", "value": "2"},
                                           {"kind": "entity", "key": "owner", "value": "invented", "excluded": True}])
    with pytest.raises(SemanticPlannerError, match="constraint_repair_changed_existing_data"):
        _validate_constraint_repair(original, repaired, label="qualifiers")


@pytest.mark.asyncio
async def test_partially_populated_constraint_gets_one_repair_within_same_plan(monkeypatch) -> None:
    from app.services import semantic_query_planner as module

    preserved = {
        "kind": "threshold",
        "key": "minimum_delay",
        "value": 0,
        "description": "zero-day threshold",
        "excluded": False,
    }
    partial = {
        "kind": "period",
        "key": "quarter",
        "value": "",
        "description": "requested quarter",
        "excluded": True,
    }
    malformed = _planner_wire_payload(qualifiers=[preserved, partial])
    repaired = _planner_wire_payload(qualifiers=[
        preserved,
        {**partial, "value": "Q4"},
    ])
    client = _PlannerClient([malformed, repaired])
    monkeypatch.setattr(module, "get_settings", lambda: _planner_settings())
    monkeypatch.setattr(module.httpx, "AsyncClient", lambda **_kwargs: client)

    decision = await plan_semantic_query(
        user_query="What is the synthetic maintenance window?",
        previous_query=None,
        authorized_documents=(READY_DOCUMENT,),
    )

    assert len(client.calls) == 2
    assert [(item.value, item.excluded) for item in decision.qualifiers] == [
        ("0", False),
        ("Q4", True),
    ]
    repair_messages = client.calls[1][1]["messages"]
    assert partial["description"] in repair_messages[-2]["content"]
    assert "incomplete_qualifiers_constraint" in repair_messages[-1]["content"]


@pytest.mark.asyncio
async def test_planner_repair_is_attempted_only_once(monkeypatch) -> None:
    from app.services import semantic_query_planner as module

    malformed = _planner_wire_payload(relations=[{
        "kind": "dependency",
        "key": "",
        "value": "Synthetic Relay",
        "description": "relay dependency",
    }])
    client = _PlannerClient([malformed, malformed, _planner_wire_payload()])
    monkeypatch.setattr(module, "get_settings", lambda: _planner_settings())
    monkeypatch.setattr(module.httpx, "AsyncClient", lambda **_kwargs: client)

    with pytest.raises(SemanticPlannerError, match="incomplete_relations_constraint"):
        await plan_semantic_query(
            user_query="What is the synthetic maintenance window?",
            previous_query=None,
            authorized_documents=(READY_DOCUMENT,),
        )

    assert len(client.calls) == 2


@pytest.mark.asyncio
async def test_planner_repair_cannot_drop_an_existing_exclusion(monkeypatch) -> None:
    from app.services import semantic_query_planner as module

    exclusion = {
        "kind": "exclusion",
        "key": "status",
        "value": "retired",
        "description": "exclude retired units",
        "excluded": True,
    }
    partial = {
        "kind": "period",
        "key": "quarter",
        "value": "",
        "description": "requested quarter",
        "excluded": False,
    }
    malformed = _planner_wire_payload(qualifiers=[exclusion, partial])
    changed = _planner_wire_payload(qualifiers=[{**partial, "value": "Q4"}])
    client = _PlannerClient([malformed, changed])
    monkeypatch.setattr(module, "get_settings", lambda: _planner_settings())
    monkeypatch.setattr(module.httpx, "AsyncClient", lambda **_kwargs: client)

    with pytest.raises(
        SemanticPlannerError,
        match="constraint_repair_changed_existing_data",
    ):
        await plan_semantic_query(
            user_query="What is the synthetic maintenance window?",
            previous_query=None,
            authorized_documents=(READY_DOCUMENT,),
        )

    assert len(client.calls) == 2


@pytest.mark.asyncio
async def test_planner_repair_shares_the_original_overall_timeout(monkeypatch) -> None:
    from app.services import semantic_query_planner as module

    malformed = _planner_wire_payload(qualifiers=[{
        "kind": "period",
        "key": "quarter",
        "value": "",
        "description": "requested quarter",
    }])
    client = _PlannerClient([malformed], block_after=1)
    monkeypatch.setattr(module, "get_settings", lambda: _planner_settings(timeout=0.02))
    monkeypatch.setattr(module.httpx, "AsyncClient", lambda **_kwargs: client)

    with pytest.raises(SemanticPlannerError, match="planner_unavailable"):
        await plan_semantic_query(
            user_query="What is the synthetic maintenance window?",
            previous_query=None,
            authorized_documents=(READY_DOCUMENT,),
        )

    assert len(client.calls) == 2


@pytest.mark.asyncio
async def test_planner_repair_cannot_expand_document_authorization(monkeypatch) -> None:
    from app.services import semantic_query_planner as module

    malformed = _planner_wire_payload(qualifiers=[{
        "kind": "period",
        "key": "quarter",
        "value": "",
        "description": "requested quarter",
    }])
    unauthorized = _planner_wire_payload(
        qualifiers=[{
            "kind": "period",
            "key": "quarter",
            "value": "Q4",
            "description": "Q4",
        }],
        document_ids=["other-org-document"],
    )
    client = _PlannerClient([malformed, unauthorized])
    monkeypatch.setattr(module, "get_settings", lambda: _planner_settings())
    monkeypatch.setattr(module.httpx, "AsyncClient", lambda **_kwargs: client)

    with pytest.raises(
        SemanticPlannerError,
        match="constraint_repair_changed_existing_data",
    ):
        await plan_semantic_query(
            user_query="What is the synthetic maintenance window?",
            previous_query=None,
            authorized_documents=(READY_DOCUMENT,),
        )

    assert len(client.calls) == 2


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


@pytest.mark.asyncio
async def test_plan_semantic_query_num_predict_and_configured_timeout(monkeypatch) -> None:
    from app.services import semantic_query_planner as module

    partial = {
        "kind": "period",
        "key": "quarter",
        "value": "",
        "description": "requested quarter",
    }
    malformed = _planner_wire_payload(qualifiers=[partial])
    repaired = _planner_wire_payload(qualifiers=[{**partial, "value": "Q4"}])
    client = _PlannerClient([malformed, repaired])
    captured_timeouts = []

    def mock_async_client(*args, timeout=None, **kwargs):
        captured_timeouts.append(timeout)
        return client

    monkeypatch.setattr(module, "get_settings", lambda: _planner_settings(timeout=45.0))
    monkeypatch.setattr(module.httpx, "AsyncClient", mock_async_client)

    await plan_semantic_query(
        user_query="What is the synthetic maintenance window?",
        previous_query=None,
        authorized_documents=(READY_DOCUMENT,),
    )

    assert len(client.calls) == 2
    assert client.calls[0][1]["options"]["num_predict"] == 768
    assert client.calls[1][1]["options"]["num_predict"] == 768
    # Planning and its bounded repair honor the configured budget, without a 30s cap.
    assert captured_timeouts == [45.0]

