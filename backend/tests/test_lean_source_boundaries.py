"""SOURCE_BOUNDARY_FRAGMENT_ACCEPTANCE: synthetic workshop/nursery prose."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock
import json

import pytest

from app.services import lean_answer as lean
from app.services import lean_retrieval as retrieval
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.evidence_slots import EvidenceSlot, EvidenceSlotPlan, SlotRequirement
from app.services.query_orchestrator import build_query_plan, plan_and_retrieve
from app.services.rag_pipeline import RerankedResult
from app.services.semantic_query_planner import AuthorizedDocument, parse_semantic_decision
from app.services.title_identity import (
    SourceTitleIdentity,
    literal_reference_in_query,
    matching_document_ids,
    title_phrase_in_query,
)
from app.services.vector_search import RetrievedParentChunk
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_review
from tests.test_reviewer_consistency import response


@pytest.mark.asyncio
@pytest.mark.parametrize('fragment', [
    'เครื่องมือที่ต้อง', 'เก็บถาดเพื่อ', 'รายการได้แก่',
    'Workers must', 'Tools such as', 'Store the pots (until inspection',
    'The supervisor said “keep the trays',
])
async def test_verbatim_dangling_fragment_is_not_a_complete_grounded_claim(fragment):
    verdict = unit_review(True)
    result = await lean.finalize_lean_response(response(fragment), planned(fragment), review_fn=verdict)
    assert result.answer is None and result.rejection_reason == 'lean_incomplete_claim_fragment'
    verdict.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('text', [
    'Workers must inspect the tools.', 'เก็บถาดเพื่อเตรียมการอบรม',
    "Workers' tools are stored here.", 'The supervisor said “keep the trays”.',
    '1) Inspect the tools before dispatch.', 'ก) เก็บถาดก่อนปิดเรือนเพาะชำ',
])
async def test_complete_predicates_quotes_and_possessives_still_pass(text):
    result = await lean.finalize_lean_response(response(text), planned(text), review_fn=unit_review(True))
    assert result.answer and text in result.answer


async def retrieve_boundary(monkeypatch, head, tail, *, in_pool=True, budget=10000, page_status='ok'):
    plan = replace(build_query_plan('Explain the handling rule.'),
        answer_spec=AnswerSpecification(AnswerShape.SCALAR), evidence_slot_plan=EvidenceSlotPlan(),
        resolved_documents=(AuthorizedDocument(id=head.document_id, name='Synthetic Workshop.pdf',
            status='ready', active_ingestion_run_id=head.ingestion_run_id),))
    rank = AsyncMock(return_value=[SimpleNamespace(original_index=0, score=0.9)])
    monkeypatch.setattr(retrieval, 'get_reranker_service', lambda: SimpleNamespace(rerank=rank))
    monkeypatch.setattr(retrieval, 'get_settings', lambda: SimpleNamespace(
        rag_lean_top_k=1, rag_lean_min_rerank_score=0, vector_search_top_k=10))
    fetch = AsyncMock(return_value=SimpleNamespace(status=page_status, parents=(tail,)))
    monkeypatch.setattr(retrieval, 'fetch_active_parent_page', fetch)
    pool = [head, tail] if in_pool else [head]
    result = await plan_and_retrieve(user_query=plan.original_query, query_plan=plan,
        organization_id='org', bot_id='bot', answer_path='lean', context_budget_chars=budget,
        embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1])),
        retrieve_fn=AsyncMock(return_value=RerankedResult(pool, [p.text for p in pool])))
    return result, fetch


def chunks(prefix, continuation):
    return [RetrievedParentChunk(id=name, document_id='workshop', ingestion_run_id='active',
        chunk_index=index, text=text) for name, index, text in (
            ('head', 3, prefix), ('tail', 4, continuation))]


@pytest.mark.asyncio
@pytest.mark.parametrize('prefix,continuation', [
    ('Workers must', 'inspect tools before dispatch.'),
    ('เก็บถาดเพื่อ', 'เตรียมการอบรมก่อนเปิดโรงเพาะชำ'),
])
async def test_available_adjacent_continuation_is_included_without_rewriting_sources(monkeypatch, prefix, continuation):
    head, tail = chunks(prefix, continuation)
    p, fetch = await retrieve_boundary(monkeypatch, head, tail)
    assert [p.text for p in p.rag_result.parent_chunks] == [prefix, continuation]
    fetch.assert_not_awaited()
    raw = json.dumps({'status': 'answered', 'missing_fields': [], 'claims': [
        {'text': prefix + ' ' + continuation, 'spans': ['s1.b1', 's2.b1'], 'entities': []}]})
    result = await lean.finalize_lean_response(raw, p, review_fn=unit_review(True))
    assert result.answer and prefix in result.answer and continuation in result.answer


@pytest.mark.asyncio
async def test_missing_continuation_uses_bounded_active_run_bot_scoped_fetch(monkeypatch):
    head, tail = chunks('Workers must', 'inspect tools before dispatch.')
    p, fetch = await retrieve_boundary(monkeypatch, head, tail, in_pool=False)
    assert [p.id for p in p.rag_result.parent_chunks] == ['head', 'tail']
    assert fetch.await_args.kwargs == dict(document_id='workshop', ingestion_run_id='active',
        organization_id='org', bot_id='bot', start_chunk_index=4, limit=1, supabase=None)


@pytest.mark.asyncio
@pytest.mark.parametrize('changes', [dict(document_id='other'), dict(ingestion_run_id='stale'), dict(chunk_index=7)])
async def test_continuation_never_crosses_document_run_or_nonadjacent_chunk(monkeypatch, changes):
    head, tail = chunks('Workers must', 'inspect tools before dispatch.')
    p, _ = await retrieve_boundary(monkeypatch, head, replace(tail, **changes), in_pool=False)
    assert [p.id for p in p.rag_result.parent_chunks] == ['head']


@pytest.mark.asyncio
async def test_continuation_cannot_overflow_context_budget(monkeypatch):
    head, tail = chunks('Workers must', 'inspect tools before dispatch.')
    p, _ = await retrieve_boundary(monkeypatch, head, tail, budget=len(head.text))
    assert [p.id for p in p.rag_result.parent_chunks] == ['head']
    assert p.rag_result.retrieval_trace['boundary_continuations'][0]['reason'] == 'context_budget_exceeded'


@pytest.mark.asyncio
@pytest.mark.parametrize('status', ['active_run_mismatch', 'document_not_eligible'])
async def test_unavailable_active_page_cannot_supply_a_continuation(monkeypatch, status):
    head, tail = chunks('Workers must', 'inspect tools before dispatch.')
    p, _ = await retrieve_boundary(monkeypatch, head, tail, in_pool=False, page_status=status)
    assert [p.id for p in p.rag_result.parent_chunks] == ['head']


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prefix,continuation",
    [
        ("Each module has two", "independent cooling loops."),
        ("แต่ละโมดูลมีองค์ประกอบที่ต้อง", "ตรวจสอบก่อนเปิดใช้งานระบบ"),
    ],
)
async def test_split_cardinal_clause_boundary_fetches_adjacent_continuation(
    monkeypatch, prefix: str, continuation: str
):
    head, tail = chunks(prefix, continuation)
    p, fetch = await retrieve_boundary(monkeypatch, head, tail, in_pool=False)
    assert [c.text for c in p.rag_result.parent_chunks] == [prefix, continuation]
    fetch.assert_awaited_once()


@pytest.mark.parametrize(
    "query,title,field_key,field_desc",
    [
        (
            "ระเบียบ คพก. ว่าด้วยการจัดซื้อครุภัณฑ์สำนักงานฉบับนี้บังคับใช้เมื่อใด?",
            "การจัดซื้อครุภัณฑ์สำนักงาน",
            "effective_date",
            "วันที่ระเบียบเริ่มมีผลบังคับใช้",
        ),
        (
            "ข้อบังคับ สวช. ว่าด้วยมาตรฐานความปลอดภัยห้องปฏิบัติการ กำหนดไว้อย่างไร?",
            "มาตรฐานความปลอดภัยห้องปฏิบัติการ",
            "requirement",
            "ข้อกำหนดมาตรฐานความปลอดภัย",
        ),
    ],
)
def test_unspaced_thai_waduai_title_prefix_preserves_document_and_subject(
    query: str, title: str, field_key: str, field_desc: str
):
    target_doc = AuthorizedDocument(
        id="doc-target",
        name="synthetic-regulation-a.pdf",
        status="ready",
        active_ingestion_run_id="run-1",
        title_identities=(
            SourceTitleIdentity(
                title=title,
                identity_kind="first_page_heading",
                page_number=1,
                source_block_ids=("p1:b1",),
                ingestion_run_id="run-1",
            ),
        ),
    )
    distractor_doc = AuthorizedDocument(
        id="doc-other",
        name="synthetic-manual-b.pdf",
        status="ready",
        active_ingestion_run_id="run-2",
        title_identities=(
            SourceTitleIdentity(
                title="คู่มือการฝึกอบรมประจำปีภาคฤดูร้อน",
                identity_kind="first_page_heading",
                page_number=1,
                source_block_ids=("p1:b1",),
                ingestion_run_id="run-2",
            ),
        ),
    )
    assert title_phrase_in_query(title, query) is True
    assert literal_reference_in_query(title, query) is True
    assert matching_document_ids(query, (target_doc, distractor_doc)) == ("doc-target",)

    decision = parse_semantic_decision(
        {
            "intent": "fact_qa",
            "operation": "extract",
            "answer_shape": "record",
            "cardinality": "one",
            "evidence_domains": ["document_content"],
            "retrieval_query": query,
            "standalone_query": query,
            "subject": title,
            "requested_fields": [{"key": field_key, "description": field_desc, "required": True}],
            "scope": {},
            "qualifiers": [],
            "relations": [],
            "filters": [],
            "document_handles": [],
            "clarification_reason": None,
            "comparison_terms": [],
            "allow_partial": False,
            "confidence": 0.95,
            "document_reference": {"kind": "named", "text": title},
        },
        user_query=query,
        authorized_documents=(target_doc, distractor_doc),
    )
    assert decision.subject == title
    assert decision.document_reference_kind == "named"
    assert decision.document_reference_text == title


@pytest.mark.parametrize(
    "query,short_title,long_title",
    [
        (
            "ข้อบังคับ สวช. ว่าด้วยมาตรฐานความปลอดภัยห้องปฏิบัติการ มีผลบังคับใช้เมื่อใดและครอบคลุมใคร",
            "มาตรฐานความปลอดภัยห้องปฏิบัติการ",
            "มาตรฐานความปลอดภัยห้องปฏิบัติการฉบับปรับปรุง",
        ),
        (
            "ระเบียบ ศฝอ. ว่าด้วยเกณฑ์การประเมินผลภาคปฏิบัติ ระบุวันประกาศและผู้รับผิดชอบไว้อย่างไร",
            "เกณฑ์การประเมินผลภาคปฏิบัติ",
            "เกณฑ์การประเมินผลภาคปฏิบัติสำหรับผู้เข้าอบรม",
        ),
    ],
)
def test_slot_acquisition_query_retains_verified_document_title_when_scope_empty(
    query: str, short_title: str, long_title: str
):
    doc = AuthorizedDocument(
        id="doc-verified",
        name="synthetic-doc.pdf",
        status="ready",
        active_ingestion_run_id="run-active",
        title_identities=(
            SourceTitleIdentity(
                title=long_title,
                identity_kind="first_page_heading",
                page_number=1,
                source_block_ids=("p1:b1",),
                ingestion_run_id="run-active",
            ),
            SourceTitleIdentity(
                title=short_title,
                identity_kind="first_page_heading",
                page_number=1,
                source_block_ids=("p1:b2",),
                ingestion_run_id="run-active",
            ),
        ),
    )
    slots = (
        EvidenceSlot(
            slot_id="s1",
            subject=None,
            property="effective_date",
            request_text="วันมีผลบังคับใช้",
            retrieval_query=query,
            requirement=SlotRequirement.REQUIRED,
            ordinal=0,
        ),
        EvidenceSlot(
            slot_id="s2",
            subject=None,
            property="responsible_unit",
            request_text="หน่วยงานที่รับผิดชอบ",
            retrieval_query=query,
            requirement=SlotRequirement.REQUIRED,
            ordinal=1,
        ),
    )
    plan = replace(
        build_query_plan(query),
        answer_spec=AnswerSpecification(
            AnswerShape.RECORD,
            requested_fields=(
                RequestedField(key="effective_date", description="วันมีผลบังคับใช้", required=True),
                RequestedField(key="responsible_unit", description="หน่วยงานที่รับผิดชอบ", required=True),
            ),
            scope={},
        ),
        resolved_documents=(doc,),
        verified_document_ids=("doc-verified",),
    )
    slot_query = retrieval._slot_acquisition_query(plan, slots[0], slots)
    assert short_title in slot_query
    assert "วันมีผลบังคับใช้" in slot_query
    assert slot_query == f"{short_title} วันมีผลบังคับใช้"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "head_text,tail_text,other_text,claim_text",
    [
        (
            "ศูนย์อนุรักษ์พันธุ์ไม้ภาคเหนือ (ศอพ.) ร่วมกับ สมาคมเกษตรอินทรีย์ไทย (สกท.)",
            "และเครือข่ายโรงเพาะชำชุมชน ได้ร่วมกันจัดทำคู่มือการจัดการน้ำชลประทานประจำปี พ.ศ. 2569",
            "คู่มือฉบับนี้ปรับปรุงเป็นรุ่นที่ 4.0 สำหรับการใช้งานภาคสนาม",
            "ศูนย์อนุรักษ์พันธุ์ไม้ภาคเหนือ (ศอพ.) ร่วมกับ สมาคมเกษตรอินทรีย์ไทย (สกท.) และเครือข่ายโรงเพาะชำชุมชน ได้ร่วมกันจัดทำคู่มือการจัดการน้ำชลประทานประจำปี พ.ศ. 2569",
        ),
        (
            "การท่าเรือพาณิชย์อ่าวไทย (กพอ.) ร่วมมือกับ สมาคมวิศวกรรมทางทะเล (สวท.)",
            "ได้ออกแบบมาตรการตรวจสอบตู้คอนเทนเนอร์ควบคุมอุณหภูมิก่อนปล่อยเรือออกนอกท่า",
            "มาตรฐานการตรวจสอบนี้บังคับใช้ในรุ่นที่ 3.2",
            "การท่าเรือพาณิชย์อ่าวไทย (กพอ.) ร่วมมือกับ สมาคมวิศวกรรมทางทะเล (สวท.) ได้ออกแบบมาตรการตรวจสอบตู้คอนเทนเนอร์ควบคุมอุณหภูมิก่อนปล่อยเรือออกนอกท่า",
        ),
    ],
)
async def test_prepare_lean_context_preserves_preceding_continuation_before_slot_ranked_tail(
    head_text: str, tail_text: str, other_text: str, claim_text: str
):
    slot_a = EvidenceSlot(
        slot_id="slot-a",
        subject="Synthetic Manual",
        property="version",
        request_text="ฉบับหรือรุ่นที่ของคู่มือ",
        retrieval_query="ฉบับหรือรุ่นที่ของคู่มือ",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
    )
    slot_b = EvidenceSlot(
        slot_id="slot-b",
        subject="Synthetic Manual",
        property="partners",
        request_text="หน่วยงานที่ร่วมจัดทำ",
        retrieval_query="หน่วยงานที่ร่วมจัดทำ",
        requirement=SlotRequirement.REQUIRED,
        ordinal=1,
    )
    head = RetrievedParentChunk(
        id="chunk-head",
        document_id="doc-1",
        ingestion_run_id="run-1",
        chunk_index=12,
        text=head_text,
    )
    tail = RetrievedParentChunk(
        id="chunk-tail",
        document_id="doc-1",
        ingestion_run_id="run-1",
        chunk_index=13,
        text=tail_text,
        evidence_slot_ids=("slot-b",),
    )
    other = RetrievedParentChunk(
        id="chunk-other",
        document_id="doc-1",
        ingestion_run_id="run-1",
        chunk_index=2,
        text=other_text,
        evidence_slot_ids=("slot-a",),
    )
    filler = RetrievedParentChunk(
        id="chunk-filler",
        document_id="doc-1",
        ingestion_run_id="run-1",
        chunk_index=20,
        text="ภาคผนวกประกอบทั่วไปที่ไม่ได้อยู่ในคำถาม",
    )
    plan = replace(
        build_query_plan("คู่มือรุ่นใดและหน่วยงานใดร่วมจัดทำ"),
        answer_spec=AnswerSpecification(
            AnswerShape.RECORD,
            requested_fields=(
                RequestedField("version", "ฉบับหรือรุ่นที่ของคู่มือ", True),
                RequestedField("partners", "หน่วยงานที่ร่วมจัดทำ", True),
            ),
        ),
        evidence_slot_plan=EvidenceSlotPlan(
            slots=(slot_a, slot_b),
            max_subqueries=2,
        ),
    )
    trace = {
        "per_slot_candidate_ids": {"slot-a": ["chunk-other"], "slot-b": ["chunk-tail"]},
        "boundary_continuations": [
            {
                "anchor_id": "chunk-tail",
                "continuation_id": "chunk-head",
                "included": True,
                "reason": "preceding_continuation_included",
            }
        ],
    }
    base = planned(head_text)
    # Selection order mirrors slot-reservation putting chunk-other & chunk-tail first, leaving chunk-head at the end.
    selected = [other, tail, filler, head]
    p = replace(base, plan=plan, rag_result=replace(base.rag_result, parent_chunks=selected, retrieval_trace=trace))
    bounded = lean.prepare_lean_context(p)
    ids = [parent.id for parent in bounded.rag_result.parent_chunks]
    assert ids.index("chunk-head") + 1 == ids.index("chunk-tail")
    assert ids[:3] == ["chunk-other", "chunk-head", "chunk-tail"]

    head_src = ids.index("chunk-head") + 1
    tail_src = ids.index("chunk-tail") + 1
    raw = json.dumps(
        {
            "status": "answered",
            "missing_fields": [],
            "claims": [
                {"text": other_text, "spans": ["s1.b1"], "entities": []},
                {"text": claim_text, "spans": [f"s{head_src}.b1", f"s{tail_src}.b1"], "entities": []},
            ],
        },
        ensure_ascii=False,
    )
    reviewer = AsyncMock(
        return_value=lean.SupportReview(
            supported=[True, True],
            entity_mentions=[[], []],
            field_support={"version": [1], "partners": [2]},
            auxiliary_claims=[],
        )
    )
    res = await lean.finalize_lean_response(raw, bounded, review_fn=reviewer)
    assert res.answer and claim_text in res.answer
    assert not res.partial and not res.dropped


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source_blocks,spans,query,claim_text,expected_answer",
    [
        (
            [
                "3. การคัดแยกขยะชุมชน",
                "3.1 ขยะอินทรีย์ที่ย่อยสลายได้",
                "3.2 ขยะรีไซเคิลสำหรับหมุนเวียน",
            ],
            ["s1.b2", "s1.b3"],
            "การคัดแยกขยะชุมชนแบ่งเป็นกลุ่มใดบ้าง",
            "การคัดแยกขยะชุมชนแบ่งออกเป็น 2 กลุ่มหลัก ได้แก่ ขยะอินทรีย์ที่ย่อยสลายได้ และขยะรีไซเคิลสำหรับหมุนเวียน",
            True,
        ),
        (
            [
                "4. แผนทุนการศึกษาภาควิชาดนตรี",
                "4.1 ทุนดุริยางคศิลป์",
                "4.2 ทุนวิจัยคีตศิลป์",
                "4.3 ทุนแลกเปลี่ยนนักศึกษา",
            ],
            ["s1.b2", "s1.b3", "s1.b4"],
            "แผนทุนการศึกษาภาควิชาดนตรีมีโครงการย่อยอะไรบ้าง",
            "แผนทุนการศึกษาภาควิชาดนตรีประกอบด้วย 3 โครงการย่อย ได้แก่ ทุนดุริยางคศิลป์ ทุนวิจัยคีตศิลป์ และทุนแลกเปลี่ยนนักศึกษา",
            True,
        ),
        (
            [
                "3. การคัดแยกขยะชุมชน",
                "3.1 ขยะอินทรีย์ที่ย่อยสลายได้",
                "3.2 ขยะรีไซเคิลสำหรับหมุนเวียน",
                "3.3 ขยะอันตรายจากครัวเรือน",
            ],
            ["s1.b2", "s1.b3"],
            "การคัดแยกขยะชุมชนแบ่งเป็นกลุ่มใดบ้าง",
            "การคัดแยกขยะชุมชนมีทั้งหมด 2 กลุ่ม ได้แก่ ขยะอินทรีย์ที่ย่อยสลายได้ และขยะรีไซเคิลสำหรับหมุนเวียน",
            False,
        ),
        (
            [
                "4. แผนทุนการศึกษาภาควิชาดนตรี",
                "4.1 ทุนดุริยางคศิลป์",
                "4.3 ทุนแลกเปลี่ยนนักศึกษา",
            ],
            ["s1.b2", "s1.b3"],
            "แผนทุนการศึกษาภาควิชาดนตรีมีโครงการย่อยอะไรบ้าง",
            "แผนทุนการศึกษาภาควิชาดนตรีมี 2 โครงการย่อย ได้แก่ ทุนดุริยางคศิลป์ และทุนแลกเปลี่ยนนักศึกษา",
            False,
        ),
    ],
)
async def test_consecutive_subsection_headings_support_stated_category_count_only_when_complete(
    source_blocks: list[str],
    spans: list[str],
    query: str,
    claim_text: str,
    expected_answer: bool,
):
    source_text = "\n\n".join(source_blocks)
    p = planned(source_text, query=query)
    raw = json.dumps(
        {
            "status": "answered",
            "missing_fields": [],
            "claims": [{"text": claim_text, "spans": spans, "entities": []}],
        },
        ensure_ascii=False,
    )
    res = await lean.finalize_lean_response(raw, p, review_fn=unit_review(True))
    if expected_answer:
        assert res.answer and claim_text in res.answer and res.rejection_reason is None
    else:
        assert res.answer is None and res.rejection_reason == "lean_unsupported_number"


