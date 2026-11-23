"""SINGLE_DOCUMENT_MISSING_SLOT_AND_BOUNDARY_CONTINUATION, synthetic guides."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_retrieval as retrieval, lean_answer as lean
from app.services.vector_search import RetrievedParentChunk
from tests.test_property_slot_acquisition import property_plan, DOMAINS
from tests.test_lean_source_boundaries import retrieve_boundary, chunks


@pytest.mark.asyncio
@pytest.mark.parametrize('title,first,second', DOMAINS)
async def test_unique_candidate_document_acquires_missing_property_without_owned_ids(monkeypatch,title,first,second):
    plan, slots = property_plan(title,first,second)
    plan = replace(plan,answer_spec=replace(plan.answer_spec,scope={}))
    a = RetrievedParentChunk(id='first',document_id='guide',ingestion_run_id='active',text=first+'.',evidence_slot_ids=(slots[0].slot_id,))
    b = replace(a,id='second',text=second+'.',evidence_slot_ids=(),chunk_index=1)
    fetch = AsyncMock(return_value=[b])
    monkeypatch.setattr(retrieval,'fetch_document_overview_chunks',fetch)
    rank = AsyncMock(return_value=[SimpleNamespace(original_index=1,score=.9)])
    monkeypatch.setattr(retrieval,'get_reranker_service',lambda:SimpleNamespace(rerank=rank))
    trace={'candidate_decisions':[]}; proofs={}
    result,count = await retrieval._retrieve_missing_slots(plan=plan,parents=[a],owned_document_ids=set(),
        organization_id='org',bot_id='bot',supabase=None,authorized_document_ids=['guide'],trace=trace,proof_context=proofs)
    assert count == 1 and any(slots[1].slot_id in p.evidence_slot_ids for p in result)
    assert fetch.await_args.kwargs['document_ids'] == ['guide']
    assert trace['slot_scope_source'] == 'unique_candidate_document'
    assert proofs['second']['accepted']


@pytest.mark.asyncio
@pytest.mark.parametrize('conflict', ['ambiguous','unauthorized'])
async def test_fallback_never_guesses_document_or_bypasses_authorization(monkeypatch,conflict):
    plan,_ = property_plan(*DOMAINS[0])
    a = RetrievedParentChunk(id='a',document_id='guide',text='Watering record.')
    parents = [a,replace(a,id='b',document_id='other')] if conflict=='ambiguous' else [a]
    fetch = AsyncMock(); monkeypatch.setattr(retrieval,'fetch_document_overview_chunks',fetch)
    result,count = await retrieval._retrieve_missing_slots(plan=plan,parents=parents,owned_document_ids=set(),
        organization_id='org',bot_id='bot',supabase=None,authorized_document_ids=['other'],trace={},proof_context={})
    assert result == parents and count == 0
    fetch.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('head_text,tail_text', [('แผนงานพั','ฒนาพื้นที่เพาะปลูก'),('รายการและ','ข้อกำหนดการตรวจโรงงาน')])
async def test_full_top_k_includes_one_boundary_sibling_through_final_prompt(monkeypatch,head_text,tail_text):
    head,tail = chunks(head_text,tail_text)
    head=replace(head,chunk_index=0); tail=replace(tail,chunk_index=1)
    p,_ = await retrieve_boundary(monkeypatch,head,tail)
    assert [v.chunk_index for v in p.rag_result.parent_chunks] == [0,1]
    monkeypatch.setattr(lean,'_prompt_fits',lambda *args:True)
    bounded=lean.prepare_lean_context(p)
    assert [v.id for v in bounded.rag_result.parent_chunks] == ['head','tail']


@pytest.mark.asyncio
async def test_multiple_dangling_anchors_add_at_most_one_extra_chunk():
    from tests.test_lean_answer import planned
    a=RetrievedParentChunk(id='a',document_id='guide',ingestion_run_id='active',chunk_index=0,text='Inspectors must')
    b=replace(a,id='b',chunk_index=2,text='Workers must')
    tails=[replace(a,id='a-tail',chunk_index=1,text='check lamps.'),replace(b,id='b-tail',chunk_index=3,text='check crates.')]
    trace={}
    result=await retrieval._include_boundary_continuations([a,b],available=[a,b,*tails],plan=planned(a.text).plan,
        organization_id='org',bot_id='bot',supabase=None,context_budget_chars=1000,trace=trace)
    assert [p.id for p in result] == ['a','a-tail','b']
    assert trace['boundary_continuations'][1]['reason']=='boundary_extra_chunk_limit'



@pytest.mark.asyncio
@pytest.mark.parametrize(
    "header_text,row_text",
    [
        (
            "ตารางที่ 1 มาตรฐานแรงบิดโรงกลึง\n[Table header p2.t1]\nรหัสเครื่อง | แรงบิดสูงสุด\n[/Table header p2.t1]",
            "[Table row p2.t1.r2]\nรหัสเครื่อง: LATHE-09\nแรงบิดสูงสุด: 45 Nm\n[/Table row p2.t1.r2]",
        ),
        (
            "ตารางที่ 2 ตารางการให้น้ำเรือนเพาะชำ\n[Table header p3.t2]\nแปลงเพาะ | ปริมาณน้ำ\n[/Table header p3.t2]",
            "[Table row p3.t2.r2]\nแปลงเพาะ: ORCHID-B4\nปริมาณน้ำ: 12 ลิตร/วัน\n[/Table row p3.t2.r2]",
        ),
    ],
)
async def test_dangling_table_header_and_orphan_table_row_acquire_adjacent_table_chunk(header_text, row_text):
    from tests.test_lean_answer import planned

    header_chunk = RetrievedParentChunk(
        id="tbl-head", document_id="guide", ingestion_run_id="active", chunk_index=0, text=header_text,
    )
    row_chunk = RetrievedParentChunk(
        id="tbl-row", document_id="guide", ingestion_run_id="active", chunk_index=1, text=row_text,
    )
    trace_fwd = {}
    fwd_result = await retrieval._include_boundary_continuations(
        [header_chunk], available=[header_chunk, row_chunk], plan=planned(header_text).plan,
        organization_id="org", bot_id="bot", supabase=None, context_budget_chars=2000, trace=trace_fwd,
    )
    assert [p.id for p in fwd_result] == ["tbl-head", "tbl-row"]

    trace_bwd = {}
    bwd_result = await retrieval._include_boundary_continuations(
        [row_chunk], available=[header_chunk, row_chunk], plan=planned(row_text).plan,
        organization_id="org", bot_id="bot", supabase=None, context_budget_chars=2000, trace=trace_bwd,
    )
    assert [p.id for p in bwd_result] == ["tbl-head", "tbl-row"]
    assert trace_bwd["boundary_continuations"][-1]["reason"] == "preceding_table_header_included"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prev_text,anchor_text",
    [
        (
            "ศูนย์มาตรฐานดิจิทัลได้พัฒนาข้อกำหนดร่วมกับกรมบัญชีกลาง",
            "และสถาบันวิจัยระบบสารสนเทศเพื่อยกระดับการจัดทำทะเบียน",
        ),
        (
            "The regional warehouse supervisor coordinated inspections with the main depot",
            "and the northern dispatch hub prior to shipment clearance.",
        ),
    ],
)
async def test_mid_sentence_leading_continuation_acquires_preceding_chunk(monkeypatch, prev_text, anchor_text):
    """MID_SENTENCE_LEADING_CONTINUATION: chunks starting with 'และ...' / 'and ...' fetch chunk_index - 1."""
    from tests.test_lean_answer import planned

    prev_chunk = RetrievedParentChunk(
        id="c-prev", document_id="guide", ingestion_run_id="active", chunk_index=4, text=prev_text,
    )
    anchor_chunk = RetrievedParentChunk(
        id="c-anchor", document_id="guide", ingestion_run_id="active", chunk_index=5, text=anchor_text,
    )
    fetch_page = AsyncMock(return_value=SimpleNamespace(status="ok", parents=[prev_chunk]))
    monkeypatch.setattr(retrieval, "fetch_active_parent_page", fetch_page)
    trace = {}
    res = await retrieval._include_boundary_continuations(
        [anchor_chunk],
        available=[anchor_chunk],
        plan=planned(anchor_text).plan,
        organization_id="org",
        bot_id="bot",
        supabase=object(),
        context_budget_chars=2000,
        trace=trace,
    )
    fetch_page.assert_awaited_once()
    assert fetch_page.await_args.kwargs["start_chunk_index"] == 4
    assert [p.id for p in res] == ["c-prev", "c-anchor"]
    assert trace["boundary_continuations"][-1]["reason"] == "preceding_continuation_included"


@pytest.mark.asyncio
async def test_mid_sentence_leading_continuation_respects_budget_ownership_and_standalone_starts(monkeypatch):
    """Unauthorized prev doc, tight context budget, and standalone sentences do not over-fetch chunk_index - 1."""
    from tests.test_lean_answer import planned

    prev_unauth = RetrievedParentChunk(
        id="c-unauth", document_id="secret-doc", ingestion_run_id="active", chunk_index=2, text="Secret lead.",
    )
    anchor = RetrievedParentChunk(
        id="c-anchor", document_id="guide", ingestion_run_id="active", chunk_index=3,
        text="and the maintenance bay operates on Fridays.",
    )
    p = planned(anchor.text)
    p = replace(p, plan=replace(p.plan, resolved_documents=(SimpleNamespace(id="guide"),)))
    # Different document_id won't match prev_adjacent, verify tight budget rejection when same document_id:
    prev_same = RetrievedParentChunk(
        id="c-prev-big", document_id="guide", ingestion_run_id="active", chunk_index=2, text="x" * 200,
    )
    trace_budget = {}
    res_budget = await retrieval._include_boundary_continuations(
        [anchor],
        available=[prev_same, prev_unauth, anchor],
        plan=p.plan,
        organization_id="org",
        bot_id="bot",
        supabase=None,
        context_budget_chars=len(anchor.text) + 10,
        trace=trace_budget,
    )
    assert [x.id for x in res_budget] == ["c-anchor"]
    assert trace_budget["boundary_continuations"][-1]["reason"] == "context_budget_exceeded"

    standalone_th = RetrievedParentChunk(
        id="c-th-standalone", document_id="guide", ingestion_run_id="active", chunk_index=3,
        text="นอกจากนี้ ระบบยังรองรับการสำรองข้อมูลอัตโนมัติ",
    )
    standalone_en = RetrievedParentChunk(
        id="c-en-standalone", document_id="guide", ingestion_run_id="active", chunk_index=3,
        text="And the secondary backup operates every evening.",
    )
    fetch_page = AsyncMock()
    monkeypatch.setattr(retrieval, "fetch_active_parent_page", fetch_page)
    for st in (standalone_th, standalone_en):
        tr = {}
        out = await retrieval._include_boundary_continuations(
            [st], available=[st], plan=p.plan, organization_id="org", bot_id="bot",
            supabase=object(), context_budget_chars=2000, trace=tr,
        )
        assert [x.id for x in out] == [st.id]
    fetch_page.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prev_text,anchor_text,next_text",
    [
        (
            "หน่วยงานหลัก ได้แก่ กรมเทคโนโลยีดิจิทัล ร่วมกับ",
            "และสถาบันข้อมูลแห่งชาติ เพื่อยกระดับระบบและ",
            "จัดทำมาตรฐานกลางให้ครบถ้วนสมบูรณ์.",
        ),
        (
            "The central inspection board partnered with",
            "and the regional transport lab to draft and",
            "publish the joint calibration protocol.",
        ),
    ],
)
async def test_combined_forward_and_backward_boundary_continuations_bilingual(monkeypatch, prev_text, anchor_text, next_text):
    """Forward continuation inclusion must not starve backward leading-continuation acquisition."""
    from tests.test_lean_answer import planned

    c_prev = RetrievedParentChunk(id="c-prev", document_id="guide", ingestion_run_id="active", chunk_index=12, text=prev_text)
    c_anchor = RetrievedParentChunk(id="c-anchor", document_id="guide", ingestion_run_id="active", chunk_index=13, text=anchor_text)
    c_next = RetrievedParentChunk(id="c-next", document_id="guide", ingestion_run_id="active", chunk_index=14, text=next_text)
    p = planned(anchor_text)
    pl = replace(
        p.plan,
        resolved_documents=(SimpleNamespace(id="guide", name="guide.pdf", active_ingestion_run_id="active", title_identities=()),),
    )

    tr = {}
    res = await retrieval._include_boundary_continuations(
        [c_anchor],
        available=[c_prev, c_anchor, c_next],
        plan=pl,
        organization_id="org",
        bot_id="bot",
        supabase=None,
        context_budget_chars=5000,
        trace=tr,
    )
    assert [c.id for c in res] == ["c-prev", "c-anchor", "c-next"]
    reasons = [d["reason"] for d in tr["boundary_continuations"]]
    assert "adjacent_source_included" in reasons
    assert "preceding_continuation_included" in reasons

    # Second backward anchor is bounded to +1 preceding chunk, and unauthorized doc is blocked.
    c_prev2 = RetrievedParentChunk(id="c-prev2", document_id="guide", ingestion_run_id="active", chunk_index=20, text="Lead section with")
    c_anchor2 = RetrievedParentChunk(id="c-anchor2", document_id="guide", ingestion_run_id="active", chunk_index=21, text="and second hub.")
    tr_cap = {}
    res_cap = await retrieval._include_boundary_continuations(
        [c_anchor, c_anchor2],
        available=[c_prev, c_anchor, c_next, c_prev2, c_anchor2],
        plan=pl,
        organization_id="org",
        bot_id="bot",
        supabase=None,
        context_budget_chars=5000,
        trace=tr_cap,
    )
    assert [c.id for c in res_cap] == ["c-prev", "c-anchor", "c-next", "c-anchor2"]
    assert tr_cap["boundary_continuations"][-1]["reason"] == "boundary_extra_chunk_limit"

    pl_other = replace(
        p.plan,
        resolved_documents=(SimpleNamespace(id="other-doc", name="other.pdf", active_ingestion_run_id="active", title_identities=()),),
    )
    tr_unauth = {}
    res_unauth = await retrieval._include_boundary_continuations(
        [c_anchor],
        available=[c_prev, c_anchor],
        plan=pl_other,
        organization_id="org",
        bot_id="bot",
        supabase=None,
        context_budget_chars=5000,
        trace=tr_unauth,
    )
    assert [c.id for c in res_unauth] == ["c-anchor"]
    assert any(d["reason"] == "continuation_ownership_unproven" for d in tr_unauth["boundary_continuations"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lead_text", "expect_backward"),
    [
        ("อันดับที่ 1 เป็นข้อกำหนดหลักของระบบ", False),
        ("อันนี้คือข้อกำหนดหลักของระบบ", False),
        ("อันตรายจากสารเคมีต้องรายงานทันที", False),
        ("อันเนื่องมาจากข้อตกลงเดิมที่กำหนดไว้", True),
    ],
)
async def test_thai_andap_standalone_starter_does_not_trigger_backward_fetch(monkeypatch, lead_text, expect_backward):
    """Standalone Thai 'อัน...' starters must not match leading continuation prefix and pull chunk_index - 1."""
    from tests.test_lean_answer import planned

    c_prev = RetrievedParentChunk(
        id="c-prev-th",
        document_id="guide",
        ingestion_run_id="active",
        chunk_index=2,
        text="บริบทก่อนหน้านี้เป็นหัวข้อแยกต่างหาก.",
    )
    c_anchor = RetrievedParentChunk(
        id="c-anchor-th",
        document_id="guide",
        ingestion_run_id="active",
        chunk_index=3,
        text=lead_text,
    )
    p = planned(lead_text)
    pl = replace(
        p.plan,
        resolved_documents=(SimpleNamespace(id="guide", name="guide.pdf", active_ingestion_run_id="active", title_identities=()),),
    )

    tr: dict = {}
    res = await retrieval._include_boundary_continuations(
        [c_anchor],
        available=[c_prev, c_anchor],
        plan=pl,
        organization_id="org",
        bot_id="bot",
        supabase=None,
        context_budget_chars=5000,
        trace=tr,
    )
    expected_ids = ["c-prev-th", "c-anchor-th"] if expect_backward else ["c-anchor-th"]
    assert [c.id for c in res] == expected_ids

    # Also verify missing c_prev never triggers fetch_active_parent_page for standalone starters.
    fetch_prev = AsyncMock(return_value=SimpleNamespace(status="ok", parents=[c_prev]))
    monkeypatch.setattr(retrieval, "fetch_active_parent_page", fetch_prev)
    res_remote = await retrieval._include_boundary_continuations(
        [c_anchor],
        available=[c_anchor],
        plan=pl,
        organization_id="org",
        bot_id="bot",
        supabase=object(),
        context_budget_chars=5000,
        trace={},
    )
    assert [c.id for c in res_remote] == expected_ids
    if expect_backward:
        fetch_prev.assert_awaited_once()
    else:
        fetch_prev.assert_not_awaited()


@pytest.mark.parametrize(
    ("domain_title", "p1_text", "p2_text", "p2c_text", "p3_text", "p3c_text", "p4_text", "p5_text"),
    [
        (
            "Workshop Operations Guide",
            "Workshop safety officer approves crane lifts.",
            "Daily lathe sweeping schedule begins at morning bell.",
            "Additional broom cabinet notes and mop storage checklist.",
            "Compressor drain valve inspection log format.",
            "Secondary condensate tray cleaning reminder.",
            "General locker key return window closes at dusk.",
            "Emergency coolant shutoff valve maximum torque is 45 Nm.",
        ),
        (
            "คู่มือปฏิบัติงานท่าเรือ",
            "เจ้าหน้าที่ความปลอดภัยท่าเรือเป็นผู้ตรวจสอบเครนยกตู้สินค้า",
            "ตารางทำความสะอาดลานจอดรถบรรทุกประจำวัน",
            "รายละเอียดตู้เก็บไม้กวาดและอุปกรณ์ทำความสะอาดสำรอง",
            "แบบฟอร์มบันทึกการระบายความดันท่ออัดอากาศ",
            "หมายเหตุเพิ่มเติมเรื่องถาดรองน้ำทิ้งประจำสัปดาห์",
            "กำหนดเวลาคืนกุญแจตู้เก็บของประจำกะเย็น",
            "ค่าแรงบิดวาล์วตัดระบบฉุกเฉินสูงสุดคือ 45 Nm",
        ),
    ],
)
def test_prepare_lean_context_single_slot_packs_primary_anchors_before_secondary_continuations(
    monkeypatch,
    domain_title: str,
    p1_text: str,
    p2_text: str,
    p2c_text: str,
    p3_text: str,
    p3c_text: str,
    p4_text: str,
    p5_text: str,
):
    """ANCHOR_FIRST_CONTEXT_BUDGET_PACKING: single-slot query preserves P5 primary gold over filler continuations."""
    import json as _json
    from tests.test_lean_answer import planned

    plan, slots = property_plan(domain_title, p1_text, p5_text)
    single_slot_plan = replace(
        plan,
        answer_spec=replace(plan.answer_spec, requested_fields=(plan.answer_spec.requested_fields[0],)),
        evidence_slot_plan=replace(plan.evidence_slot_plan, slots=(slots[0],)),
    )
    base_chunk = lambda cid, idx, text, slot_ids=(): RetrievedParentChunk(
        id=cid, document_id="doc-guide", ingestion_run_id="active", chunk_index=idx, text=text, evidence_slot_ids=slot_ids,
    )
    p1 = base_chunk("p1", 0, p1_text, (slots[0].slot_id,))
    p2 = base_chunk("p2", 10, p2_text)
    p2_cont = base_chunk("p2-cont", 11, p2c_text)
    p3 = base_chunk("p3", 20, p3_text)
    p3_cont = base_chunk("p3-cont", 21, p3c_text)
    p4 = base_chunk("p4", 30, p4_text)
    p5 = base_chunk("p5", 40, p5_text)

    ordered = [p1, p2, p2_cont, p3, p3_cont, p4, p5]
    trace = {
        "per_slot_candidate_ids": {slots[0].slot_id: ["p1"]},
        "boundary_continuations": [
            {"anchor_id": "p2", "continuation_id": "p2-cont", "included": True, "reason": "adjacent_source_included"},
            {"anchor_id": "p3", "continuation_id": "p3-cont", "included": True, "reason": "adjacent_source_included"},
        ],
    }
    p = planned(p1_text, query=single_slot_plan.standalone_query)
    p = replace(
        p,
        plan=single_slot_plan,
        rag_result=replace(p.rag_result, parent_chunks=ordered, retrieval_trace=trace),
    )
    monkeypatch.setattr(
        lean,
        "_prompt_fits",
        lambda messages, _reserve: len(_json.loads(messages[-1]["content"])["sources"]) <= 5,
    )
    bounded = lean.prepare_lean_context(p)
    kept_ids = [c.id for c in bounded.rag_result.parent_chunks]
    assert kept_ids == ["p1", "p2", "p3", "p4", "p5"]
    assert set(bounded.rag_result.context_omitted_parent_ids) == {"p2-cont", "p3-cont"}
    decisions = bounded.rag_result.retrieval_trace["context_budget"]["candidate_decisions"]
    assert len(decisions) == len(ordered)
    omitted_reasons = {d["parent_id"]: d["reason"] for d in decisions if not d["selected"]}
    assert omitted_reasons == {"p2-cont": "context_budget_exceeded", "p3-cont": "context_budget_exceeded"}


@pytest.mark.parametrize(
    ("header_text", "row_text", "p2_text", "p2c_text", "p3_text", "p4_text"),
    [
        (
            "[Table header w1.t1]\nWorkshop Pump | Max Torque\n[/Table header w1.t1]",
            "[Table row w1.t1.r1]\nPump B | 45 Nm\n[/Table row w1.t1.r1]",
            "Second section general maintenance overview.",
            "Extended warehouse continuation paragraph " * 4,
            "Third section calibration procedure summary.",
            "Fourth section emergency shutoff rule.",
        ),
        (
            "[Table header h1.t2]\nรหัสท่าเทียบเรือ | ค่าธรรมเนียม\n[/Table header h1.t2]",
            "[Table row h1.t2.r1]\nHarbor-B4 | 500 บาท\n[/Table row h1.t2.r1]",
            "หัวข้อที่ 2 ภาพรวมการซ่อมบำรุงทั่วไป",
            "ส่วนขยายเพิ่มเติมของหัวข้อที่ 2 ที่ใช้ความยาวมาก " * 4,
            "หัวข้อที่ 3 สรุปขั้นตอนการสอบเทียบเครื่องวัด",
            "หัวข้อที่ 4 ระเบียบการตัดระบบฉุกเฉิน",
        ),
    ],
)
def test_prepare_lean_context_zero_slot_keeps_primaries_and_protected_table_header(
    monkeypatch,
    header_text: str,
    row_text: str,
    p2_text: str,
    p2c_text: str,
    p3_text: str,
    p4_text: str,
):
    """ANCHOR_FIRST_CONTEXT_BUDGET_PACKING: zero-slot keeps all primaries before secondary continuations, while rank-1 table header stays adjacent."""
    import json as _json
    from tests.test_lean_answer import planned

    # Scenario 1: 4 primary anchors + P2 huge continuation, budget fits 4 chunks -> P1..P4 all survive.
    base = lambda cid, idx, text: RetrievedParentChunk(
        id=cid, document_id="doc-harbor", ingestion_run_id="active", chunk_index=idx, text=text,
    )
    q_plan = planned(row_text, query="What is the rule?")
    q_plan = replace(q_plan, plan=replace(q_plan.plan, evidence_slot_plan=None))
    c1, c2, c2_cont, c3, c4 = base("p1", 0, "Primary rule 1."), base("p2", 10, p2_text), base("p2-cont", 11, p2c_text), base("p3", 20, p3_text), base("p4", 30, p4_text)
    tr1 = {
        "boundary_continuations": [
            {"anchor_id": "p2", "continuation_id": "p2-cont", "included": True, "reason": "adjacent_source_included"},
        ],
    }
    p_zero = replace(q_plan, rag_result=replace(q_plan.rag_result, parent_chunks=[c1, c2, c2_cont, c3, c4], retrieval_trace=tr1))
    monkeypatch.setattr(
        lean,
        "_prompt_fits",
        lambda messages, _reserve: len(_json.loads(messages[-1]["content"])["sources"]) <= 4,
    )
    bounded_zero = lean.prepare_lean_context(p_zero)
    assert [c.id for c in bounded_zero.rag_result.parent_chunks] == ["p1", "p2", "p3", "p4"]
    assert bounded_zero.rag_result.context_omitted_parent_ids == ("p2-cont",)

    # Scenario 2: P1 orphan row has preceding table header (chunk 4 before chunk 5) + P2 + P2_cont + P3; budget fits 3 chunks -> [P1_hdr, P1, P2].
    p1_hdr = base("p1-hdr", 4, header_text)
    p1_row = base("p1", 5, row_text)
    tr2 = {
        "boundary_continuations": [
            {"anchor_id": "p1", "continuation_id": "p1-hdr", "included": True, "reason": "preceding_table_header_included"},
            {"anchor_id": "p2", "continuation_id": "p2-cont", "included": True, "reason": "adjacent_source_included"},
        ],
    }
    p_hdr = replace(q_plan, rag_result=replace(q_plan.rag_result, parent_chunks=[p1_hdr, p1_row, c2, c2_cont, c3], retrieval_trace=tr2))
    monkeypatch.setattr(
        lean,
        "_prompt_fits",
        lambda messages, _reserve: len(_json.loads(messages[-1]["content"])["sources"]) <= 3,
    )
    bounded_hdr = lean.prepare_lean_context(p_hdr)
    assert [c.id for c in bounded_hdr.rag_result.parent_chunks] == ["p1-hdr", "p1", "p2"]
    assert set(bounded_hdr.rag_result.context_omitted_parent_ids) == {"p2-cont", "p3"}

