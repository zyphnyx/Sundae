"""Synthetic relevance regressions; no historical retrieval parity claim."""
from scripts.evaluate_fresh_answer_boundaries import evaluate
import pytest


def test_thai_explicit_topic_particles_do_not_hide_source_owned_answer():
    result = evaluate(dict(id="thai-particle-development", family="context",
        query="แล้วระยะเวลารับประกันล่ะ",
        previous_query="มีค่าจัดส่งเท่าไหร่",
        sources=["ระยะเวลารับประกัน: 9 เดือน ยกเว้นความเสียหายจากน้ำ"],
        candidate="ระยะเวลารับประกัน: 9 เดือน ยกเว้นความเสียหายจากน้ำ [1]",
        expected={"mode":"answer","contains":["9", "ยกเว้นความเสียหายจากน้ำ"]}))
    assert result["passed"], result["errors"]


def test_explicit_leave_topic_with_synthetic_source_and_unrelated_history():
    result = evaluate(dict(id="leave-development", family="context",
        query="แล้ววันพักร้อนเริ่มต้นล่ะ", previous_query="สำนักงานเปิดกี่โมง",
        sources=["ลาพักร้อน: เริ่มต้น 8 วัน ตามอายุงาน"],
        candidate="ลาพักร้อน: เริ่มต้น 8 วัน ตามอายุงาน [1]",
        expected={"mode":"answer","contains":["8", "ตามอายุงาน"]}))
    assert result["passed"], result["errors"]


@pytest.mark.parametrize("query", ["แล้ววันพักร้อนเริ่มต้นล่ะ", "แล้วค่าเช่าอุปกรณ์ล่ะ"])
def test_explicit_thai_topic_does_not_accept_previous_topic_source(query):
    source = "การลาออก: ต้องแจ้งล่วงหน้า 20 วัน"
    result = evaluate(dict(id="thai-negative-development", family="context", query=query,
        previous_query="การลาออกต้องแจ้งล่วงหน้ากี่วัน", sources=[source],
        candidate=source + " [1]", expected={"mode":"abstain"}))
    assert result["passed"], result["errors"]


def test_unrelated_source_cannot_answer_opening_time():
    source = "การแจ้งลาออก: ต้องแจ้งล่วงหน้าไม่น้อยกว่า 30 วัน โดยยื่นเป็นลายลักษณ์อักษร"
    result = evaluate(dict(id="development-only", family="relevance", query="สำนักงานเปิดกี่โมง",
                           sources=[source], candidate=source + " [1]", expected={"mode": "abstain"}))
    assert result["passed"], result["errors"]


def test_unrelated_answer_in_parent_with_time_value_is_rejected():
    source = ("กฎระเบียบการปฏิบัติงาน เวลาทำงาน: Core Hours: 09:00 - 18:00 น. "
              "การแจ้งลาออก: ต้องแจ้งล่วงหน้าไม่น้อยกว่า 30 วัน โดยยื่นเป็นลายลักษณ์อักษร")
    candidate = "การแจ้งลาออก: ต้องแจ้งล่วงหน้าไม่น้อยกว่า 30 วัน โดยยื่นเป็นลายลักษณ์อักษร [1]"
    result = evaluate(dict(id="development-mixed-parent", family="relevance", query="สำนักงานเปิดกี่โมง",
                           sources=[source], candidate=candidate, expected={"mode": "abstain"}))
    assert result["passed"], result["errors"]


@pytest.mark.parametrize("serialized", [False, True])
def test_supplied_binding_and_draft_cannot_bypass_topic(serialized):
    from app.services.query_orchestrator import build_query_plan, PlannedRetrieval
    from app.services.query_transformer import fallback_transformed_query
    from app.services.rag_pipeline import RerankedResult
    from app.services.vector_search import RetrievedParentChunk
    from app.services.evidence_slots import SlotEvidenceBinding, CanonicalAnswerDraft, CanonicalClaimDraft, edge_from_slot_binding
    from app.services.grounded_answer import finalize_generated_answer
    query = "สำนักงานเปิดกี่โมง"
    source = "เวลาฝึกอบรม: 09:00 น. การลาออกต้องแจ้งล่วงหน้า 30 วัน"
    plan = build_query_plan(query)
    binding = SlotEvidenceBinding(slot_id=plan.evidence_slot_plan.required_slot_ids[0],
        evidence_id="p", source_unit_id="p:span", parent_id="p", source_index=1,
        raw_surface=source, normalized_surface=source, document_id="d",
        start_offset=0, end_offset=len(source), binding_kind="validated_parent_span")
    parent = RetrievedParentChunk(id="p", document_id="d", text=source,
                                  slot_evidence_bindings=(binding,))
    draft = CanonicalAnswerDraft(claims=(CanonicalClaimDraft(text=source,
        slot_ids=(binding.slot_id,), evidence_edges=(edge_from_slot_binding(binding, source_index=1),),
        source_surface_values=(source,)),), required_slot_ids=(binding.slot_id,),
        rendered_answer=source + " [1]", operation="extract", completeness_policy="all_required")
    planned = PlannedRetrieval(plan=plan, query_embedding=[],
        transformed_query=fallback_transformed_query(query, "offline"),
        rag_result=RerankedResult(parent_chunks=[parent], surviving_texts=[source]))
    final = finalize_generated_answer(source + " [1]", planned,
                                     canonical_draft=draft.to_dict() if serialized else draft)
    assert not final.parent_chunks
    assert "[1]" not in final.answer


@pytest.mark.parametrize("query,source", [
    ("สำนักงานเปิดกี่โมง", "สำนักงานเปิดเวลา 09:00 น."),
    ("What is the operating pressure?", "Operating pressure: 12 bar."),
    pytest.param("What is the storage capacity?", "Storage capacity: 24 crates.",
        marks=pytest.mark.xfail(strict=True, reason="Also fails with baseline 727ed67 ownership functions; unresolved capacity value binding")),
])
def test_relevant_source_remains_answerable(query, source):
    result = evaluate(dict(id="positive-development", family="relevance", query=query,
                           sources=[source], candidate=source + " [1]",
                           expected={"mode": "answer", "contains": [source]}))
    assert result["passed"], result["errors"]


