"""Thai clause wording must survive planning, transformation and evidence binding."""
from unittest.mock import AsyncMock, patch
from dataclasses import replace

import pytest

from app.services.query_orchestrator import build_query_plan
from app.services.query_transformer import (
    ThaiDocumentSelector, extract_thai_document_selectors, transform_query,
)
from app.core.config import get_settings
from app.services.rag_pipeline import (
    RerankedResult, _slot_binding_for_parent, annotate_result_with_slot_plan,
)
from app.services.vector_search import MatchedChildChunk, RetrievedParentChunk
from app.utils.document_structure import extract_locator_mentions
from app.utils.query_intent import QueryIntent


QUERIES = (
    "ข้อที่ 18 เขียนว่าอะไร", "ข้อที่18 เขียนว่าอะไร", "ข้อ ที่ 18 เขียนว่าอะไร",
    "ข้อที่ ๑๘ คืออะไร", "ช่วยบอกข้อที่ 18 หน่อย", "ข้อ 18 เขียนว่าอะไร",
)


def article_parent(number: int) -> RetrievedParentChunk:
    text = f"ข้อ {number}. กรรมการพ้นจากตำแหน่งเมื่อ\n- (1) ลาออก\n- (2) ศาลมีคำสั่งให้ออก"
    child = MatchedChildChunk(
        id=f"child-{number}", parent_id=f"parent-{number}", document_id="doc",
        ingestion_run_id="active-run", text=text, page_start=10, page_end=10,
    )
    return RetrievedParentChunk(
        id=child.parent_id, document_id="doc", document_name="policy.pdf", text=text,
        ingestion_run_id="active-run", matched_children=[child], source_children=[child],
        page_start=10, page_end=10,
    )


@pytest.mark.parametrize("query", QUERIES)
def test_thai_article_alias_has_typed_slot_and_binds_only_requested_article(query):
    plan = build_query_plan(query)
    assert plan.effective_intent is QueryIntent.SECTION_LOOKUP
    assert plan.standalone_query == query
    slot, = plan.evidence_slot_plan.slots
    assert slot.obligation_kind == "structural_locator"
    assert [(c.kind, c.ordinal) for c in slot.locator_constraints] == [("article", "18")]
    assert _slot_binding_for_parent(article_parent(18), slot)
    assert not _slot_binding_for_parent(article_parent(19), slot)


@pytest.mark.parametrize("query", QUERIES)
@pytest.mark.parametrize("mode", ("rules", "hybrid", "llm"))
@pytest.mark.asyncio
async def test_transformation_preserves_article_alias_without_llm(query, mode):
    settings = get_settings().model_copy(update={"query_transform_mode": mode})
    with patch("app.services.query_transformer.get_settings", return_value=settings), \
         patch("app.services.query_transformer._transform_with_ollama", new_callable=AsyncMock) as llm:
        result = await transform_query(query)
    llm.assert_not_called()
    assert not result.used_llm
    assert result.lexical_query == "ข้อ 18"
    assert extract_thai_document_selectors(query) == (ThaiDocumentSelector("article", 18),)


@pytest.mark.parametrize("query", ("หัวข้อที่ 18", "ข้อกำหนดที่ 18", "รายการที่ 18"))
def test_generic_numbered_heading_does_not_infer_article_kind(query):
    mention, = extract_locator_mentions(query)
    assert mention.ordinal == "18"
    assert mention.kind is None


@pytest.mark.parametrize("query", ("ข้อที่ควรทราบ", "ข้อมูล 18 รายการ", "กรรมการอายุ 18 ปี"))
def test_non_locator_prose_does_not_invent_an_article(query):
    assert not extract_locator_mentions(query)


def test_article_alias_does_not_change_section_or_comparison_kind():
    plan = build_query_plan("เปรียบเทียบข้อที่ 18 กับข้อที่ 19")
    assert plan.effective_intent is QueryIntent.COMPARISON
    assert [(m.kind, m.ordinal) for m in plan.locator_plan.mentions] == [
        ("article", "18"), ("article", "19"),
    ]
    plan = build_query_plan("หมวดที่ 18 กล่าวถึงอะไร")
    assert [(m.kind, m.ordinal) for m in plan.locator_plan.mentions] == [("section", "18")]


@pytest.mark.parametrize("verb", ("เขียนว่าอะไร", "เขียนไว้ว่าอะไร", "ระบุว่าอะไร", "กล่าวว่าอะไร"))
def test_asking_for_clause_text_requests_literal_extraction(verb):
    assert build_query_plan(f"ข้อที่ 18 {verb}").answer_spec.operation == "extract"


@pytest.mark.parametrize("verb", ("อธิบายความหมาย", "สรุปสาระสำคัญ", "ตีความ"))
def test_explanation_and_summary_requests_still_require_synthesis(verb):
    assert build_query_plan(f"{verb}ของข้อที่ 18").answer_spec.operation != "extract"


def test_structural_merge_upgrades_partial_semantic_binding_to_complete_slice():
    plan = build_query_plan("ข้อที่ 18 เขียนว่าอะไร")
    slot, = plan.evidence_slot_plan.required_slots
    semantic = article_parent(18)
    old_bindings = _slot_binding_for_parent(semantic, slot)
    assert old_bindings
    full_text = semantic.text + "\nข้อ 18. กรรมการพ้นจากตำแหน่งเมื่อ\n- (3) สัญญาจ้างสิ้นสุดลง"
    structural = replace(
        semantic, text=full_text, slot_evidence_bindings=old_bindings,
        structurally_required=True, structural_slice_id="article-18-slice",
        structural_scope_id="article-18", structural_group_ids=("article-18",),
        source_start_offset=0, source_end_offset=len(full_text),
    )
    result = annotate_result_with_slot_plan(
        RerankedResult(parent_chunks=[structural], surviving_texts=[full_text]),
        plan.evidence_slot_plan,
    )
    assert result.surviving_texts == [full_text]
    binding, = result.parent_chunks[0].slot_evidence_bindings
    assert binding.binding_kind == "validated_structural_slice"
    assert binding.source_unit_id == "article-18-slice"
    assert binding.raw_surface == full_text


def test_structural_slice_takes_precedence_over_a_topic_heading_fragment():
    plan = build_query_plan("ข้อที่ 18 เขียนว่าอะไร")
    slot, = plan.evidence_slot_plan.required_slots
    parent = article_parent(18)
    parent = replace(
        parent, structurally_required=True, structural_slice_id="article-18-slice",
        source_start_offset=0, source_end_offset=len(parent.text),
    )
    binding, = _slot_binding_for_parent(parent, slot)
    assert binding.binding_kind == "validated_structural_slice"
    assert binding.raw_surface == parent.text
