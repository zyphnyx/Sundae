"""Synthetic unit tests for Phase B structural disambiguation and verification improvements."""
import pytest
from app.utils.document_structure import (
    LocatorMention,
    LocatorResolutionStatus,
    LocatorSpecificity,
    StructuralAnchor,
)
from app.services.locator_resolver import _resolve_one, _is_penalty_or_cross_reference_anchor
from app.services.lean_verification import (
    _literal_list_item_key,
    _ocr_glyph_entity_in_source,
    check_claim,
    LeanDraft,
    LeanClaim,
    LeanQuote,
    numbers,
)
from types import SimpleNamespace


def test_locator_penalty_cross_reference_disambiguation():
    primary_anchor = StructuralAnchor(
        document_id="doc-1",
        ingestion_run_id="run-1",
        parent_id="p-1",
        chunk_index=1,
        raw_heading="มาตรา ๑๐ คำนิยามและขอบเขต",
        kind="article",
        ordinal="10",
        title="คำนิยามและขอบเขต",
        document_name="law.pdf",
        page_start=5,
        page_end=6,
        structural_level=3,
        anchor_id="anchor:primary",
    )
    penalty_anchor = StructuralAnchor(
        document_id="doc-1",
        ingestion_run_id="run-1",
        parent_id="p-2",
        chunk_index=20,
        raw_heading="มาตรา ๑๐ มาตรา ๑๒ มาตรา ๑๕ ต้องระวางโทษปรับไม่เกินหนึ่งแสนบาท",
        kind="article",
        ordinal="10",
        title="มาตรา ๑๒ มาตรา ๑๕ ต้องระวางโทษปรับไม่เกินหนึ่งแสนบาท",
        document_name="law.pdf",
        page_start=25,
        page_end=26,
        structural_level=3,
        anchor_id="anchor:penalty",
    )

    assert _is_penalty_or_cross_reference_anchor(primary_anchor) is False
    assert _is_penalty_or_cross_reference_anchor(penalty_anchor) is True

    mention = LocatorMention(
        raw_text="มาตรา ๑๐",
        span=(0, 8),
        kind="article",
        ordinal="10",
        specificity=LocatorSpecificity.EXACT,
    )
    resolution = _resolve_one(mention, (primary_anchor, penalty_anchor))
    assert resolution.status == LocatorResolutionStatus.RESOLVED
    assert len(resolution.selected) == 1
    assert resolution.selected[0].anchor_id == "anchor:primary"
    assert resolution.reason == "exact_kind_and_ordinal_primary_disambiguated"


def test_governing_negative_prefix_stripping():
    claim_text = (
        "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ ไม่ใช้บังคับแก่"
        "การพิจารณาพิพากษาคดีของศาล"
    )
    candidate_text = "(๕) การพิจารณาพิพากษาคดีของศาล"

    claim_key = _literal_list_item_key(claim_text)
    candidate_key = _literal_list_item_key(candidate_text, source_unit=True)

    assert claim_key == candidate_key


def test_ocr_glyph_thai_sara_am_to_sara_aa_matching():
    # Synthetic entity with 'การ' and OCR corruption 'กำร' / 'ค้ำ'
    entity = "ธุรกิจการค้าระหว่างประเทศ"
    source = "2.1 ธุรกิจกำรค้ำระหว่ำงประเทศ ดำเนินการพาณิชย์"

    assert _ocr_glyph_entity_in_source(entity, source) is True


def test_question_date_day_number_admitted():
    parent_text = (
        "รายงานผลการประชุมประจำปี เมื่อวันที่ 15 มีนาคม 2568 "
        "คณะกรรมการมีมติเห็นชอบข้อเสนอด้วยคะแนน 5 ต่อ 0"
    )
    parent = SimpleNamespace(
        id="p-1",
        text=parent_text,
        document_id="doc-1",
        document_name="report_2568.pdf",
        ingestion_run_id="run-1",
        chunk_index=0,
    )

    quote = LeanQuote(source=1, span_id="s1.b1", quote="คณะกรรมการมีมติเห็นชอบข้อเสนอด้วยคะแนน 5 ต่อ 0")
    quote._unit_citation = True

    claim = LeanClaim(
        text="ในการประชุมวันที่ 15 มีนาคม 2568 คณะกรรมการมีมติเห็นชอบ (5 ต่อ 0)",
        evidence=[1],
        entities=[],
    )
    draft = LeanDraft(status="answered", missing_fields=[], evidence=[quote], claims=[claim])

    question = "ในการประชุมเมื่อวันที่ 15 มีนาคม 2568 คณะกรรมการมีมติอย่างไร และด้วยคะแนนเสียงเท่าใด?"
    q_nums = numbers(question)

    checked, reason = check_claim(
        claim,
        draft,
        {1},
        [parent],
        q_nums,
        planned_question=question,
    )
    assert reason is None
    assert checked is not None
