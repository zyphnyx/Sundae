"""Synthetic characterization tests for Point 2 locator & context disambiguation."""

from __future__ import annotations

import unicodedata

from app.services.lean_retrieval import _matches_context, _opening_document_titles
from app.services.lean_verification import is_entity_clause_echo, is_span_address_mention
from app.services.title_identity import matching_document_ids, split_title_period
from app.services.vector_search import RetrievedParentChunk
from app.utils.document_structure import extract_locator_mentions


def test_opening_document_titles_three_line_combination() -> None:
    text = (
        "หนังสือกิจจา\n"
        "เล่มที่ ๑๐๐ ตอนที่ ๑ ก\n"
        "ราชกิจจาแถลงการณ์\n"
        "๑ มกราคม ๒๕๖๙\n"
        "พระราชบัญญัติ\n"
        "คุ้มครองข้อมูลทดสอบภาครัฐ\n"
        "พ.ศ.๒๕๖๙\n"
        "ภูมิพลอดุลยเดช ป.ร.\n"
    )
    parent = RetrievedParentChunk(
        id="p1",
        document_id="doc1",
        chunk_index=0,
        page_start=1,
        page_end=1,
        text=text,
    )
    titles = _opening_document_titles(parent)
    assert any("พระราชบัญญัติคุ้มครองข้อมูลทดสอบภาครัฐ" in t for t in titles)
    assert any("พระราชบัญญัติคุ้มครองข้อมูลทดสอบภาครัฐพ.ศ.๒๕๖๙" in t for t in titles)


def test_matches_context_general_doc_prefix() -> None:
    context = "ประกาศความเป็นส่วนตัว"
    title = "ประกาศนโยบายความเป็นส่วนตัวของพนักงาน"
    assert _matches_context(title, context) is True


def test_split_title_period_short_year_after_quarter() -> None:
    base, qualifiers = split_title_period("รายงานสถิติทดสอบ Q2-69")
    assert unicodedata.normalize("NFC", base) == unicodedata.normalize("NFC", "รายงานสถิติทดสอบ")
    assert ("quarter", "2") in qualifiers
    assert ("year", "69") in qualifiers


def test_matching_document_ids_with_short_year() -> None:
    class DummyDoc:
        id = "doc-report-2569-q2"
        name = "Statistical_Report_2569_Q2.pdf"
        class TitleId:
            title = "รายงานสถิติทดสอบ"
            ingestion_run_id = "run-01"
            extractor_version = "source-title-v2"
        title_identities = [TitleId()]
        active_ingestion_run_id = "run-01"

    docs = [DummyDoc()]
    matches = matching_document_ids(
        "ตามรายงานในหน้า 10 รายงานสถิติทดสอบ Q2-69 มีตัวเลขใด",
        docs,
        reference_text="รายงานสถิติทดสอบ Q2-69",
    )
    assert matches == ("doc-report-2569-q2",)


def test_span_address_mention_thai_lookalike() -> None:
    assert is_span_address_mention("s1.b1") is True
    assert is_span_address_mention("S2.B5") is True
    assert is_span_address_mention("ส2.b1") is True
    assert is_span_address_mention("ส1.b12") is True
    assert is_span_address_mention("หน่วยงานที่ 1") is False


def test_entity_clause_echo_with_preposition_for() -> None:
    claim_text = "หน่วยงานลงทุนเพื่อความยั่งยืนในอนาคต (Future Fund) ดำเนินการโดยบริษัทจำลอง"
    mention = "หน่วยงานลงทุนเพื่อความยั่งยืนในอนาคต (Future Fund)"
    assert is_entity_clause_echo(mention, claim_text) is False


def test_extract_locator_mentions_does_not_swallow_question_predicate() -> None:
    query = "ตามหัวข้อ 4.2 การกำกับดูแลระบบโครงข่าย (network) ระบบมีมาตรฐานอะไรบ้าง?"
    mentions = extract_locator_mentions(query)
    assert len(mentions) == 1
    assert mentions[0].raw_text == "หัวข้อ 4.2"
    assert mentions[0].ordinal == "4.2"
    assert mentions[0].name is None
