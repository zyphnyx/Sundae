"""Layout-aware ingestion regressions; no OCR model or cloud writes required."""
from types import SimpleNamespace

import pytest
from docling_core.transforms.chunker.hierarchical_chunker import HierarchicalChunker
from docling_core.types.doc import (
    BoundingBox, CoordOrigin, DocItemLabel, DoclingDocument, ProvenanceItem, Size,
)

from app.services.chunking import create_parent_child_chunks_from_segments
from app.services.docling_parser import _canonical_page_segments, _segments_from_conversion
from app.services.native_pdf_extraction import CanonicalBlock, CanonicalPage, ExtractionQualityReport


def _native_page(blocks):
    return CanonicalPage(
        page_number=1, blocks=tuple(blocks),
        plain_text="\n\n".join(b.text for b in blocks),
        extraction_status="native_primary", extractors_used=("pymupdf",),
        fallback_reasons=(), parser_version="test",
        quality_report=ExtractionQualityReport("trusted", 1.0, (), {}, False),
    )


def _line(text, line, *, block=0, x=60, y=None, table_id=None):
    y = 100 + line * 14 if y is None else y
    return CanonicalBlock(
        page_number=1, text=text, bbox=(x, y, x + 200, y + 12), reading_order=line,
        source_block_ids=(f"pymupdf:p1:b{block}:l{line}",),
        table_id=table_id, block_type="table" if table_id else "text",
    )


def test_native_wrapped_paragraph_becomes_one_child_without_losing_source_ids():
    lines = [
        _line("บริษัทให้บริการโทรคมนาคม", 0),
        _line("แก่ประชาชนทั่วประเทศ และ", 1),
        _line("มีสำนักงานใหญ่ในกรุงเทพมหานคร", 2),
    ]
    segments = _canonical_page_segments(_native_page(lines))
    parents = create_parent_child_chunks_from_segments(segments, "test-doc")
    assert len(segments) == 1
    assert len(parents[0].children) == 1
    assert segments[0].text == " ".join(line.text for line in lines)
    assert segments[0].source_block_ids == tuple(b.source_block_ids[0] for b in lines)
    assert (segments[0].page_start, segments[0].page_end) == (1, 1)


@pytest.mark.parametrize("following", [
    _line("ข้อ 2. กรรมการต้องมีคุณสมบัติ", 1),
    _line("• รายการถัดไป", 1),
    _line("(2) สิทธิในการออกเสียง", 1),
    _line("ข้อความคนละย่อหน้า", 1, block=1),
    _line("ข้อความคนละคอลัมน์", 1, x=320, y=100),
    _line("ข้อความหลังช่องว่าง", 1, y=160),
    _line("[Table row 1.2]\nA | B\n[/Table row 1.2]", 1, table_id="table-1"),
])
def test_native_paragraph_grouping_respects_structural_boundaries(following):
    segments = _canonical_page_segments(_native_page([_line("รายละเอียดข้อแรก", 0), following]))
    assert len(segments) == 2
    assert segments[1].text == following.text


def _doc():
    doc = DoclingDocument(name="layout-fixture")
    doc.add_page(page_no=1, size=Size(width=600, height=1000))
    return doc


def _item(doc, text, y, *, label=DocItemLabel.TEXT, page=1):
    return doc.add_text(
        text=text, label=label,
        prov=ProvenanceItem(
            page_no=page, charspan=(0, len(text)),
            bbox=BoundingBox(l=60, t=y, r=540, b=y+18, coord_origin=CoordOrigin.TOPLEFT),
        ),
    )


def _segments(doc):
    return _segments_from_conversion(
        SimpleNamespace(document=doc), HierarchicalChunker(), "fixture.pdf", None,
    )


@pytest.mark.parametrize("stamp", [
    "รับจดทะเบียนเมื่อ 23 พ.ค. 2566",
    "จับจดทะเบียนเมือ2 3 พศ.2566",
    "จิบจดทะเปียนเมีย: 2 3 พ.ค.2566",
    "รับจตทหะเบียนเมือ23พ.ศ.2566",
])
def test_ocr_page_furniture_cannot_become_a_heading_or_an_embedding_child(stamp):
    doc = _doc()
    _item(doc, "กรมพัฒนาธุรกิจการค้า กระทรวงพาณิชย์", 120, label=DocItemLabel.SECTION_HEADER)
    _item(doc, "เลขที่ 11008664006188 วันที่ออกเอกสาร 23 พฤษภาคม 2566 เวลา 15.06 น.", 145)
    _item(doc, stamp, 170, label=DocItemLabel.SECTION_HEADER)
    _item(doc, "หน้า 12 ของจำนวน 16 หน้า", 190)
    _item(doc, "หมวดที่ 4 การประชุมผู้ถือหุ้น", 220, label=DocItemLabel.SECTION_HEADER)
    _item(doc, "ข้อ 35. ผู้ถือหุ้นอาจมอบฉันทะให้บุคคลอื่นเข้าประชุม", 350)
    _item(doc, "ข้อ 36. ที่ประชุมต้องมีองค์ประชุมตามที่กำหนด", 500)
    _item(doc, "ลงลายมือชื่ พันเอก", 800)
    _item(doc, "6Xosle", 805)
    _item(doc, "กรรมการผู้ขอจดทะเบียน", 810)
    _item(doc, "(สมชาย ตัวอย่าง)", 835)
    _item(doc, "Ref:11008664006188", 940)
    _item(doc, "จัดพิมพ์ เมื่อเวลา 15:06 น", 955)
    original = doc.model_dump()

    segments = _segments(doc)
    children = [c for p in create_parent_child_chunks_from_segments(segments, "test") for c in p.children]
    text = "\n".join(c.text for c in children)
    assert "ข้อ 35." in text and "ข้อ 36." in text and "หมวดที่ 4" in text
    for furniture in (stamp, "Ref:", "6Xosle", "จดทะเบียน", "สมชาย", "หน้า 12", "จัดพิมพ์", "11008664006188"):
        assert furniture not in text
    assert all(c.page_start == c.page_end == 1 for c in children)
    assert doc.model_dump() == original  # Canonical source remains available for audit.


def test_body_registration_facts_short_codes_and_references_are_preserved():
    doc = _doc()
    _item(doc, "ประวัติการจดทะเบียน", 120, label=DocItemLabel.SECTION_HEADER)
    _item(doc, "บริษัทจดทะเบียนเมื่อ 7 มกราคม 2564", 400)
    _item(doc, "Ref:11008664006188", 450)
    _item(doc, "IT423", 480)
    _item(doc, "15%", 500)
    _item(doc, "ข้อ 54. ตราประทับของบริษัทเป็นดังนี้", 780)
    _item(doc, "หมายเหตุประกอบงบการเงิน", 900, label=DocItemLabel.FOOTNOTE)
    text = "\n".join(s.text for s in _segments(doc))
    for value in ("บริษัทจดทะเบียนเมื่อ 7 มกราคม 2564", "Ref:11008664006188", "IT423", "15%", "ข้อ 54.", "หมายเหตุประกอบ"):
        assert value in text


def test_furniture_only_page_does_not_return_as_markdown_fallback():
    doc = _doc()
    _item(doc, "รับจดทะเบียนเมื่อ 23 พ.ค. 2566", 170, label=DocItemLabel.SECTION_HEADER)
    _item(doc, "Ref:11008664006188", 950)
    assert _segments(doc) == []


def test_body_signature_instructions_and_references_near_page_bottom_are_preserved():
    doc = _doc()
    _item(doc, "ผู้ถือหุ้นต้องลงลายมือชื่อในหนังสือมอบฉันทะ", 780)
    _item(doc, "และส่งหนังสือให้ประธานก่อนเข้าประชุม", 805)
    _item(doc, "Ref:11008664006188", 835)
    text = "\n".join(s.text for s in _segments(doc))
    for value in ("ผู้ถือหุ้นต้องลงลายมือชื่อ", "และส่งหนังสือ", "Ref:11008664006188"):
        assert value in text


def test_inset_scan_furniture_uses_corroborating_layout_not_absolute_page_edge():
    doc = _doc()
    _item(doc, "กรมพัฒนาธุรกิจการค้า กระทรวงพาณิชย์", 120)
    _item(doc, "เลขที่ 11008664006188 วันที่ออกเอกสาร 23 พฤษภาคม 2566", 125)
    _item(doc, "(นางสาว ตัวอย่าง) นายทะเบียน", 160, label=DocItemLabel.SECTION_HEADER)
    _item(doc, "หมวดที่ 4 การประชุมผู้ถือหุ้น", 215, label=DocItemLabel.SECTION_HEADER)
    _item(doc, "ข้อ 35. ผู้ถือหุ้นอาจมอบฉันทะให้บุคคลอื่น", 350)
    _item(doc, "ลงลายมือชื่อในหนังสือและส่งก่อนเข้าประชุม", 500)
    _item(doc, "ภาพประกอบวิธีมอบฉันทะ", 520, label=DocItemLabel.CAPTION)
    _item(doc, "สงลายมือชื่ พันเอก K Ulu", 700, label=DocItemLabel.CAPTION)
    _item(doc, "กรรมการผู้ขอจดทะเบียน", 710)
    _item(doc, "(สมชาย ตัวอย่าง)", 728)
    _item(doc, "จัตพิมพ์ เมื่อเวลา 15:06 น", 800)
    _item(doc, "Ref:11008664006188", 803)
    text = "\n".join(s.text for s in _segments(doc))
    for value in ("ข้อ 35.", "หมวดที่ 4", "ลงลายมือชื่อในหนังสือ", "ภาพประกอบวิธีมอบฉันทะ"):
        assert value in text
    for value in ("จดทะเบียน", "นายทะเบียน", "สมชาย", "นางสาว", "Ref:", "จัตพิมพ์", "K Ulu", "กรมพัฒนา"):
        assert value not in text


def test_footer_ref_matches_header_document_number_when_print_timestamp_is_unreadable():
    doc = _doc()
    _item(doc, "เลขที่ 11008664006188 วันที่ออกเอกสาร 23 พฤษภาคม 2566", 120)
    _item(doc, "ข้อ 49. เงินปันผลที่ค้างจ่ายจะคิดเอาดอกเบี้ยไม่ได้", 350)
    _item(doc, "Ref:OTHER-DOCUMENT-123", 780)
    _item(doc, "Ref:11008664006188", 810)
    text = "\n".join(s.text for s in _segments(doc))
    assert "ข้อ 49." in text and "Ref:OTHER-DOCUMENT-123" in text
    assert "Ref:11008664006188" not in text


@pytest.mark.parametrize("marker", ["ข้อ 19.", "ข้อที่ 19.", "ซ้อ19."])
def test_clause_body_mislabelled_as_text_starts_its_own_heading_context(marker):
    doc = _doc()
    _item(doc, "ข้อ 18. กรรมการพ้นจากตำแหน่งเมื่อ", 300, label=DocItemLabel.SECTION_HEADER)
    _item(doc, "สัญญาจ้างสิ้นสุดลง", 330)
    _item(doc, f"{marker} กรรมการที่ลาออกให้ยื่นใบลาออกต่อบริษัท", 400)
    _item(doc, "ให้แจ้งนายทะเบียนด้วย", 430)
    _item(doc, "ข้อ 20. ให้เลือกกรรมการแทนตำแหน่งที่ว่าง", 480)
    _item(doc, "ผู้แทนอยู่ในตำแหน่งตามวาระที่เหลือ", 510)
    original = doc.model_dump()
    segments = _segments(doc)
    for segment in segments:
        if "ใบลาออก" in segment.text or "นายทะเบียน" in segment.text:
            assert "ข้อ 18." not in segment.text
            assert "19." in segment.text and "ซ้อ" not in segment.text
        if "ผู้แทนอยู่" in segment.text:
            assert "ข้อ 20." in segment.text
            assert "19." not in segment.text and "ข้อ 18." not in segment.text
    combined = "\n".join(s.text for s in segments)
    assert all(value in combined for value in ("สัญญาจ้างสิ้นสุดลง", "ใบลาออก", "นายทะเบียน", "ผู้แทนอยู่"))
    assert doc.model_dump() == original


@pytest.mark.parametrize("text", ["ซ้อ37. ผู้รับผิดชอบ", "ซ้อขายของ 19 รายการ", "โปรดดูข้อ 19. เพิ่มเติม"])
def test_clause_repair_does_not_guess_unrelated_ocr_or_inline_references(text):
    doc = _doc()
    _item(doc, "ข้อ 18. หัวข้อเดิม", 300, label=DocItemLabel.SECTION_HEADER)
    _item(doc, text, 400)
    combined = "\n".join(s.text for s in _segments(doc))
    assert text in combined


def test_standalone_and_final_clauses_are_not_lost_as_heading_only_nodes():
    doc = _doc()
    _item(doc, "บทนำของเอกสาร", 220)
    _item(doc, "ข้อ 53. ให้เป็นไปตามกฎหมาย", 300)
    _item(doc, "ข้อ 54. ตราประทับของบริษัทเป็นดังนี้", 400)
    combined = "\n".join(s.text for s in _segments(doc))
    assert "ให้เป็นไปตามกฎหมาย" in combined
    assert "ตราประทับของบริษัทเป็นดังนี้" in combined
