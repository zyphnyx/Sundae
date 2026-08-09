"""Regression matrix for entity-list routing and mixed document surfaces."""

from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import fitz
from PIL import Image
from docling.datamodel.document import ConversionStatus

from app.core.config import Settings
from app.services.chunking import StructuredTextSegment
from app.services.citation_utils import (
    GroundedAnswerStrategy,
    finalize_grounded_answer_detailed,
    validate_entity_list_grounded_claims,
)
from app.services.docling_parser import (
    PageExtractionMetadata,
    _PdfBatch,
    _extract_native_page_segments,
    _extract_native_table_layouts,
    _plan_pdf_batches,
    parse_document,
)
from app.services.llm_generator import _render_entity_list_response
from app.utils.query_intent import AnswerContract, QueryIntent
from app.utils.query_intent import classify_query


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "supabase_url": "http://localhost:54321",
        "supabase_service_role_key": "test-service-role-key",
        "supabase_jwt_secret": "test-jwt-secret",
        "document_parser_mode": "docling",
        "docling_enable_heading_recovery": True,
        "docling_native_text_min_chars": 20,
    }
    values.update(overrides)
    return Settings(**values)


def _two_column_pdf() -> bytes:
    pdf = fitz.open()
    try:
        page = pdf.new_page(width=595, height=842)
        table = fitz.Rect(72, 80, 520, 300)
        page.draw_rect(table, color=(0, 0, 0), width=0.8)
        page.draw_line((296, 80), (296, 300), color=(0, 0, 0), width=0.8)
        for y in (112, 150, 188, 226, 264):
            page.draw_line((72, y), (520, y), color=(0, 0, 0), width=0.8)
        page.insert_text((92, 102), "Industry Association")
        page.insert_text((316, 102), "University Council")
        page.insert_text((92, 138), "Alice Example")
        page.insert_text((316, 138), "Dr. Ada Lovelace")
        page.insert_text((316, 176), "Rector")
        page.insert_text((92, 214), "Bob Example")
        page.insert_text((316, 214), "Dr. Grace Hopper")
        page.insert_text((316, 252), "Vice Rector")
        return pdf.tobytes()
    finally:
        pdf.close()


def _image_pdf() -> bytes:
    image = Image.new("RGB", (600, 800), "white")
    image_bytes = BytesIO()
    image.save(image_bytes, format="PNG")
    pdf = fitz.open()
    try:
        page = pdf.new_page(width=595, height=842)
        page.insert_image(page.rect, stream=image_bytes.getvalue())
        return pdf.tobytes()
    finally:
        pdf.close()


def _image_bytes() -> bytes:
    image = Image.new("RGB", (64, 64), "white")
    image_bytes = BytesIO()
    image.save(image_bytes, format="PNG")
    return image_bytes.getvalue()


def test_two_column_native_pdf_keeps_column_ownership_and_positions():
    pdf_bytes = _two_column_pdf()
    pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        layouts = _extract_native_table_layouts(pdf.load_page(0))
    finally:
        pdf.close()

    assert layouts
    bbox, text = layouts[0]
    assert bbox[0] == 72.0
    assert "[Table column 1]" in text
    assert "[Table column 2]" in text
    assert "Alice Example" in text
    assert "Dr. Ada Lovelace" in text
    assert "Rector" in text

    segments, profile = _extract_native_page_segments(
        pdf_bytes,
        _PdfBatch(page_start=1, page_end=1, is_scanned=False),
        _settings(),
    )
    page_text = "\n".join(segment.text for segment in segments)
    assert "[Table column 1]" in page_text
    assert "[Table column 2]" in page_text
    assert len(profile) == 1
    assert profile[0].page_number == 1
    assert profile[0].method == "pymupdf_native"
    assert profile[0].quality_score == 1.0
    assert profile[0].extraction_status == "native_primary"
    assert profile[0].extractors_used == ("pymupdf",)
    assert profile[0].fallback_extractor is None


def test_native_and_scanned_pdf_preflight_are_distinguished():
    native_batches = _plan_pdf_batches(
        _two_column_pdf(),
        "two-column.pdf",
        _settings(),
    )
    scanned_batches = _plan_pdf_batches(
        _image_pdf(),
        "scanned.pdf",
        _settings(),
    )

    assert native_batches == [
        _PdfBatch(page_start=1, page_end=1, is_scanned=False)
    ]
    assert scanned_batches == [
        _PdfBatch(page_start=1, page_end=1, is_scanned=True)
    ]


def test_image_upload_uses_ppocr_profile_without_native_text_assumption():
    result = MagicMock()
    result.status = ConversionStatus.SUCCESS
    result.document = SimpleNamespace(pages={1: object()})
    result.errors = []
    result.has_errors.return_value = False
    result.has_timeout_errors.return_value = False
    chunk = SimpleNamespace(
        meta=SimpleNamespace(
            doc_items=[SimpleNamespace(prov=[SimpleNamespace(page_no=1)])]
        )
    )
    converter = MagicMock()
    converter.convert.return_value = result
    chunker = MagicMock()
    chunker.chunk.return_value = [chunk]
    chunker.contextualize.return_value = "Image text"

    with patch(
        "app.services.docling_parser._get_parser",
        return_value=(converter, chunker),
    ):
        parsed = parse_document(
            _image_bytes(),
            "page.png",
            settings=_settings(),
        )

    assert parsed.segments == [
        StructuredTextSegment("Image text", page_start=1, page_end=1)
    ]
    assert parsed.extraction_profile == (
        PageExtractionMetadata(
            page_number=1,
            method="ppocrv5_th",
            quality_score=None,
        ),
    )
    assert converter.convert.call_args.kwargs["max_num_pages"] == 100


def test_names_only_never_invent_positions():
    source = (
        "[Table column 2]\nUniversity Council\n"
        "• Alice Example\n• Bob Example\n[/Table column 2]"
    )
    rendered = _render_entity_list_response(
        '{"items":['
        '{"name":"Alice Example","position":"","source":1},'
        '{"name":"Bob Example","position":"","source":1}'
        "]}",
        [source],
    )

    assert rendered == "- Alice Example [1]\n- Bob Example [1]"
    assert "—" not in rendered
    assert validate_entity_list_grounded_claims(rendered, [source]) is True
    finalization = finalize_grounded_answer_detailed(
        rendered,
        [source],
        query_text="รายชื่อบุคคลของ University Council มีใครบ้าง",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.ENTITY_LIST,
    )
    assert finalization.answer == rendered
    assert finalization.strategy is GroundedAnswerStrategy.EVIDENCE_ENTITY_LIST


def test_six_thai_entity_list_paraphrases_route_to_same_contract():
    queries = [
        "มหาวิทยาลัยธรรมศาสตร์ มีบุคคลใดอยู่ในส่วนนี้ แต่ละคนดำรงตำแหน่งใด",
        "ในส่วนมหาวิทยาลัยธรรมศาสตร์ มีรายชื่อบุคคลใดบ้าง และแต่ละคนมีตำแหน่งอะไร",
        "ผู้บริหารจากมหาวิทยาลัยธรรมศาสตร์มีใครบ้าง ตำแหน่งอะไร",
        "ขอรายชื่อคนของมหาวิทยาลัยธรรมศาสตร์พร้อมตำแหน่ง",
        "มหาวิทยาลัยธรรมศาสตร์มีผู้ใดเข้าร่วม และดำรงตำแหน่งใด",
        "ชื่อบุคคลจากมหาวิทยาลัยธรรมศาสตร์และตำแหน่งมีอะไรบ้าง",
    ]

    assert all(
        classify_query(query).answer_contract is AnswerContract.ENTITY_LIST
        for query in queries
    )
