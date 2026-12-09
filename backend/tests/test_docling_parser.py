"""Focused tests for Docling parsing and structured chunk adaptation."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import fitz
import pytest
from docling.datamodel.document import ConversionStatus

from app.core.config import Settings
from app.services.chunking import (
    StructuredTextSegment,
    create_parent_child_chunks_from_segments,
)
from app.services.docling_parser import (
    DoclingParseError,
    PageExtractionMetadata,
    ParsedDocument,
    _DoclingParserConfig,
    _PdfBatch,
    _docling_worker_entrypoint,
    _has_incomplete_thai_section_heading,
    _extract_native_table_layouts,
    _logical_table_dividers,
    _native_table_relational_prefix,
    _render_native_table_rows,
    _native_text_layer_is_suspicious,
    _native_text_layer_is_safely_repairable,
    _normalize_corrupted_thai_section_markers,
    _plan_pdf_batches,
    _recover_incomplete_thai_section_headings,
    _recover_missing_scanned_outline_headings,
    _repair_native_thai_spacing,
    parse_document,
    parse_document_async,
)


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "supabase_url": "http://localhost:54321",
        "supabase_service_role_key": "test-service-role-key",
        "supabase_jwt_secret": "test-jwt-secret",
        "document_parser_mode": "docling",
        "docling_enable_heading_recovery": True,
    }
    values.update(overrides)
    return Settings(**values)


def _pdf_batch(
    page_start: int = 1,
    page_end: int = 1,
    *,
    is_scanned: bool = False,
    force_full_page_ocr: bool = False,
) -> list[_PdfBatch]:
    return [
        _PdfBatch(
            page_start=page_start,
            page_end=page_end,
            is_scanned=is_scanned,
            force_full_page_ocr=force_full_page_ocr,
        )
    ]


def _make_pdf(page_texts: list[str]) -> bytes:
    pdf = fitz.open()
    try:
        for text in page_texts:
            page = pdf.new_page()
            if text:
                page.insert_text((72, 72), text)
        return pdf.tobytes()
    finally:
        pdf.close()


def _successful_result() -> MagicMock:
    result = MagicMock()
    result.status = ConversionStatus.SUCCESS
    result.document = object()
    result.errors = []
    result.has_errors.return_value = False
    result.has_timeout_errors.return_value = False
    return result


def test_healthy_native_pdf_uses_pymupdf_blocks_without_initializing_docling():
    text = (
        "National Telecom Public Company Limited is a state enterprise "
        "providing telecommunications services."
    )
    pdf_bytes = _make_pdf([text])
    progress_events: list[dict[str, object]] = []

    with (
        patch("app.services.docling_parser._get_parser") as get_parser,
        patch(
            "app.services.docling_parser.extract_pdfplumber_blocks"
        ) as secondary_extractor,
    ):
        parsed = parse_document(
            pdf_bytes,
            "native.pdf",
            settings=_settings(docling_native_text_min_chars=20),
            progress_callback=progress_events.append,
        )

    get_parser.assert_not_called()
    secondary_extractor.assert_not_called()
    assert text in parsed.canonical_text
    assert len(parsed.extraction_profile) == 1
    profile = parsed.extraction_profile[0]
    assert profile.page_number == 1
    assert profile.method == "pymupdf_native"
    assert profile.quality_score == 1.0
    assert profile.extraction_status == "native_primary"
    assert profile.extractors_used == ("pymupdf",)
    assert profile.fallback_extractor is None
    assert [event["stage"] for event in progress_events] == [
        "analyzing",
        "extracting_native",
        "extracting_native",
        "finalizing_extraction",
    ]
    assert progress_events[-1]["pages_completed"] == 1
    assert progress_events[-1]["pages_total"] == 1


def test_native_table_layout_preserves_repeated_body_columns_from_source_geometry():
    divider = 260.0
    table = SimpleNamespace(
        bbox=(70.0, 80.0, 500.0, 360.0),
        rows=[
            SimpleNamespace(
                cells=[
                    (70.0, 80.0, 260.0, 100.0),
                    (260.0, 80.0, 500.0, 100.0),
                ]
            ),
            SimpleNamespace(
                cells=[
                    (70.0, 100.0, divider, 180.0),
                    (divider, 100.0, 500.0, 180.0),
                ]
            ),
            SimpleNamespace(
                cells=[
                    (70.0, 180.0, divider, 260.0),
                    (divider, 180.0, 500.0, 260.0),
                ]
            ),
            SimpleNamespace(
                cells=[
                    (70.0, 260.0, divider, 360.0),
                    (divider, 260.0, 500.0, 360.0),
                ]
            ),
        ],
    )
    page = MagicMock()
    page.find_tables.return_value = SimpleNamespace(tables=[table])

    def textbox(rect: tuple[float, float, float, float]) -> str:
        is_left = rect[2] <= divider
        if rect[3] - rect[1] > 200:
            return (
                "Industry association\n• Person A"
                if is_left
                else "Example University\n• Dr. Person B\nPresident"
            )
        if rect[1] < 100:
            return "Affiliation" if is_left else "Person"
        if rect[1] < 180:
            return "Industry association" if is_left else "Example University"
        if rect[1] < 260:
            return "" if is_left else "Dr. Person B"
        return "Person A" if is_left else "President"

    page.get_textbox.side_effect = textbox

    layouts = _extract_native_table_layouts(page)

    assert _logical_table_dividers(table) == [divider]
    assert len(layouts) == 1
    assert "[Table column 1]" in layouts[0][1]
    assert "Person A" in layouts[0][1]
    assert "[Table column 2]" in layouts[0][1]
    assert "Dr. Person B\nPresident" in layouts[0][1]
    assert "[Table row" not in layouts[0][1]


def test_slide_card_dividers_do_not_split_currency_and_titles():
    slide = (
        Path(__file__).resolve().parents[1]
        / "evaluation"
        / "test_docs"
        / "slide-deck.pdf"
    )
    with fitz.open(slide) as pdf:
        layouts = _extract_native_table_layouts(pdf[2], page_number=3)
    text = "\n".join(surface for _bbox, surface in layouts)
    assert "Program Investment Summary" in text
    assert "IMPLEMENTATION\n฿5.50M" in text
    assert "TIMELINE\n6 Months" in text
    assert "Knowledge graph construction" in text
    assert "[Table column" not in text


def _hierarchical_financial_pdf() -> bytes:
    """Build a real PDF grid with row-spanning and column-spanning headers."""

    pdf = fitz.open()
    try:
        page = pdf.new_page(width=595, height=842)

        # A filled title panel must not become part of the explicitly bordered
        # table below when strict-line detection is available.
        page.draw_rect(
            fitz.Rect(50, 55, 540, 105),
            color=None,
            fill=(0.88, 0.90, 0.94),
        )
        page.insert_text((65, 85), "Quarterly operating report")

        x = (50.0, 180.0, 270.0, 360.0, 450.0, 540.0)
        y = (140.0, 170.0, 200.0, 235.0, 270.0, 305.0)
        page.draw_rect(fitz.Rect(x[0], y[0], x[-1], y[-1]), width=0.8)
        page.draw_line((x[1], y[0]), (x[1], y[-1]), width=0.8)
        page.draw_line((x[3], y[0]), (x[3], y[-1]), width=0.8)
        page.draw_line((x[2], y[1]), (x[2], y[-1]), width=0.8)
        page.draw_line((x[4], y[1]), (x[4], y[-1]), width=0.8)
        page.draw_line((x[1], y[1]), (x[-1], y[1]), width=0.8)
        for row_bottom in y[2:-1]:
            page.draw_line((x[0], row_bottom), (x[-1], row_bottom), width=0.8)

        page.insert_text((62, 176), "Business segment")
        page.insert_text((234, 160), "Revenue")
        page.insert_text((411, 160), "Expenses")
        page.insert_text((205, 191), "Q2/68")
        page.insert_text((295, 191), "Q3/68")
        page.insert_text((385, 191), "Q2/68")
        page.insert_text((475, 191), "Q3/68")

        body = (
            ("Cloud & AI\nInfrastructure", "1,284.50", "1,463.75", "842.35", "931.42"),
            ("Enterprise Software", "976.20", "1,024.65", "611.44", "648.83"),
            ("Digital Platform", "742.80", "819.30", "501.63", "548.56"),
        )
        baselines = (222.0, 257.0, 292.0)
        starts = (58.0, 195.0, 285.0, 375.0, 465.0)
        for baseline, values in zip(baselines, body):
            for left, value in zip(starts, values):
                page.insert_text((left, baseline), value, fontsize=8.5)
        return pdf.tobytes()
    finally:
        pdf.close()


def test_native_hierarchical_table_uses_merged_headers_and_row_owned_values():
    pdf = fitz.open(stream=_hierarchical_financial_pdf(), filetype="pdf")
    try:
        layouts = _extract_native_table_layouts(pdf.load_page(0), page_number=1)
    finally:
        pdf.close()

    rendered = "\n\n".join(text for _bbox, text in layouts)
    assert "Quarterly operating report" not in rendered
    assert "[Table header p1.t1]" in rendered
    assert "Business segment | Revenue / Q2/68 | Revenue / Q3/68" in rendered
    assert "Expenses / Q2/68 | Expenses / Q3/68" in rendered

    cloud_row = next(
        text for _bbox, text in layouts if "Cloud & AI Infrastructure" in text
    )
    assert "[Table row p1.t1.r2]" in cloud_row
    assert "Revenue / Q2/68: 1,284.50" in cloud_row
    assert "Revenue / Q3/68: 1,463.75" in cloud_row
    assert "Expenses / Q3/68: 931.42" in cloud_row
    assert "1,024.65" not in cloud_row

    enterprise_row = next(
        text for _bbox, text in layouts if "Enterprise Software" in text
    )
    assert "Revenue / Q3/68: 1,024.65" in enterprise_row
    assert "1,463.75" not in enterprise_row


def test_native_table_preserves_sparse_numeric_grand_total_footer():
    rows = [
        ((0.0, 0.0, 500.0, 20.0), ("ลำดับ", "รายการ", "จำนวน", "ราคาต่อหน่วย", "รวมเป็นเงิน")),
        ((0.0, 20.0, 500.0, 40.0), ("๑", "Cloud GPU", "720 ชม.", "185.00", "133,200.00")),
        ((0.0, 40.0, 500.0, 60.0), ("๒", "Storage", "4 TB", "4,800.00", "19,200.00")),
        ((0.0, 60.0, 500.0, 80.0), ("", "", "รวมงบ", "ประมาณทั้งสิ้น", "179,600.00")),
        ((0.0, 80.0, 500.0, 100.0), ("Unrelated prose", "", "", "", "")),
    ]
    relational = _native_table_relational_prefix(rows)
    rendered = [text for _bbox, text in _render_native_table_rows(0, relational, page_number=1)]
    assert len(relational) == 4
    assert "รวมงบประมาณทั้งสิ้น: 179,600.00" in rendered[-1]
    assert "Unrelated prose" not in "\n".join(rendered)


def test_native_dense_table_layout_preserves_source_row_relationships():
    table = SimpleNamespace(
        bbox=(60.0, 60.0, 540.0, 180.0),
        rows=[
            SimpleNamespace(
                cells=[
                    (60.0, 60.0, 120.0, 90.0),
                    (120.0, 60.0, 260.0, 90.0),
                    (260.0, 60.0, 540.0, 90.0),
                ]
            ),
            SimpleNamespace(
                cells=[
                    (60.0, 90.0, 120.0, 130.0),
                    (120.0, 90.0, 260.0, 130.0),
                    (260.0, 90.0, 540.0, 130.0),
                ]
            ),
            SimpleNamespace(
                cells=[
                    (60.0, 130.0, 120.0, 180.0),
                    (120.0, 130.0, 260.0, 180.0),
                    (260.0, 130.0, 540.0, 180.0),
                ]
            ),
        ],
    )
    matrix = [
        ["ครั้งที่", "วันที่", "เรื่องที่เรียน"],
        ["14", "17 พฤศจิกายน 69", "จริยธรรมในระบบสารสนเทศ"],
        ["15", "24 พฤศจิกายน 69", "ประเมินผลลัพธ์การเรียนรู้ ครั้งที่ 2"],
    ]

    def textbox(rect: tuple[float, float, float, float]) -> str:
        center_x = (rect[0] + rect[2]) / 2
        center_y = (rect[1] + rect[3]) / 2
        column = 0 if center_x < 120 else 1 if center_x < 260 else 2
        if rect[3] - rect[1] > 60:
            return "\n".join(row[column] for row in matrix)
        row = 0 if center_y < 90 else 1 if center_y < 130 else 2
        return matrix[row][column]

    page = MagicMock()
    page.find_tables.return_value = SimpleNamespace(tables=[table])
    page.get_textbox.side_effect = textbox

    layouts = _extract_native_table_layouts(page)
    rendered = "\n\n".join(text for _, text in layouts)

    assert "[Table row" in rendered
    assert (
        "วันที่: 24 พฤศจิกายน 69\n"
        "เรื่องที่เรียน: ประเมินผลลัพธ์การเรียนรู้ ครั้งที่ 2"
    ) in rendered

    parents = create_parent_child_chunks_from_segments(
        [
            StructuredTextSegment(
                text=text,
                page_start=4,
                page_end=4,
                structural_owner=f"table-layout-{index}",
            )
            for index, (_, text) in enumerate(layouts)
        ],
        "document-id",
    )
    child_texts = [
        child.text
        for parent in parents
        for child in parent.children
    ]
    matching_children = [
        text for text in child_texts if "24 พฤศจิกายน 69" in text
    ]
    assert len(matching_children) == 1
    assert "ประเมินผลลัพธ์การเรียนรู้ ครั้งที่ 2" in matching_children[0]


def test_native_merged_headers_keep_metric_period_and_wrapped_entity_together():
    """Use actual PDF geometry: merged headers must survive into citation proof."""
    from app.services.citation_utils import finalize_grounded_answer_detailed
    from app.utils.query_intent import AnswerContract, QueryIntent

    with fitz.open(stream=_hierarchical_financial_pdf(), filetype="pdf") as pdf:
        layouts = _extract_native_table_layouts(pdf[0], page_number=1)
    rendered = "\n\n".join(text for _, text in layouts)
    query = "What is Cloud & AI Infrastructure revenue for Q3/2568?"
    for value, accepted in (("1,463.75", True), ("1,024.65", False), ("931.42", False), ("1,284.50", False)):
        final = finalize_grounded_answer_detailed(
            f"Cloud & AI Infrastructure revenue for Q3/2568 is {value} million [1]",
            [rendered], query_text=query,
            query_intent=QueryIntent.FACT_QA, answer_contract=AnswerContract.DIRECT,
        )
        assert bool(final.answer and value in final.answer) is accepted


def test_native_table_discards_envelope_row_and_stops_before_full_width_prose():
    """A detector envelope must not replace the real header/body ownership."""

    header_bottom = 20.0
    body_bottom = 100.0
    table = SimpleNamespace(
        bbox=(0.0, 0.0, 400.0, 140.0),
        rows=[
            SimpleNamespace(
                bbox=(0.0, 0.0, 400.0, body_bottom),
                cells=[
                    (0.0, 0.0, 20.0, body_bottom),
                    (20.0, 0.0, 100.0, header_bottom),
                    (100.0, 0.0, 300.0, header_bottom),
                    (300.0, 0.0, 350.0, header_bottom),
                    (350.0, 0.0, 400.0, header_bottom),
                ],
            ),
            *[
                SimpleNamespace(
                    bbox=(20.0, top, 400.0, top + 20.0),
                    cells=[
                        None,
                        (20.0, top, 100.0, top + 20.0),
                        (100.0, top, 300.0, top + 20.0),
                        (300.0, top, 350.0, top + 20.0),
                        (350.0, top, 400.0, top + 20.0),
                    ],
                )
                for top in (20.0, 40.0, 60.0, 80.0)
            ],
            SimpleNamespace(
                bbox=(0.0, 100.0, 380.0, 120.0),
                cells=[(0.0, 100.0, 380.0, 120.0), None, None, None, None],
            ),
        ],
    )
    headers = ("Order", "Documents", "File type", "Quantity")
    descriptions = (
        "Portrait photo",
        "Name-change certificate (if applicable)",
        "English test result (if available)",
        "Signed consent form",
    )

    def textbox(rect: tuple[float, float, float, float]) -> str:
        left, top, right, bottom = rect
        column = 0 if right <= 100.0 else 1 if right <= 300.0 else 2 if right <= 350.0 else 3
        if top == 0.0 and bottom == header_bottom:
            return headers[column]
        if top == 0.0 and bottom == body_bottom:
            values = [str(index) for index in range(1, 5)]
            if column == 1:
                values = list(descriptions)
            elif column == 2:
                values = ["PDF"] * 4
            elif column == 3:
                values = ["1 set"] * 4
            return "\n".join((headers[column], *values))
        if header_bottom <= top < body_bottom:
            row = int((top - header_bottom) // 20.0)
            return (
                str(row + 1)
                if column == 0
                else descriptions[row]
                if column == 1
                else "PDF"
                if column == 2
                else "1 set"
            )
        if top >= body_bottom and column == 0:
            return "5. Submission method"
        return ""

    page = MagicMock()
    page.find_tables.return_value = SimpleNamespace(tables=[table])
    page.get_textbox.side_effect = textbox

    layouts = _extract_native_table_layouts(page, page_number=2)
    rendered = "\n\n".join(text for _bbox, text in layouts)

    assert len(layouts) == 5
    assert "[Table header p2.t1]" in rendered
    assert "[Table row p2.t1.r2]" in rendered
    assert "Name-change certificate (if applicable)" in rendered
    assert "5. Submission method" not in rendered
    assert "Order\n1\n2\n3\n4" not in rendered
    assert max(bbox[3] for bbox, _text in layouts) == body_bottom


def test_table_row_segment_is_atomic_during_identifier_splitting():
    row = """[Table row p1.t1.r2]
Order: 1
Documents: Policy ID: A-100 signed consent form
File type: PDF
Quantity: 1 set
[/Table row p1.t1.r2]"""

    parents = create_parent_child_chunks_from_segments(
        [
            StructuredTextSegment(
                text=row,
                page_start=1,
                page_end=1,
                structural_owner="pymupdf:p1:table1",
            )
        ],
        "document-id",
        parent_chunk_size=80,
    )

    children = [child for parent in parents for child in parent.children]
    assert len(children) == 1
    assert children[0].text == row


class _FakeReceiveConnection:
    def __init__(self, response: object | None, *, receive_delay: float = 0):
        self.response = response
        self.receive_delay = receive_delay
        self.closed = False

    def poll(self, _timeout: float) -> bool:
        return self.response is not None

    def recv(self) -> object:
        if self.receive_delay:
            time.sleep(self.receive_delay)
        response = self.response
        self.response = None
        return response

    def close(self) -> None:
        self.closed = True


class _FakeSendConnection:
    def __init__(self):
        self.sent: object | None = None
        self.closed = False

    def send(self, response: object) -> None:
        self.sent = response

    def close(self) -> None:
        self.closed = True


class _FakeProcess:
    def __init__(
        self,
        *,
        target: object,
        args: tuple[object, ...],
        name: str,
        daemon: bool,
        stays_alive_after_terminate: bool = False,
        alive_after_start: bool = False,
        start_delay: float = 0,
    ):
        self.target = target
        self.args = args
        self.name = name
        self.daemon = daemon
        self.stays_alive_after_terminate = stays_alive_after_terminate
        self.alive = False
        self.alive_after_start = alive_after_start
        self.start_delay = start_delay
        self.started = False
        self.terminate_calls = 0
        self.kill_calls = 0
        self.join_calls: list[float | None] = []
        self.closed = False

    def start(self) -> None:
        if self.start_delay:
            time.sleep(self.start_delay)
        self.started = True
        self.alive = self.alive_after_start

    def is_alive(self) -> bool:
        return self.alive

    def terminate(self) -> None:
        self.terminate_calls += 1
        if not self.stays_alive_after_terminate:
            self.alive = False

    def kill(self) -> None:
        self.kill_calls += 1
        self.alive = False

    def join(self, timeout: float | None = None) -> None:
        self.join_calls.append(timeout)

    def close(self) -> None:
        self.closed = True


class _FakeSpawnContext:
    def __init__(
        self,
        response: object | None,
        *,
        alive_after_start: bool = False,
        stays_alive_after_terminate: bool = False,
        start_delay: float = 0,
        receive_delay: float = 0,
    ):
        self.receive_connection = _FakeReceiveConnection(
            response,
            receive_delay=receive_delay,
        )
        self.send_connection = _FakeSendConnection()
        self.alive_after_start = alive_after_start
        self.stays_alive_after_terminate = stays_alive_after_terminate
        self.start_delay = start_delay
        self.process: _FakeProcess | None = None

    def Pipe(self, *, duplex: bool) -> tuple[object, object]:
        assert duplex is False
        return self.receive_connection, self.send_connection

    def Process(self, **kwargs: object) -> _FakeProcess:
        self.process = _FakeProcess(
            **kwargs,
            alive_after_start=self.alive_after_start,
            stays_alive_after_terminate=self.stays_alive_after_terminate,
            start_delay=self.start_delay,
        )
        return self.process


def test_parse_document_contextualizes_chunks_and_preserves_page_range():
    result = _successful_result()
    chunk = SimpleNamespace(
        meta=SimpleNamespace(
            doc_items=[
                SimpleNamespace(
                    prov=[
                        SimpleNamespace(page_no=2),
                        SimpleNamespace(page_no=3),
                    ]
                )
            ]
        )
    )
    converter = MagicMock()
    converter.convert.return_value = result
    chunker = MagicMock()
    chunker.chunk.return_value = [chunk]
    chunker.contextualize.return_value = "Policy heading\n\nStructured table text"

    with (
        patch(
            "app.services.docling_parser._plan_pdf_batches",
            return_value=_pdf_batch(1, 3),
        ),
        patch(
            "app.services.docling_parser._get_parser",
            return_value=(converter, chunker),
        ),
    ):
        parsed = parse_document(b"%PDF-test", "policy.pdf", settings=_settings())

    assert parsed.text_char_count == len("Policy heading\n\nStructured table text")
    assert parsed.page_count == 3
    assert parsed.failed_pages == ()
    assert parsed.parser_name == "docling"
    assert parsed.parser_version
    assert parsed.segments == [
        StructuredTextSegment(
            text="Policy heading\n\nStructured table text",
            page_start=2,
            page_end=3,
        )
    ]
    converter.convert.assert_called_once()
    assert converter.convert.call_args.kwargs["raises_on_error"] is False
    assert converter.convert.call_args.kwargs["max_num_pages"] == 100
    assert converter.convert.call_args.kwargs["page_range"] == (1, 3)
    chunker.contextualize.assert_called_once_with(chunk=chunk)


def test_pdf_preflight_classifies_and_batches_native_and_scanned_runs(caplog):
    pdf_bytes = _make_pdf(
        [
            "Native text layer with enough characters on page one 12345",
            "Native text layer with enough characters on page two 12345",
            "",
            "",
            "Native text layer with enough characters on page five 12345",
        ]
    )
    settings = _settings(
        docling_native_batch_size=2,
        docling_scanned_batch_size=1,
        docling_native_text_min_chars=32,
    )

    with caplog.at_level(logging.INFO):
        batches = _plan_pdf_batches(pdf_bytes, "mixed.pdf", settings)

    assert batches == [
        _PdfBatch(page_start=1, page_end=2, is_scanned=False),
        _PdfBatch(page_start=3, page_end=3, is_scanned=True),
        _PdfBatch(page_start=4, page_end=4, is_scanned=True),
        _PdfBatch(page_start=5, page_end=5, is_scanned=False),
    ]
    assert "pages=5 native=3 scanned=2" in caplog.text


def test_native_text_quality_flags_repeated_broken_thai_glyph_spacing():
    corrupt_text = (
        "บริษัทมหาชนจ ากัด ด าเนินการตามแผน และรวมส าเร็จ "
        "ก่อนน ามาให้บริการประชาชน"
    )
    healthy_text = (
        "บริษัทมหาชนจำกัด ดำเนินการตามแผน และรวมสำเร็จ "
        "ก่อนนำมาให้บริการประชาชน"
    )

    assert _native_text_layer_is_suspicious(corrupt_text) is True
    assert _native_text_layer_is_suspicious(healthy_text) is False
    assert _native_text_layer_is_suspicious("หัวข้อ ก า หนึ่งจุดเท่านั้น") is False


def test_repairable_native_thai_spacing_is_rejoined_without_word_guessing():
    corrupt = "บริษัทมหาชนจ ากัด ด าเนินการควบรวมจนส าเร็จ"

    repaired, repair_count = _repair_native_thai_spacing(corrupt)

    assert repaired == "บริษัทมหาชนจำกัด ดำเนินการควบรวมจนสำเร็จ"
    assert repair_count == 3
    assert _native_text_layer_is_suspicious(corrupt) is True
    assert _native_text_layer_is_safely_repairable(corrupt) is True


def test_pdf_preflight_keeps_suspicious_native_pages_for_quality_validation(caplog):
    pdf_bytes = _make_pdf(
        [
            "Healthy native text layer with enough characters on page one.",
            "Suspicious native text layer with enough characters on page two.",
            "",
        ]
    )
    settings = _settings(
        docling_native_batch_size=12,
        docling_scanned_batch_size=1,
        docling_native_text_min_chars=32,
    )

    with (
        patch(
            "app.services.docling_parser._native_text_layer_is_suspicious",
            side_effect=lambda text: "Suspicious" in text,
        ),
        caplog.at_level(logging.INFO),
    ):
        batches = _plan_pdf_batches(pdf_bytes, "mixed.pdf", settings)

    assert batches == [
        _PdfBatch(page_start=1, page_end=2, is_scanned=False),
        _PdfBatch(page_start=3, page_end=3, is_scanned=True),
    ]
    assert "native=2 scanned=1 suspect_native=1" in caplog.text
    assert "scheduling native quality validation" in caplog.text


def test_pdf_preflight_rejects_page_limit_before_parser_initialization():
    pdf_bytes = _make_pdf(["page one", "page two", "page three"])

    with patch("app.services.docling_parser._get_parser") as get_parser:
        with pytest.raises(
            DoclingParseError,
            match="3 pages.*limit of 2",
        ) as exc_info:
            parse_document(
                pdf_bytes,
                "too-long.pdf",
                settings=_settings(docling_max_pages=2),
            )

    get_parser.assert_not_called()
    assert exc_info.value.page_count == 3
    assert exc_info.value.failed_pages == (1, 2, 3)


def test_incomplete_thai_section_heading_requires_a_missing_number():
    assert _has_incomplete_thai_section_heading(
        "การบัญชี รายงาน และการสอบบัญชี หมวดที่\nข้อ 39"
    )
    assert not _has_incomplete_thai_section_heading(
        "หมวดที่ 5 การบัญชี รายงาน และการสอบบัญชี"
    )
    assert not _has_incomplete_thai_section_heading(
        "หมวดที่\n5 การบัญชี รายงาน และการสอบบัญชี"
    )


def test_corrupted_thai_section_marker_is_canonicalized_before_recovery():
    recovered = _normalize_corrupted_thai_section_markers(
        "การเพิ่มทุนและการลดทุน ทมวดที่"
    )

    assert recovered == "การเพิ่มทุนและการลดทุน หมวดที่"
    assert _has_incomplete_thai_section_heading(recovered) is True


def test_missing_outline_gap_runs_bounded_ocr_and_prepends_explicit_heading():
    segments = [
        StructuredTextSegment(
            "หมวดที่ 5 การบัญชี รายงาน และการสอบบัญชี",
            page_start=16,
            page_end=16,
        ),
        StructuredTextSegment(
            "ข้อ 46. การจ่ายเงินปันผล",
            page_start=17,
            page_end=17,
        ),
        StructuredTextSegment(
            "การเพิ่มทุนและการลดทุน หมวดที่ 7",
            page_start=18,
            page_end=18,
        ),
    ]

    with patch(
        "app.services.docling_parser._ocr_pdf_page_for_heading",
        return_value="หมวดที่ 6 เงินปันผล และเงินสำรอง\nข้อ 46",
    ) as heading_ocr:
        recovered = _recover_missing_scanned_outline_headings(
            b"%PDF-test",
            segments,
            scanned_pages={16, 17, 18},
            file_name="organization-structure.pdf",
        )

    assert recovered[1].text.startswith(
        "หมวดที่ 6 เงินปันผล และเงินสำรอง\n"
    )
    assert recovered[1].page_start == 17
    heading_ocr.assert_called_once_with(b"%PDF-test", 17)


def test_missing_outline_gap_does_not_infer_heading_when_ocr_lacks_marker():
    segments = [
        StructuredTextSegment("หมวดที่ 5 การบัญชี", 16, 16),
        StructuredTextSegment("เนื้อหาเงินปันผล", 17, 17),
        StructuredTextSegment("หมวดที่ 7 การเพิ่มทุน", 18, 18),
    ]

    with patch(
        "app.services.docling_parser._ocr_pdf_page_for_heading",
        return_value="เนื้อหาอ้างถึงหมวดที่ 6 แต่ไม่มีหัวข้อ",
    ):
        recovered = _recover_missing_scanned_outline_headings(
            b"%PDF-test",
            segments,
            scanned_pages={16, 17, 18},
            file_name="organization-structure.pdf",
        )

    assert recovered == segments


def test_recover_incomplete_heading_merges_only_explicit_matching_ocr_number():
    primary_text = (
        "การบัญชี รายงาน และการสอบบัญชี หมวดที่\n"
        "- ข้อ 39. รอบปีบัญชีของบริษัท\n"
        "- ข้อ 4o. ให้ที่ประชุมผู้ถือหุ้นแต่งตั้งผู้สอบบัญชี"
    )
    recovered_ocr_text = (
        "หมวดที่5 การบัญชีรายงาน และการสอบบัญซื\n"
        "ข้อ 40 ให้ที่ประชุมผู้ถือหุ้นแต่งตั้งผู้สอบบัญชี\n"
        "ข้อ 42 คณะกรรมการต้องจัดให้มีการทำงบแสดงฐานะการเงิน"
    )

    recovered = _recover_incomplete_thai_section_headings(
        primary_text,
        recovered_ocr_text,
    )

    assert recovered.startswith(
        "การบัญชี รายงาน และการสอบบัญชี หมวดที่ 5\n"
    )
    assert "ข้อ 4o" in recovered
    assert "ข้อ 40" not in recovered
    assert "ข้อ 42" not in recovered


def test_recover_bare_heading_enriches_only_same_numbered_ocr_title():
    primary_text = "หมวดที่ 4\nข้อ 34. การประชุมผู้ถือหุ้น"
    recovered_ocr_text = "หมวดที่ 4 การประชุมผู้ถือหุ้น\nข้อ 34"

    recovered = _recover_incomplete_thai_section_headings(
        primary_text,
        recovered_ocr_text,
    )

    assert recovered.startswith("หมวดที่ 4 การประชุมผู้ถือหุ้น\n")


@pytest.mark.parametrize(
    "recovered_ocr_text",
    [
        "ไม่พบเลขหมวดในการอ่านครั้งที่สอง",
        "เนื้อความอ้างถึงการปฏิบัติตามหมวดที่ 5 เท่านั้น",
        "หมวดที่5 คณะกรรมการและอำนาจกรรมการ",
        "หมวดที่4 การบัญชี รายงาน และการสอบบัญชี\n"
        "หมวดที่5 การบัญชี รายงาน และการสอบบัญชี",
    ],
)
def test_recover_incomplete_heading_rejects_missing_or_ambiguous_evidence(
    recovered_ocr_text,
):
    primary_text = "การบัญชี รายงาน และการสอบบัญชี หมวดที่"

    assert (
        _recover_incomplete_thai_section_headings(
            primary_text,
            recovered_ocr_text,
        )
        == primary_text
    )


def test_parse_document_second_pass_recovers_scanned_section_heading():
    result = _successful_result()
    document = MagicMock()
    document.pages = {16: object()}
    result.document = document
    chunk = SimpleNamespace(
        meta=SimpleNamespace(
            doc_items=[SimpleNamespace(prov=[SimpleNamespace(page_no=16)])]
        )
    )
    converter = MagicMock()
    converter.convert.return_value = result
    chunker = MagicMock()
    chunker.chunk.return_value = [chunk, chunk]
    chunker.contextualize.side_effect = [
        "การบัญชี รายงาน และการสอบบัญชี หมวดที่\nข้อ 39. รอบปีบัญชี",
        "การบัญชี รายงาน และการสอบบัญชี หมวดที่\nข้อ 40. ผู้สอบบัญชี",
    ]

    with (
        patch(
            "app.services.docling_parser._plan_pdf_batches",
            return_value=_pdf_batch(16, 16, is_scanned=True),
        ),
        patch(
            "app.services.docling_parser._get_parser",
            return_value=(converter, chunker),
        ),
        patch(
            "app.services.docling_parser._ocr_pdf_page_for_heading",
            return_value="หมวดที่5 การบัญชีรายงาน และการสอบบัญซื",
        ) as heading_ocr,
    ):
        parsed = parse_document(
            b"%PDF-test",
            "organization-structure.pdf",
            settings=_settings(),
        )

    first_expected_text = (
        "การบัญชี รายงาน และการสอบบัญชี หมวดที่ 5\nข้อ 39. รอบปีบัญชี"
    )
    second_expected_text = (
        "การบัญชี รายงาน และการสอบบัญชี หมวดที่ 5\nข้อ 40. ผู้สอบบัญชี"
    )
    assert parsed.segments == [
        StructuredTextSegment(first_expected_text, page_start=16, page_end=16),
        StructuredTextSegment(second_expected_text, page_start=16, page_end=16),
    ]
    assert parsed.text_char_count == (
        len(first_expected_text) + len(second_expected_text)
    )
    heading_ocr.assert_called_once_with(b"%PDF-test", 16)


def test_parse_document_second_pass_enriches_bare_scanned_section_heading():
    result = _successful_result()
    document = MagicMock()
    document.pages = {14: object()}
    result.document = document
    chunk = SimpleNamespace(
        meta=SimpleNamespace(
            doc_items=[SimpleNamespace(prov=[SimpleNamespace(page_no=14)])]
        )
    )
    converter = MagicMock()
    converter.convert.return_value = result
    chunker = MagicMock()
    chunker.chunk.return_value = [chunk]
    chunker.contextualize.return_value = "ทมวดที่ 4\nข้อ 34. การประชุมผู้ถือหุ้น"

    with (
        patch(
            "app.services.docling_parser._plan_pdf_batches",
            return_value=_pdf_batch(14, 14, is_scanned=True),
        ),
        patch(
            "app.services.docling_parser._get_parser",
            return_value=(converter, chunker),
        ),
        patch(
            "app.services.docling_parser._ocr_pdf_page_for_heading",
            return_value="หมวดที่ 4 การประชุมผู้ถือหุ้น\nข้อ 34",
        ) as heading_ocr,
    ):
        parsed = parse_document(
            b"%PDF-test",
            "organization-structure.pdf",
            settings=_settings(),
        )

    assert parsed.segments[0].text.startswith(
        "หมวดที่ 4 การประชุมผู้ถือหุ้น\n"
    )
    heading_ocr.assert_called_once_with(b"%PDF-test", 14)


def test_parse_document_keeps_docling_text_when_heading_recovery_ocr_fails(caplog):
    result = _successful_result()
    chunk = SimpleNamespace(
        meta=SimpleNamespace(
            doc_items=[SimpleNamespace(prov=[SimpleNamespace(page_no=16)])]
        )
    )
    converter = MagicMock()
    converter.convert.return_value = result
    chunker = MagicMock()
    chunker.chunk.return_value = [chunk]
    original_text = "การบัญชี รายงาน และการสอบบัญชี หมวดที่"
    chunker.contextualize.return_value = original_text

    with (
        patch(
            "app.services.docling_parser._plan_pdf_batches",
            return_value=_pdf_batch(16, 16, is_scanned=True),
        ),
        patch(
            "app.services.docling_parser._get_parser",
            return_value=(converter, chunker),
        ),
        patch(
            "app.services.docling_parser._ocr_pdf_page_for_heading",
            side_effect=RuntimeError("secondary OCR unavailable"),
        ),
        caplog.at_level(logging.WARNING),
    ):
        parsed = parse_document(
            b"%PDF-test",
            "organization-structure.pdf",
            settings=_settings(),
        )

    assert parsed.segments[0].text == original_text
    assert "Heading recovery OCR failed" in caplog.text


def test_parse_document_converts_ordered_page_batches_and_preserves_original_pages():
    first_result = _successful_result()
    first_document = MagicMock()
    first_document.pages = {1: object(), 2: object()}
    first_result.document = first_document
    second_result = _successful_result()
    second_document = MagicMock()
    second_document.pages = {3: object()}
    second_result.document = second_document

    first_chunk = SimpleNamespace(
        meta=SimpleNamespace(
            doc_items=[
                SimpleNamespace(
                    prov=[SimpleNamespace(page_no=1), SimpleNamespace(page_no=2)]
                )
            ]
        )
    )
    second_chunk = SimpleNamespace(
        meta=SimpleNamespace(
            doc_items=[SimpleNamespace(prov=[SimpleNamespace(page_no=3)])]
        )
    )
    converter = MagicMock()
    converter.convert.side_effect = [first_result, second_result]
    chunker = MagicMock()
    chunker.chunk.side_effect = [[first_chunk], [second_chunk]]
    chunker.contextualize.side_effect = ["Native pages", "Scanned page"]
    batches = [
        _PdfBatch(page_start=1, page_end=2, is_scanned=False),
        _PdfBatch(page_start=3, page_end=3, is_scanned=True),
    ]

    with (
        patch(
            "app.services.docling_parser._plan_pdf_batches",
            return_value=batches,
        ),
        patch(
            "app.services.docling_parser._get_parser",
            return_value=(converter, chunker),
        ),
    ):
        parsed = parse_document(b"%PDF-test", "mixed.pdf", settings=_settings())

    assert parsed.segments == [
        StructuredTextSegment("Native pages", page_start=1, page_end=2),
        StructuredTextSegment("Scanned page", page_start=3, page_end=3),
    ]
    assert [
        call.kwargs["page_range"] for call in converter.convert.call_args_list
    ] == [(1, 2), (3, 3)]


def test_parse_document_uses_full_page_ocr_only_for_suspicious_native_batch():
    normal_result = _successful_result()
    forced_ocr_result = _successful_result()
    normal_chunk = SimpleNamespace(
        meta=SimpleNamespace(
            doc_items=[SimpleNamespace(prov=[SimpleNamespace(page_no=1)])]
        )
    )
    forced_ocr_chunk = SimpleNamespace(
        meta=SimpleNamespace(
            doc_items=[SimpleNamespace(prov=[SimpleNamespace(page_no=2)])]
        )
    )
    normal_converter = MagicMock()
    normal_converter.convert.return_value = normal_result
    forced_ocr_converter = MagicMock()
    forced_ocr_converter.convert.return_value = forced_ocr_result
    chunker = MagicMock()
    chunker.chunk.side_effect = [[normal_chunk], [forced_ocr_chunk]]
    chunker.contextualize.side_effect = [
        "Healthy native text",
        "Corrected OCR text",
    ]
    batches = [
        _PdfBatch(page_start=1, page_end=1, is_scanned=False),
        _PdfBatch(
            page_start=2,
            page_end=2,
            is_scanned=False,
            force_full_page_ocr=True,
        ),
    ]

    with (
        patch(
            "app.services.docling_parser._plan_pdf_batches",
            return_value=batches,
        ),
        patch(
            "app.services.docling_parser._get_parser",
            return_value=(normal_converter, chunker),
        ),
        patch(
            "app.services.docling_parser._get_forced_ocr_converter",
            return_value=forced_ocr_converter,
        ) as get_forced_ocr_converter,
    ):
        parsed = parse_document(b"%PDF-test", "mixed.pdf", settings=_settings())

    assert parsed.segments == [
        StructuredTextSegment("Healthy native text", page_start=1, page_end=1),
        StructuredTextSegment("Corrected OCR text", page_start=2, page_end=2),
    ]
    assert normal_converter.convert.call_args.kwargs["page_range"] == (1, 1)
    assert forced_ocr_converter.convert.call_args.kwargs["page_range"] == (2, 2)
    get_forced_ocr_converter.assert_called_once()
    page_two_profile = next(
        profile for profile in parsed.extraction_profile if profile.page_number == 2
    )
    assert page_two_profile.extraction_status == "ocr_rescued"
    assert page_two_profile.fallback_extractor == "ppocrv5_th"


def test_parse_document_fails_whole_document_when_later_batch_fails():
    first_result = _successful_result()
    second_result = _successful_result()
    second_result.status = ConversionStatus.PARTIAL_SUCCESS
    second_result.errors = ["second batch timed out"]
    converter = MagicMock()
    converter.convert.side_effect = [first_result, second_result]
    first_chunk = SimpleNamespace(
        meta=SimpleNamespace(
            doc_items=[SimpleNamespace(prov=[SimpleNamespace(page_no=1)])]
        )
    )
    chunker = MagicMock()
    chunker.chunk.return_value = [first_chunk]
    chunker.contextualize.return_value = "First page text"
    batches = [
        _PdfBatch(page_start=1, page_end=1, is_scanned=False),
        _PdfBatch(page_start=2, page_end=2, is_scanned=True),
    ]

    with (
        patch(
            "app.services.docling_parser._plan_pdf_batches",
            return_value=batches,
        ),
        patch(
            "app.services.docling_parser._get_parser",
            return_value=(converter, chunker),
        ),
    ):
        with pytest.raises(
            DoclingParseError,
            match="pages 2-2.*second batch timed out",
        ):
            parse_document(b"%PDF-test", "mixed.pdf", settings=_settings())

    assert converter.convert.call_count == 2


def test_parse_document_rejects_provenance_outside_requested_batch():
    result = _successful_result()
    chunk = SimpleNamespace(
        meta=SimpleNamespace(
            doc_items=[SimpleNamespace(prov=[SimpleNamespace(page_no=1)])]
        )
    )
    converter = MagicMock()
    converter.convert.return_value = result
    chunker = MagicMock()
    chunker.chunk.return_value = [chunk]
    chunker.contextualize.return_value = "Wrong page"

    with (
        patch(
            "app.services.docling_parser._plan_pdf_batches",
            return_value=_pdf_batch(3, 3),
        ),
        patch(
            "app.services.docling_parser._get_parser",
            return_value=(converter, chunker),
        ),
    ):
        with pytest.raises(DoclingParseError, match="outside requested 3-3"):
            parse_document(b"%PDF-test", "mixed.pdf", settings=_settings())


def test_parse_document_rejects_nonempty_chunk_without_page_provenance():
    result = _successful_result()
    chunk = SimpleNamespace(meta=SimpleNamespace(doc_items=[]))
    converter = MagicMock()
    converter.convert.return_value = result
    chunker = MagicMock()
    chunker.chunk.return_value = [chunk]
    chunker.contextualize.return_value = "Unattributed policy text"

    with (
        patch(
            "app.services.docling_parser._plan_pdf_batches",
            return_value=_pdf_batch(),
        ),
        patch(
            "app.services.docling_parser._get_parser",
            return_value=(converter, chunker),
        ),
    ):
        with pytest.raises(DoclingParseError, match="missing page provenance"):
            parse_document(b"%PDF-test", "policy.pdf", settings=_settings())


@pytest.mark.parametrize("page_number", [0, -1, "1", True])
def test_parse_document_rejects_invalid_chunk_page_provenance(page_number):
    result = _successful_result()
    chunk = SimpleNamespace(
        meta=SimpleNamespace(
            doc_items=[
                SimpleNamespace(prov=[SimpleNamespace(page_no=page_number)])
            ]
        )
    )
    converter = MagicMock()
    converter.convert.return_value = result
    chunker = MagicMock()
    chunker.chunk.return_value = [chunk]
    chunker.contextualize.return_value = "Policy text"

    with (
        patch(
            "app.services.docling_parser._plan_pdf_batches",
            return_value=_pdf_batch(),
        ),
        patch(
            "app.services.docling_parser._get_parser",
            return_value=(converter, chunker),
        ),
    ):
        with pytest.raises(DoclingParseError, match="invalid page provenance"):
            parse_document(b"%PDF-test", "policy.pdf", settings=_settings())


def test_page_local_docling_chunks_keep_ge014_on_page_nine():
    result = _successful_result()
    chunk_page_8 = SimpleNamespace(
        meta=SimpleNamespace(
            doc_items=[SimpleNamespace(prov=[SimpleNamespace(page_no=8)])]
        )
    )
    chunk_page_9 = SimpleNamespace(
        meta=SimpleNamespace(
            doc_items=[SimpleNamespace(prov=[SimpleNamespace(page_no=9)])]
        )
    )
    converter = MagicMock()
    converter.convert.return_value = result
    chunker = MagicMock()
    chunker.chunk.return_value = [chunk_page_8, chunk_page_9]
    chunker.contextualize.side_effect = [
        "GE013 Technology and Innovation for the Future\nDescription for course 13",
        "ศท. 0 1 4 สุนทรียภาพและสุขภาวะเพื่อชีวิต\n"
        "GE 01 4 Aesthetics and Well-being for Life\n"
        "How to live a meaningful life through arts and recreation.",
    ]

    with (
        patch(
            "app.services.docling_parser._plan_pdf_batches",
            return_value=_pdf_batch(8, 9),
        ),
        patch(
            "app.services.docling_parser._get_parser",
            return_value=(converter, chunker),
        ),
    ):
        parsed = parse_document(b"%PDF-test", "curriculum.pdf", settings=_settings())

    parents = create_parent_child_chunks_from_segments(
        parsed.segments,
        "document-1",
        parent_chunk_size=1500,
    )
    ge014_parent = next(parent for parent in parents if "GE014" in parent.text)

    assert ge014_parent.page_start == 9
    assert ge014_parent.page_end == 9
    assert all(child.page_start == 9 for child in ge014_parent.children)


def test_parse_document_rejects_partial_conversion():
    result = _successful_result()
    result.status = ConversionStatus.PARTIAL_SUCCESS
    result.errors = ["conversion timed out"]
    converter = MagicMock()
    converter.convert.return_value = result

    with (
        patch(
            "app.services.docling_parser._plan_pdf_batches",
            return_value=_pdf_batch(),
        ),
        patch(
            "app.services.docling_parser._get_parser",
            return_value=(converter, MagicMock()),
        ),
    ):
        with pytest.raises(
            DoclingParseError,
            match="conversion timed out",
        ) as exc_info:
            parse_document(b"%PDF-test", "policy.pdf", settings=_settings())

    assert exc_info.value.page_count == 1
    assert exc_info.value.failed_pages == (1,)
    assert exc_info.value.parser_name == "docling"
    assert exc_info.value.parser_version
    assert exc_info.value.failure_kind == "parse_failed"


def test_parse_document_rejects_timeout_conversion():
    result = _successful_result()
    result.errors = ["conversion timed out"]
    result.has_timeout_errors.return_value = True
    converter = MagicMock()
    converter.convert.return_value = result

    with (
        patch(
            "app.services.docling_parser._plan_pdf_batches",
            return_value=_pdf_batch(),
        ),
        patch(
            "app.services.docling_parser._get_parser",
            return_value=(converter, MagicMock()),
        ),
    ):
        with pytest.raises(
            DoclingParseError,
            match="conversion timed out",
        ) as exc_info:
            parse_document(b"%PDF-test", "policy.pdf", settings=_settings())

    assert exc_info.value.failure_kind == "timeout"


def test_parse_document_rejects_empty_chunk_output():
    result = _successful_result()
    converter = MagicMock()
    converter.convert.return_value = result
    chunker = MagicMock()
    chunker.chunk.return_value = [SimpleNamespace(meta=SimpleNamespace(doc_items=[]))]
    chunker.contextualize.return_value = "   "

    with (
        patch(
            "app.services.docling_parser._plan_pdf_batches",
            return_value=_pdf_batch(),
        ),
        patch(
            "app.services.docling_parser._get_parser",
            return_value=(converter, chunker),
        ),
    ):
        with pytest.raises(DoclingParseError, match="no indexable text"):
            parse_document(b"%PDF-test", "policy.pdf", settings=_settings())


def test_parse_document_falls_back_to_docling_markdown_for_heading_only_documents():
    result = _successful_result()
    document = MagicMock()
    document.export_to_markdown.return_value = "## Receipt number 1234"
    document.pages = {1: object()}
    result.document = document
    converter = MagicMock()
    converter.convert.return_value = result
    chunker = MagicMock()
    chunker.chunk.return_value = []

    with patch("app.services.docling_parser._get_parser", return_value=(converter, chunker)):
        parsed = parse_document(b"%PDF-test", "receipt.png", settings=_settings())

    assert parsed.segments == [
        StructuredTextSegment(
            text="## Receipt number 1234",
            page_start=1,
            page_end=1,
        )
    ]
    assert parsed.page_count == 1
    assert parsed.failed_pages == ()
    assert parsed.canonical_text == "## Receipt number 1234"


def test_parse_document_rejects_image_provenance_outside_source_page():
    result = _successful_result()
    document = MagicMock()
    document.pages = {1: object()}
    result.document = document
    chunk = SimpleNamespace(
        meta=SimpleNamespace(
            doc_items=[SimpleNamespace(prov=[SimpleNamespace(page_no=2)])]
        )
    )
    converter = MagicMock()
    converter.convert.return_value = result
    chunker = MagicMock()
    chunker.chunk.return_value = [chunk]
    chunker.contextualize.return_value = "Impossible second image page"

    with patch(
        "app.services.docling_parser._get_parser",
        return_value=(converter, chunker),
    ):
        with pytest.raises(DoclingParseError, match="outside.*page count of 1"):
            parse_document(b"image-bytes", "receipt.png", settings=_settings())


def test_parse_document_async_nonisolated_mode_uses_a_worker_thread():
    expected = ParsedDocument(
        segments=[StructuredTextSegment(text="text", page_start=1, page_end=1)],
        text_char_count=4,
    )
    with patch(
        "app.services.docling_parser.parse_document",
        return_value=expected,
    ) as mock_parse:
        actual = asyncio.run(
            parse_document_async(
                b"%PDF-test",
                "policy.pdf",
                settings=_settings(docling_process_isolation=False),
            )
        )

    assert actual is expected
    assert actual.page_count == 1
    mock_parse.assert_called_once()


def test_parse_document_async_isolates_with_parser_only_configuration():
    response = (
        "ok",
        4,
        1,
        (),
        "docling",
        "test-version",
        "Canonical OCR body",
        (("text", 1, 1),),
    )
    context = _FakeSpawnContext(response)

    with patch(
        "app.services.docling_parser._get_spawn_context",
        return_value=context,
    ):
        actual = asyncio.run(
            parse_document_async(
                b"%PDF-test",
                r"C:\\private\\uploads\\policy.pdf",
                settings=_settings(),
                include_canonical_text=True,
            )
        )

    assert actual.segments == [
        StructuredTextSegment(text="text", page_start=1, page_end=1)
    ]
    assert actual.parser_version == "test-version"
    assert actual.canonical_text == "Canonical OCR body"
    assert context.process is not None
    assert context.process.started is True
    assert context.process.daemon is True
    assert context.process.target is _docling_worker_entrypoint
    assert context.process.args[1] == "policy.pdf"
    child_config = context.process.args[2]
    assert isinstance(child_config, _DoclingParserConfig)
    assert not hasattr(child_config, "supabase_service_role_key")
    assert not hasattr(child_config, "supabase_jwt_secret")
    assert context.process.args[3] is True
    assert context.process.join_calls == [0]
    assert context.process.closed is True
    assert context.receive_connection.closed is True
    assert context.send_connection.closed is True


@pytest.mark.parametrize(
    "blocking_primitive",
    ["start", "receive"],
)
def test_process_start_and_ipc_receive_do_not_block_event_loop(
    blocking_primitive: str,
):
    response = (
        "ok",
        4,
        1,
        (),
        "docling",
        "test-version",
        None,
        (("text", 1, 1),),
    )
    context = _FakeSpawnContext(
        response,
        start_delay=0.1 if blocking_primitive == "start" else 0,
        receive_delay=0.1 if blocking_primitive == "receive" else 0,
    )

    async def run_probe() -> bool:
        with patch(
            "app.services.docling_parser._get_spawn_context",
            return_value=context,
        ):
            parse_task = asyncio.create_task(
                parse_document_async(
                    b"%PDF-test",
                    "policy.pdf",
                    settings=_settings(),
                )
            )
            await asyncio.sleep(0.02)
            event_loop_was_responsive = not parse_task.done()
            await parse_task
            return event_loop_was_responsive

    assert asyncio.run(run_probe()) is True


def test_real_spawn_reports_preflight_failure_without_loading_ocr_models():
    with pytest.raises(DoclingParseError) as exc_info:
        asyncio.run(
            parse_document_async(
                b"not-a-valid-pdf",
                r"C:\\private\\invalid.pdf",
                settings=_settings(docling_job_timeout_seconds=30),
            )
        )

    error = exc_info.value
    assert str(error) == "Docling could not produce a complete page-aware parse."
    assert error.failure_kind == "parse_failed"
    assert error.parser_name == "docling"
    assert "private" not in str(error)


def test_parse_document_async_timeout_terminates_kills_and_joins_worker():
    context = _FakeSpawnContext(
        None,
        alive_after_start=True,
        stays_alive_after_terminate=True,
    )

    with patch(
        "app.services.docling_parser._get_spawn_context",
        return_value=context,
    ):
        with pytest.raises(DoclingParseError, match="whole-job timeout"):
            asyncio.run(
                parse_document_async(
                    b"%PDF-test",
                    r"C:\\private\\policy.pdf",
                    settings=_settings(docling_job_timeout_seconds=0.01),
                )
            )

    assert context.process is not None
    assert context.process.terminate_calls == 1
    assert context.process.kill_calls == 1
    assert len(context.process.join_calls) >= 2
    assert context.process.closed is True
    assert context.process.alive is False


def test_parse_document_async_cancellation_terminates_and_joins_worker():
    context = _FakeSpawnContext(None, alive_after_start=True)

    async def cancel_parse() -> None:
        with patch(
            "app.services.docling_parser._get_spawn_context",
            return_value=context,
        ):
            task = asyncio.create_task(
                parse_document_async(
                    b"%PDF-test",
                    "policy.pdf",
                    settings=_settings(docling_job_timeout_seconds=60),
                )
            )
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(cancel_parse())

    assert context.process is not None
    assert context.process.terminate_calls == 1
    assert context.process.kill_calls == 0
    assert context.process.join_calls
    assert context.process.closed is True


def test_docling_worker_does_not_send_exception_paths_or_tracebacks():
    send_connection = _FakeSendConnection()
    secret_error = DoclingParseError(
        r"C:\\private\\models\\model.bin failed\nTraceback: internal detail",
        page_count=3,
        failed_pages=(2, 3),
        parser_version="test-version",
    )

    def fail_without_secrets(*_args: object, **_kwargs: object) -> ParsedDocument:
        assert "SUPABASE_SERVICE_ROLE_KEY" not in os.environ
        assert "SUPABASE_JWT_SECRET" not in os.environ
        raise secret_error

    with (
        patch.dict(
            os.environ,
            {
                "SUPABASE_SERVICE_ROLE_KEY": "must-not-reach-ocr",
                "SUPABASE_JWT_SECRET": "must-not-reach-ocr",
            },
        ),
        patch(
            "app.services.docling_parser.parse_document",
            side_effect=fail_without_secrets,
        ),
    ):
        _docling_worker_entrypoint(
            b"%PDF-test",
            "policy.pdf",
            _DoclingParserConfig.from_settings(_settings()),
            False,
            send_connection,
        )

    assert send_connection.sent == (
        "parse_error",
        "parse_failed",
        3,
        (2, 3),
        "docling",
        "test-version",
        None,
    )
    assert "private" not in repr(send_connection.sent)
    assert "Traceback" not in repr(send_connection.sent)
    assert send_connection.closed is True


def test_parse_document_async_preserves_safe_failure_metadata():
    context = _FakeSpawnContext(
        (
            "parse_error",
            "timeout",
            4,
            (3, 4),
            "docling",
            "test-version",
            None,
        )
    )

    with patch(
        "app.services.docling_parser._get_spawn_context",
        return_value=context,
    ):
        with pytest.raises(DoclingParseError) as exc_info:
            asyncio.run(
                parse_document_async(
                    b"%PDF-test",
                    r"C:\\private\\policy.pdf",
                    settings=_settings(),
                )
            )

    error = exc_info.value
    assert str(error) == "Docling could not produce a complete page-aware parse."
    assert error.page_count == 4
    assert error.failed_pages == (3, 4)
    assert error.parser_name == "docling"
    assert error.parser_version == "test-version"
    assert error.failure_kind == "timeout"
    assert error.text_char_count is None
    assert "private" not in str(error)


@pytest.mark.parametrize(
    ("segment_text", "canonical_text"),
    [
        ("five!", "tiny"),
        ("tiny", "five!"),
    ],
)
def test_docling_worker_rejects_large_text_before_success_ipc(
    segment_text: str,
    canonical_text: str,
):
    send_connection = _FakeSendConnection()
    parsed = ParsedDocument(
        segments=[
            StructuredTextSegment(
                text=segment_text,
                page_start=1,
                page_end=1,
            )
        ],
        text_char_count=len(segment_text),
        canonical_text=canonical_text,
        page_count=1,
        parser_version="test-version",
    )

    with (
        patch.dict(os.environ, {}, clear=False),
        patch(
            "app.services.docling_parser.parse_document",
            return_value=parsed,
        ),
    ):
        _docling_worker_entrypoint(
            b"%PDF-test",
            "policy.pdf",
            _DoclingParserConfig.from_settings(
                _settings(document_max_extracted_chars=4)
            ),
            True,
            send_connection,
        )

    assert send_connection.sent == (
        "parse_error",
        "extracted_text_too_large",
        1,
        (),
        "docling",
        "test-version",
        len(segment_text),
    )


def test_docling_worker_omits_unrequested_canonical_text_from_success_ipc():
    send_connection = _FakeSendConnection()
    parsed = ParsedDocument(
        segments=[
            StructuredTextSegment(text="tiny", page_start=1, page_end=1)
        ],
        text_char_count=4,
        canonical_text="canonical text larger than the production limit",
        page_count=1,
        parser_version="test-version",
    )

    with (
        patch.dict(os.environ, {}, clear=False),
        patch(
            "app.services.docling_parser.parse_document",
            return_value=parsed,
        ) as mock_parse,
    ):
        _docling_worker_entrypoint(
            b"%PDF-test",
            "policy.pdf",
            _DoclingParserConfig.from_settings(
                _settings(document_max_extracted_chars=4)
            ),
            False,
            send_connection,
        )

    assert isinstance(send_connection.sent, tuple)
    assert send_connection.sent[0] == "ok"
    assert send_connection.sent[6] is None
    mock_parse.assert_called_once()
    assert mock_parse.call_args.kwargs["include_canonical_text"] is False


def test_settings_rejects_heartbeat_slower_than_one_third_of_lease():
    with pytest.raises(ValueError, match="one-third"):
        _settings(
            document_ingestion_lease_seconds=90,
            document_ingestion_heartbeat_seconds=31,
        )

    valid = _settings(
        document_ingestion_lease_seconds=90,
        document_ingestion_heartbeat_seconds=30,
    )
    assert valid.document_ingestion_heartbeat_seconds == 30


def test_structured_segments_keep_children_and_page_provenance():
    segments = [
        StructuredTextSegment("First structured segment", page_start=1, page_end=1),
        StructuredTextSegment("Second structured segment", page_start=2, page_end=2),
    ]

    parents = create_parent_child_chunks_from_segments(
        segments,
        "document-1",
        parent_chunk_size=30,
    )

    assert len(parents) == 2
    assert parents[0].document_id == "document-1"
    assert parents[0].page_start == 1
    assert parents[0].page_end == 1
    assert parents[0].children[0].parent_id == parents[0].id
    assert parents[0].children[0].page_start == 1
    assert parents[1].page_start == 2
    assert parents[1].children[0].text == "Second structured segment"


def test_structured_course_records_split_before_parent_grouping():
    segments = [
        StructuredTextSegment(
            "GE013 Technology and Innovation for the Future\n"
            "Description for course 13\n"
            "<!-- formula-not-decoded -->\n"
            "3 (3-0-6)\n"
            "ศท. 0 1 4 สุนทรียภาพและสุขภาวะเพื่อชีวิต\n"
            "GE 01 4 Aesthetics and Well-being for Life\n"
            "How to live a meaningful life through arts and recreation.",
            page_start=8,
            page_end=9,
        )
    ]

    parents = create_parent_child_chunks_from_segments(
        segments,
        "document-1",
        parent_chunk_size=1500,
    )

    assert len(parents) == 2
    assert len(parents[0].children) == 1
    assert len(parents[1].children) == 1
    assert "GE014" not in parents[0].text
    assert parents[1].text.startswith("ศท.014")
    assert "GE014 Aesthetics and Well-being for Life" in parents[1].text
    assert parents[1].page_start == 8
    assert parents[1].page_end == 9


def test_separate_thai_and_english_code_segments_stay_in_one_parent():
    segments = [
        StructuredTextSegment("ศท. 0 1 4 ชื่อวิชา", page_start=9, page_end=9),
        StructuredTextSegment(
            "GE 01 4 Aesthetics and Well-being for Life",
            page_start=9,
            page_end=9,
        ),
    ]

    parents = create_parent_child_chunks_from_segments(
        segments,
        "document-1",
        parent_chunk_size=1500,
    )

    assert len(parents) == 1
    assert len(parents[0].children) == 2
    assert "ศท.014" in parents[0].text
    assert "GE014" in parents[0].text


def test_structured_chunking_repairs_safe_thai_layout_gaps_before_storage():
    parents = create_parent_child_chunks_from_segments(
        [
            StructuredTextSegment(
                "บริษัท โทรคมนาคมแห่งชาติ จ ำกัด และเ ป ็นบริษัทมหาชน",
                page_start=1,
                page_end=1,
            )
        ],
        document_id="doc-thai-layout-spacing",
    )

    assert parents[0].text == (
        "บริษัท โทรคมนาคมแห่งชาติ จำกัด และเป็นบริษัทมหาชน"
    )
    assert parents[0].children[0].text == parents[0].text



@pytest.mark.parametrize(
    "intro,header,row1,row2",
    [
        (
            "บทนำการตั้งค่าเครื่องกลึงและระยะปลอดภัยในโรงฝึกงาน",
            "[Table header p1.t1]\nรหัสเครื่อง | แรงบิดสูงสุด\n[/Table header p1.t1]",
            "[Table row p1.t1.r2]\nรหัสเครื่อง: LATHE-01\nแรงบิดสูงสุด: 45 Nm\n[/Table row p1.t1.r2]",
            "[Table row p1.t1.r3]\nรหัสเครื่อง: LATHE-02\nแรงบิดสูงสุด: 60 Nm\n[/Table row p1.t1.r3]",
        ),
        (
            "คำแนะนำการควบคุมความชื้นและการให้น้ำในเรือนเพาะชำกล้วยไม้",
            "[Table header p2.t1]\nแปลงเพาะ | ปริมาณน้ำ\n[/Table header p2.t1]",
            "[Table row p2.t1.r2]\nแปลงเพาะ: ORCHID-A1\nปริมาณน้ำ: 10 ลิตร/วัน\n[/Table row p2.t1.r2]",
            "[Table row p2.t1.r3]\nแปลงเพาะ: ORCHID-A2\nปริมาณน้ำ: 15 ลิตร/วัน\n[/Table row p2.t1.r3]",
        ),
    ],
)
def test_table_header_not_stranded_and_repeated_on_split_table_parents(intro, header, row1, row2):
    segments = [
        StructuredTextSegment(intro, page_start=1, page_end=1),
        StructuredTextSegment(header, page_start=1, page_end=1),
        StructuredTextSegment(row1, page_start=1, page_end=1),
        StructuredTextSegment(row2, page_start=1, page_end=1),
    ]
    # Size budget allows intro + header, but row1 overflows; header must move with row1,
    # and when row2 overflows into the next parent, header must be prepended to parent.text.
    budget = len(intro) + len(header) + 5
    parents = create_parent_child_chunks_from_segments(
        segments,
        document_id="doc-table-continuity",
        parent_chunk_size=budget,
    )
    assert len(parents) == 3
    assert header not in parents[0].text
    assert header in parents[1].text and row1 in parents[1].text
    assert header in parents[2].text and row2 in parents[2].text


def test_two_consecutive_tables_transition_flushes_and_never_mixes_headers():
    t1_header = "[Table header p1.t1]\nรหัสวัสดุ | ความหนาแน่น\n[/Table header p1.t1]"
    t1_row1 = "[Table row p1.t1.r1]\nรหัสวัสดุ: MAT-01\nความหนาแน่น: 2.7 g/cm3\n[/Table row p1.t1.r1]"
    t2_header = "[Table header p1.t2]\nเกรดสารเคมี | จุดเดือด\n[/Table header p1.t2]"
    t2_row1 = "[Table row p1.t2.r1]\nเกรดสารเคมี: CHEM-A\nจุดเดือด: 120 C\n[/Table row p1.t2.r1]"

    segments = [
        StructuredTextSegment(t1_header, page_start=1, page_end=1),
        StructuredTextSegment(t1_row1, page_start=1, page_end=1),
        StructuredTextSegment(t2_header, page_start=1, page_end=1),
        StructuredTextSegment(t2_row1, page_start=1, page_end=1),
    ]
    parents = create_parent_child_chunks_from_segments(
        segments,
        document_id="doc-two-tables",
        parent_chunk_size=5000,
    )
    assert len(parents) == 2
    # Table 1 chunk must contain T1 header and row, but NOT T2
    assert "p1.t1" in parents[0].text
    assert "MAT-01" in parents[0].text
    assert "p1.t2" not in parents[0].text
    assert "CHEM-A" not in parents[0].text

    # Table 2 chunk must contain T2 header and row, but NOT T1
    assert "p1.t2" in parents[1].text
    assert "CHEM-A" in parents[1].text
    assert "p1.t1" not in parents[1].text
    assert "MAT-01" not in parents[1].text


def test_table_across_pages_preserves_page_provenance_on_continuation():
    header = "[Table header p1.t1]\nรหัสส่วนประกอบ | จำนวน\n[/Table header p1.t1]"
    row1 = "[Table row p1.t1.r1]\nรหัสส่วนประกอบ: PART-A\nจำนวน: 10\n[/Table row p1.t1.r1]"
    row2 = "[Table row p1.t1.r2]\nรหัสส่วนประกอบ: PART-B\nจำนวน: 20\n[/Table row p1.t1.r2]"

    segments = [
        StructuredTextSegment(header, page_start=1, page_end=1),
        StructuredTextSegment(row1, page_start=1, page_end=1),
        StructuredTextSegment(row2, page_start=2, page_end=2),
    ]
    # Budget fits header + row1, forcing row2 into a continuation parent
    budget = len(header) + len(row1) + 10
    parents = create_parent_child_chunks_from_segments(
        segments,
        document_id="doc-cross-page-table",
        parent_chunk_size=budget,
    )
    assert len(parents) == 2
    assert parents[0].page_start == 1 and parents[0].page_end == 1
    # Continuation parent receives the prepended header text
    assert header in parents[1].text
    assert row2 in parents[1].text
    # Continuation parent preserves header page provenance (page 1 from header, page 2 from row)
    assert parents[1].page_start == 1
    assert parents[1].page_end == 2
    # Continuation parent does not duplicate child chunks
    assert len(parents[1].children) == 1
    assert parents[1].children[0].text == row2
    assert parents[1].children[0].page_start == 2


def test_table_without_header_never_prepends_fabricated_header():
    row1 = "[Table row p1.t1.r1]\nรายการ: ค่าเช่า\nจำนวนเงิน: 5000\n[/Table row p1.t1.r1]"
    row2 = "[Table row p1.t1.r2]\nรายการ: ค่าไฟ\nจำนวนเงิน: 1200\n[/Table row p1.t1.r2]"

    segments = [
        StructuredTextSegment(row1, page_start=1, page_end=1),
        StructuredTextSegment(row2, page_start=1, page_end=1),
    ]
    budget = len(row1) + 5
    parents = create_parent_child_chunks_from_segments(
        segments,
        document_id="doc-headerless-table",
        parent_chunk_size=budget,
    )
    assert len(parents) == 2
    assert "[Table header" not in parents[0].text
    assert "[Table header" not in parents[1].text
    assert len(parents[0].children) == 1 and parents[0].children[0].text == row1
    assert len(parents[1].children) == 1 and parents[1].children[0].text == row2


def test_consecutive_table_headers_without_rows_flush_cleanly():
    t1_header = "[Table header p1.t1]\nรหัสส่วนงาน | หน้าที่\n[/Table header p1.t1]"
    t2_header = "[Table header p1.t2]\nรหัสโครงการ | งบประมาณ\n[/Table header p1.t2]"
    t2_row1 = "[Table row p1.t2.r1]\nรหัสโครงการ: PROJ-01\nงบประมาณ: 500,000 บาท\n[/Table row p1.t2.r1]"

    segments = [
        StructuredTextSegment(t1_header, page_start=1, page_end=1),
        StructuredTextSegment(t2_header, page_start=1, page_end=1),
        StructuredTextSegment(t2_row1, page_start=1, page_end=1),
    ]
    parents = create_parent_child_chunks_from_segments(
        segments,
        document_id="doc-consecutive-headers",
        parent_chunk_size=5000,
    )
    assert len(parents) == 2
    assert "p1.t1" in parents[0].text
    assert "p1.t2" not in parents[0].text
    assert "p1.t2" in parents[1].text
    assert "p1.t1" not in parents[1].text

