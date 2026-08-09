"""Regression coverage for native PDFs with incomplete Unicode mappings."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from app.core.config import Settings
from app.services.chunking import (
    StructuredTextSegment,
    create_parent_child_chunks_from_segments,
)
from app.services.docling_parser import parse_document


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "native-extraction-regression"
REGRESSION_PDF = FIXTURE_DIR / "curriculum-english-1694916989.pdf"


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "supabase_url": "http://localhost:54321",
        "supabase_service_role_key": "test-service-role-key",
        "supabase_jwt_secret": "test-jwt-secret",
        "document_parser_mode": "docling",
        "docling_process_isolation": False,
        "docling_enable_heading_recovery": False,
    }
    values.update(overrides)
    return Settings(**values)


def test_regression_pdf_is_recovered_by_native_fallback_without_ocr() -> None:
    parsed = parse_document(
        REGRESSION_PDF.read_bytes(),
        REGRESSION_PDF.name,
        settings=_settings(),
    )

    assert "ENL211" in (parsed.canonical_text or "")
    assert "Listening and Speaking II" in (parsed.canonical_text or "")
    page_six_profile = next(
        profile
        for profile in parsed.extraction_profile
        if profile.page_number == 6
    )
    assert page_six_profile.method == "pdfplumber_native_rescue"
    assert page_six_profile.fallback_reasons
    assert page_six_profile.primary_extractor == "pymupdf"
    assert page_six_profile.fallback_extractor == "pdfplumber"
    assert any(
        source_id.startswith("pdfplumber:p6:")
        for source_id in page_six_profile.quality_metrics["source_block_ids"]
    )

    parents = create_parent_child_chunks_from_segments(
        parsed.segments,
        "513a3a1a-78eb-43d0-80fa-5fbe1274a7b8",
    )
    parent = next(parent for parent in parents if "ENL211" in parent.text)
    child = next(child for child in parent.children if "ENL211" in child.text)
    assert "Listening and Speaking II" in child.text
    assert all(
        profile.method != "ppocrv5_th"
        for profile in parsed.extraction_profile
        if profile.page_number == 6
    )


def test_quality_assessment_requires_multiple_signals_for_native_fallback() -> None:
    from app.services.native_pdf_extraction import (
        CanonicalBlock,
        FontResourceEvidence,
        TextOperatorEvidence,
        assess_page_extraction,
    )

    primary = [
        CanonicalBlock(
            page_number=1,
            text="11",
            bbox=(93.5, 91.7, 104.3, 108.3),
            reading_order=0,
        )
    ]
    fonts = [
        FontResourceEvidence(
            resource_name="/F2",
            base_font="/ABCDEF+ExampleFont",
            used=True,
            has_to_unicode=False,
        )
    ]
    operators = TextOperatorEvidence(
        text_operator_count=2,
        non_whitespace_character_count=34,
        fonts_used=("/F2",),
    )

    suspicious = assess_page_extraction(
        page_number=1,
        primary_blocks=primary,
        font_resources=fonts,
        text_operators=operators,
        page_bbox=(0.0, 0.0, 595.0, 842.0),
        native_crosscheck_text="ENL211 Listening and Speaking II",
    )
    assert suspicious.status == "suspicious"
    assert suspicious.fallback_recommended is True
    assert "active_font_missing_tounicode" in suspicious.signals
    assert "native_extractor_disagreement" in suspicious.signals

    trusted = assess_page_extraction(
        page_number=1,
        primary_blocks=[
            CanonicalBlock(
                page_number=1,
                text="Complete native text",
                bbox=(72.0, 72.0, 240.0, 90.0),
                reading_order=0,
            )
        ],
        font_resources=fonts,
        text_operators=TextOperatorEvidence(
            text_operator_count=1,
            non_whitespace_character_count=18,
            fonts_used=("/F2",),
        ),
        page_bbox=(0.0, 0.0, 595.0, 842.0),
        native_crosscheck_text="Complete native text",
    )
    assert trusted.status == "trusted"
    assert trusted.fallback_recommended is False


def test_reconciliation_replaces_partial_row_without_duplication() -> None:
    from app.services.native_pdf_extraction import (
        CanonicalBlock,
        reconcile_page_blocks,
    )

    primary = [
        CanonicalBlock(
            page_number=6,
            text="11",
            bbox=(93.5, 91.7, 104.3, 108.3),
            reading_order=0,
        )
    ]
    secondary = [
        CanonicalBlock(
            page_number=6,
            text="ENL211 Listening and Speaking II",
            bbox=(70.9, 91.7, 250.0, 108.3),
            reading_order=0,
            source_extractor="pdfplumber",
            confidence=0.97,
        )
    ]

    reconciled = reconcile_page_blocks(primary, secondary)

    assert [block.text for block in reconciled] == [
        "ENL211 Listening and Speaking II"
    ]
    assert reconciled[0].source_extractor == "pdfplumber"
    assert "primary_character_loss" in reconciled[0].recovery_reasons


def test_reconciliation_does_not_duplicate_a_complete_split_row() -> None:
    from app.services.native_pdf_extraction import (
        CanonicalBlock,
        reconcile_page_blocks,
    )

    primary = [
        CanonicalBlock(
            page_number=1,
            text="ABC.402",
            bbox=(70.0, 100.0, 108.0, 112.0),
            reading_order=0,
        ),
        CanonicalBlock(
            page_number=1,
            text="English in Music and Movies",
            bbox=(112.0, 100.0, 265.0, 112.0),
            reading_order=1,
        ),
    ]
    secondary = [
        CanonicalBlock(
            page_number=1,
            text="ABC.402 English in Music and Movies",
            bbox=(70.0, 100.0, 265.0, 112.0),
            reading_order=0,
            source_extractor="pdfplumber",
        )
    ]

    reconciled = reconcile_page_blocks(primary, secondary)

    assert [block.text for block in reconciled] == [
        "ABC.402",
        "English in Music and Movies",
    ]


def test_reconciliation_never_matches_across_owned_columns() -> None:
    from app.services.native_pdf_extraction import (
        CanonicalBlock,
        reconcile_page_blocks,
    )

    primary = [
        CanonicalBlock(
            page_number=1,
            text="Account total 100",
            bbox=(40.0, 100.0, 180.0, 112.0),
            reading_order=0,
            column_id="left",
        )
    ]
    secondary = [
        CanonicalBlock(
            page_number=1,
            text="Account total 100 USD",
            bbox=(320.0, 100.0, 500.0, 112.0),
            reading_order=0,
            source_extractor="pdfplumber",
            column_id="right",
        )
    ]

    reconciled = reconcile_page_blocks(primary, secondary)

    assert [block.text for block in reconciled] == [
        "Account total 100",
        "Account total 100 USD",
    ]


def test_reconciliation_keeps_repeated_text_in_distinct_columns() -> None:
    from app.services.native_pdf_extraction import (
        CanonicalBlock,
        reconcile_page_blocks,
    )

    primary = [
        CanonicalBlock(
            page_number=1,
            text="N/A",
            bbox=(40.0, 100.0, 80.0, 112.0),
            reading_order=0,
            column_id="left",
        )
    ]
    secondary = [
        CanonicalBlock(
            page_number=1,
            text="N/A",
            bbox=(320.0, 100.0, 360.0, 112.0),
            reading_order=0,
            source_extractor="pdfplumber",
            column_id="right",
        )
    ]

    reconciled = reconcile_page_blocks(primary, secondary)

    assert [(block.text, block.column_id) for block in reconciled] == [
        ("N/A", "left"),
        ("N/A", "right"),
    ]


def test_reconciliation_keeps_recovered_text_inside_table_ownership() -> None:
    from app.services.native_pdf_extraction import (
        CanonicalBlock,
        reconcile_page_blocks,
    )

    primary = [
        CanonicalBlock(
            page_number=1,
            text="row one\nrow three",
            bbox=(50.0, 50.0, 550.0, 300.0),
            reading_order=0,
            block_type="table",
            table_id="table-1",
        )
    ]
    secondary = [
        CanonicalBlock(
            page_number=1,
            text="row two",
            bbox=(70.0, 130.0, 180.0, 145.0),
            reading_order=0,
            source_extractor="pdfplumber",
        )
    ]

    reconciled = reconcile_page_blocks(primary, secondary)

    recovered = next(block for block in reconciled if block.text == "row two")
    assert recovered.table_id == "table-1"
    assert recovered.source_extractor == "pdfplumber"


def test_reconciliation_replaces_punctuation_shell_with_semantic_row() -> None:
    from app.services.native_pdf_extraction import (
        CanonicalBlock,
        reconcile_page_blocks,
    )

    primary = [
        CanonicalBlock(
            page_number=1,
            text="( - - )",
            bbox=(260.0, 100.0, 330.0, 112.0),
            reading_order=0,
        )
    ]
    secondary = [
        CanonicalBlock(
            page_number=1,
            text="3 (3 - 0 - 6)",
            bbox=(240.0, 100.0, 350.0, 112.0),
            reading_order=0,
            source_extractor="pdfplumber",
        )
    ]

    reconciled = reconcile_page_blocks(primary, secondary)

    assert [block.text for block in reconciled] == ["3 (3 - 0 - 6)"]


def test_reconciliation_recovers_an_internal_character_loss_on_same_row() -> None:
    from app.services.native_pdf_extraction import (
        CanonicalBlock,
        reconcile_page_blocks,
    )

    primary = [
        CanonicalBlock(
            page_number=1,
            text="AB21 Business Writing",
            bbox=(70.0, 100.0, 250.0, 112.0),
            reading_order=0,
        )
    ]
    secondary = [
        CanonicalBlock(
            page_number=1,
            text="AB521 Business Writing",
            bbox=(70.0, 100.0, 255.0, 112.0),
            reading_order=0,
            source_extractor="pdfplumber",
        )
    ]

    reconciled = reconcile_page_blocks(primary, secondary)

    assert [block.text for block in reconciled] == ["AB521 Business Writing"]


def test_reconciliation_does_not_prefer_a_longer_transposed_secondary() -> None:
    from app.services.native_pdf_extraction import (
        CanonicalBlock,
        reconcile_page_blocks,
    )

    primary = [
        CanonicalBlock(
            page_number=1,
            text="ผู้สอนและการศึกษา",
            bbox=(70.0, 100.0, 250.0, 112.0),
            reading_order=0,
        )
    ]
    secondary = [
        CanonicalBlock(
            page_number=1,
            text="ผสู้ อนและการศึกษา",
            bbox=(70.0, 100.0, 255.0, 112.0),
            reading_order=0,
            source_extractor="pdfplumber",
        )
    ]

    reconciled = reconcile_page_blocks(primary, secondary)

    assert [block.text for block in reconciled] == ["ผู้สอนและการศึกษา"]


def test_reconciliation_preserves_a_complete_long_primary_when_secondary_is_noisy() -> None:
    from app.services.native_pdf_extraction import (
        CanonicalBlock,
        reconcile_page_blocks,
    )

    primary_text = (
        "ระหว่างนักศึกษาและอาจารย์ผู้สอนและการศึกษาด้วยตนเองของนักศึกษา "
        "ชั่วโมงต่อสัปดาห์"
    )
    secondary_text = (
        "ระหว่างนักศึกษาและอาจารย์ผสู้ อนและการศึกษาด้วยตนเองของนักศึกษา "
        "6 ชั่วโมงต่อสัปดาห์"
    )
    primary = [
        CanonicalBlock(
            page_number=1,
            text=primary_text,
            bbox=(70.0, 100.0, 500.0, 112.0),
            reading_order=0,
        )
    ]
    secondary = [
        CanonicalBlock(
            page_number=1,
            text=secondary_text,
            bbox=(70.0, 100.0, 505.0, 112.0),
            reading_order=0,
            source_extractor="pdfplumber",
        )
    ]

    reconciled = reconcile_page_blocks(primary, secondary)

    assert [block.text for block in reconciled] == [primary_text]


def test_failed_native_extractors_route_only_the_unresolved_page_to_ocr() -> None:
    from app.services.docling_parser import (
        _PdfBatch,
        _resolve_native_pdf_batches,
    )

    source_batch = _PdfBatch(page_start=4, page_end=4, is_scanned=False)
    with patch(
        "app.services.docling_parser._extract_native_batch_pages",
        return_value={4: None},
    ):
        batches, canonical_pages = _resolve_native_pdf_batches(
            b"synthetic-pdf",
            [source_batch],
            _settings(),
        )

    assert canonical_pages == {}
    assert batches == [
        _PdfBatch(
            page_start=4,
            page_end=4,
            is_scanned=False,
            force_full_page_ocr=True,
        )
    ]


def test_chunk_gate_drops_noise_and_merges_short_identifier_with_context() -> None:
    parents = create_parent_child_chunks_from_segments(
        [
            StructuredTextSegment(text=".", page_start=1, page_end=1),
            StructuredTextSegment(text="ZX42", page_start=1, page_end=1),
            StructuredTextSegment(
                text="Pump pressure alarm",
                page_start=1,
                page_end=1,
            ),
        ],
        "document-id",
    )

    assert len(parents) == 1
    assert len(parents[0].children) == 1
    assert parents[0].children[0].text == "ZX42\nPump pressure alarm"
    assert "." not in {child.text for parent in parents for child in parent.children}


def test_orphan_page_number_is_not_an_embedding_child() -> None:
    parents = create_parent_child_chunks_from_segments(
        [
            StructuredTextSegment(text="7", page_start=1, page_end=1),
            StructuredTextSegment(
                text="A meaningful paragraph with context.",
                page_start=1,
                page_end=1,
            ),
        ],
        "document-id",
    )

    assert all(
        child.text != "7"
        for parent in parents
        for child in parent.children
    )


def test_number_with_table_ownership_is_merged_instead_of_dropped() -> None:
    parents = create_parent_child_chunks_from_segments(
        [
            StructuredTextSegment(
                text="42",
                page_start=1,
                page_end=1,
                structural_owner="table:p1:t0",
            ),
            StructuredTextSegment(
                text="Amount due",
                page_start=1,
                page_end=1,
                structural_owner="table:p1:t0",
            ),
        ],
        "document-id",
    )

    assert parents[0].children[0].text == "42\nAmount due"


def test_embedding_hash_mismatch_fails_closed() -> None:
    from app.services.chunk_quality import (
        assert_embedding_content_integrity,
        content_sequence_hash,
    )

    canonical_hash = content_sequence_hash(["first", "second"])
    assert_embedding_content_integrity(
        canonical_hash,
        content_sequence_hash(["first", "second"]),
    )
    with pytest.raises(ValueError, match="content hash mismatch"):
        assert_embedding_content_integrity(
            canonical_hash,
            content_sequence_hash(["first", "changed"]),
        )
