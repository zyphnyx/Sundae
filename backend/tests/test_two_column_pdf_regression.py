"""Regression coverage for a second, native two-column PDF shape."""

from __future__ import annotations

import json

import fitz

from app.core.config import Settings
from app.services.answer_spec import build_answer_spec, parse_and_validate_records
from app.services.docling_parser import parse_document
from app.utils.query_intent import classify_query


def _make_two_column_pdf() -> bytes:
    pdf = fitz.open()
    try:
        page = pdf.new_page(width=600, height=400)
        page.draw_rect(fitz.Rect(50, 50, 550, 350), color=(0, 0, 0), width=1)
        page.draw_line((300, 50), (300, 350), color=(0, 0, 0), width=1)
        for y in (100, 180, 260):
            page.draw_line((50, y), (550, y), color=(0, 0, 0), width=1)
        page.insert_text((60, 80), "Name")
        page.insert_text((310, 80), "Role")
        page.insert_text((60, 140), "Alice Example")
        page.insert_text((310, 140), "Director")
        page.insert_text((60, 220), "Bob Example")
        page.insert_text((310, 220), "Manager")
        return pdf.tobytes()
    finally:
        pdf.close()


def test_second_native_two_column_pdf_preserves_rows_and_never_cross_pairs():
    settings = Settings(
        supabase_url="http://localhost:54321",
        supabase_service_role_key="test-service-role-key",
        supabase_jwt_secret="test-jwt-secret",
        document_parser_mode="docling",
        docling_native_text_min_chars=20,
    )
    parsed = parse_document(
        _make_two_column_pdf(),
        "second-two-column.pdf",
        settings=settings,
    )
    source = "\n\n".join(segment.text for segment in parsed.segments)

    assert "[Table row p1.t1.r2]" in source
    assert "Alice Example" in source and "Bob Example" in source
    assert "[Table row p1.t1.r3]" in source
    assert "Director" in source and "Manager" in source

    query = "List each person with their role"
    spec = build_answer_spec(query, classify_query(query))
    payload = {
        "records": [
            {
                "fields": {"name": "Alice Example", "role": "Director"},
                "evidence": {
                    "name": {"source": 1, "quote": "Alice Example"},
                    "role": {"source": 1, "quote": "Director"},
                },
            },
            {
                "fields": {"name": "Bob Example", "role": "Manager"},
                "evidence": {
                    "name": {"source": 1, "quote": "Bob Example"},
                    "role": {"source": 1, "quote": "Manager"},
                },
            },
        ]
    }

    validation = parse_and_validate_records(
        json.dumps(payload),
        spec,
        [source],
    )

    assert validation.status == "complete", validation.errors

    cross_row_payload = {
        "records": [
            {
                "fields": {"name": "Alice Example", "role": "Manager"},
                "evidence": {
                    "name": {"source": 1, "quote": "Alice Example"},
                    "role": {"source": 1, "quote": "Manager"},
                },
            }
        ]
    }
    cross_row_validation = parse_and_validate_records(
        json.dumps(cross_row_payload),
        spec,
        [source],
    )

    # Explicit row ownership allows a real pair and still rejects values from
    # different rows instead of relying on their nearby text positions.
    assert cross_row_validation.status == "invalid"
    assert "cross_column_or_row_pairing" in cross_row_validation.errors
