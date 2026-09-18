"""P9 semantic-regression guards for the two proven V10 transitions."""

from __future__ import annotations

import json
from dataclasses import replace

from app.services.answer_spec import (
    build_answer_spec,
    discover_structured_record_candidates,
    parse_and_validate_records,
)
from app.services.citation_utils import (
    build_extractive_fallback_answer,
    validate_extractively_grounded_claims,
)
from app.utils.query_intent import classify_query


PROD_QUERY = "ระบบรองรับ PDF แบบ native และ PDF แบบสแกนอย่างไร?"


def test_prod_fallback_rejoins_source_owned_connector_continuation() -> None:
    source = (
        "Sundae เป็นระบบจัดการความรู้จากเอกสารสำหรับตอบคำถามแบบอ้างอิงหลักฐาน "
        "รองรับ PDF แบบ native\n\n"
        "และ PDF แบบสแกน โดยไฟล์สแกนผ่านกระบวนการ OCR และจำกัดขนาดไฟล์ PDF สูงสุด 50 MB"
    )

    answer = build_extractive_fallback_answer(PROD_QUERY, [source])

    assert answer is not None
    assert "PDF แบบ native" in answer
    assert "PDF แบบสแกน" in answer
    assert "OCR" in answer
    assert validate_extractively_grounded_claims(answer, [source])


def test_prod_fallback_does_not_synthesize_an_unobserved_facet() -> None:
    source = (
        "Sundae เป็นระบบจัดการความรู้จากเอกสารสำหรับตอบคำถามแบบอ้างอิงหลักฐาน "
        "รองรับ PDF แบบ native"
    )

    answer = build_extractive_fallback_answer(PROD_QUERY, [source])

    assert answer is not None
    assert "PDF แบบ native" in answer
    assert "PDF แบบสแกน" not in answer
    assert "OCR" not in answer
    assert validate_extractively_grounded_claims(answer, [source])


def _meeting_spec():
    query = "Which people are listed and what role does each person hold?"
    return replace(
        build_answer_spec(query, classify_query(query)),
        scope={"organization": "University X"},
    )


def test_meeting_discovery_uses_scoped_markdown_table_rows() -> None:
    source = (
        "| Other organization | University X |\n"
        "|---|---|\n"
        "| Left Person | Alice Example — Dean |\n"
        "| Left Person 2 | Bob Example — Registrar |"
    )

    discovery = discover_structured_record_candidates([source], _meeting_spec())

    assert discovery.bounded
    assert discovery.raw_candidate_count == 2
    assert [candidate.raw_text for candidate in discovery.candidates] == [
        "Alice Example — Dean",
        "Bob Example — Registrar",
    ]


def test_meeting_structured_table_scope_excludes_unbounded_neighbor_bullets() -> None:
    table_source = (
        "| Other organization | University X |\n"
        "|---|---|\n"
        "| Left Person | Alice Example — Dean |\n"
        "| Left Person 2 | Bob Example — Registrar |"
    )
    neighbor_source = (
        "University X is mentioned in the surrounding meeting text.\n"
        "- Unrelated Person — Unrelated Role"
    )

    discovery = discover_structured_record_candidates(
        [table_source, neighbor_source],
        _meeting_spec(),
    )

    assert [candidate.raw_text for candidate in discovery.candidates] == [
        "Alice Example — Dean",
        "Bob Example — Registrar",
    ]


def test_meeting_markdown_scope_dedupes_narrow_ocr_duplicate_only() -> None:
    source = (
        "| Other organization | University X |\n"
        "|---|---|\n"
        "| Left Person | Alice Example — Dean |\n"
        "| Left Person 2 | AliceExample 9 9 — Dean |\n"
        "| Left Person 3 | Widget 1 — One |\n"
        "| Left Person 4 | Widget 2 — Two |"
    )

    discovery = discover_structured_record_candidates([source], _meeting_spec())

    assert [candidate.raw_text for candidate in discovery.candidates] == [
        "Alice Example — Dean",
        "Widget 1 — One",
        "Widget 2 — Two",
    ]


def test_meeting_historical_marker_scope_remains_supported() -> None:
    source = (
        "[Table column 2]\n"
        "University X\n"
        "• Alice Example\nDean\n"
        "• Bob Example\nRegistrar\n"
        "[/Table column 2]"
    )

    discovery = discover_structured_record_candidates([source], _meeting_spec())

    assert discovery.bounded
    assert discovery.raw_candidate_count == 2


def test_meeting_markdown_row_pairing_still_uses_fail_closed_validation() -> None:
    source = (
        "| Other organization | University X |\n"
        "|---|---|\n"
        "| Left Person | Alice Example — Dean |\n"
        "| Left Person 2 | Bob Example — Registrar |"
    )
    spec = replace(_meeting_spec(), allow_partial=True)
    payload = {
        "records": [
            {
                "fields": {"name": "Alice Example", "role": "Dean"},
                "evidence": {
                    "name": {"source": 1, "quote": "Alice Example — Dean"},
                    "role": {"source": 1, "quote": "Alice Example — Dean"},
                },
                "semantic_evidence": {
                    "scope.organization": {
                        "source": 1,
                        "quote": "University X",
                    }
                },
            }
        ]
    }

    result = parse_and_validate_records(
        json.dumps(payload, ensure_ascii=False),
        spec,
        [source],
    )

    assert result.validated_record_count == 1
    assert result.status == "partial"
