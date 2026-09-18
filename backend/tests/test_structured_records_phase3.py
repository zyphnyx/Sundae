"""Generic Phase 3 structured-record grounding and completeness tests."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from app.services.answer_spec import (
    StructuredCompletenessStatus,
    build_answer_spec,
    parse_and_validate_records,
    render_structured_records,
    validate_rendered_records,
)
from app.utils.query_intent import classify_query


def _base_spec(*, allow_partial: bool = False):
    return replace(
        build_answer_spec(
        "List each person with their role",
        classify_query("List each person with their role"),
        ),
        allow_partial=allow_partial,
    )


def _scoped_spec(scope: str = "Org B", *, allow_partial: bool = False):
    return replace(
        _base_spec(allow_partial=allow_partial),
        scope={"organization": scope},
    )


def _record(
    name: str,
    role: str | None,
    *,
    source: int = 1,
    name_quote: str | None = None,
    role_quote: str | None = None,
    semantic_quote: str | None = None,
):
    evidence = {
        "name": {
            "source": source,
            "quote": name if name_quote is None else name_quote,
        }
    }
    fields = {"name": name, "role": role}
    if role is not None:
        evidence["role"] = {
            "source": source,
            "quote": role if role_quote is None else role_quote,
        }
    payload = {"fields": fields, "evidence": evidence}
    if semantic_quote is not None:
        payload["semantic_evidence"] = {
            "scope.organization": {"source": source, "quote": semantic_quote}
        }
    return payload


def _validate(spec, source_texts: list[str], records, **extra):
    payload = {"records": records}
    payload.update(extra)
    return parse_and_validate_records(
        json.dumps(payload, ensure_ascii=False),
        spec,
        source_texts,
    )


def test_simple_record_is_grounded_by_source_quote_and_value():
    source = "Alice Example\nChief Executive Officer"
    result = _validate(
        _base_spec(),
        [source],
        [_record("Alice Example", "Chief Executive Officer")],
    )

    assert result.status == "complete"
    assert result.completeness.status is StructuredCompletenessStatus.COMPLETE
    assert len(result.records) == 1


def test_bullet_marker_is_harmless_for_field_grounding():
    source = "• Alice Example\nChief Executive Officer"
    result = _validate(
        _base_spec(),
        [source],
        [_record("Alice Example", "Chief Executive Officer", name_quote="• Alice Example")],
    )

    assert result.status == "complete"
    assert not result.errors


def test_unicode_whitespace_and_line_wrap_are_harmless():
    source = "Alice Example\nVice President of\u00a0Operations"
    result = _validate(
        _base_spec(),
        [source],
        [
            _record(
                "Alice Example",
                "Vice President of Operations",
                role_quote="Vice President of\nOperations",
            )
        ],
    )

    assert result.status == "complete"


def test_multiple_records_in_one_bounded_source_are_complete():
    source = "\n".join(
        [
            "* Alice Example",
            "CEO",
            "* Bob Example",
            "CFO",
            "* Carol Example",
            "CTO",
        ]
    )
    result = _validate(
        _base_spec(),
        [source],
        [
            _record("Alice Example", "CEO", name_quote="* Alice Example"),
            _record("Bob Example", "CFO", name_quote="* Bob Example"),
            _record("Carol Example", "CTO", name_quote="* Carol Example"),
        ],
    )

    assert result.status == "complete"
    assert result.completeness.expected_bounded_record_count == 3
    assert len(result.records) == 3


def test_same_source_records_keep_one_source_owner():
    source = "* Alice Example\nCEO\n* Bob Example\nCFO"
    result = _validate(
        _base_spec(),
        [source],
        [
            _record("Alice Example", "CEO", name_quote="* Alice Example"),
            _record("Bob Example", "CFO", name_quote="* Bob Example"),
        ],
    )

    assert result.status == "complete"
    assert {item.evidence["name"].source for item in result.records} == {1}


def test_multi_source_record_set_preserves_provenance_and_citations():
    sources = ["Alice Example\nCEO", "Bob Example\nCFO"]
    result = _validate(
        _base_spec(),
        sources,
        [_record("Alice Example", "CEO"), _record("Bob Example", "CFO", source=2)],
    )

    rendered = render_structured_records(result, _base_spec())
    assert result.status == "complete"
    assert rendered is not None
    assert "[1]" in rendered and "[2]" in rendered
    assert validate_rendered_records(rendered, sources, _base_spec())


def test_table_column_scope_selects_only_the_requested_column():
    source = (
        "[Table column 1]\nOrg A\n* Alice Example\nCEO\n[/Table column 1]\n"
        "[Table column 2]\nOrg B\n* Bob Example\nCFO\n"
        "* Carol Example\nCTO\n[/Table column 2]"
    )
    spec = _scoped_spec()
    result = _validate(
        spec,
        [source],
        [
            _record(
                "Bob Example",
                "CFO",
                name_quote="* Bob Example",
                semantic_quote="Org B",
            ),
            _record(
                "Carol Example",
                "CTO",
                name_quote="* Carol Example",
                semantic_quote="Org B",
            ),
        ],
    )

    assert result.status == "complete"
    assert {record.fields["name"] for record in result.records} == {
        "Bob Example",
        "Carol Example",
    }
    assert result.completeness.expected_bounded_record_count == 2


def test_exact_duplicate_record_is_deduplicated_before_completeness():
    source = "* Alice Example\nCEO\n* Alice Example\nCEO"
    result = _validate(
        _base_spec(),
        [source],
        [
            _record("Alice Example", "CEO", name_quote="* Alice Example"),
            _record("Alice Example", "CEO", name_quote="* Alice Example"),
        ],
    )

    assert result.status == "complete"
    assert len(result.records) == 1
    assert result.deduplicated_record_count == 1
    assert result.completeness.expected_bounded_record_count == 1


def test_partial_allowed_returns_only_grounded_records_and_marks_partial():
    source = "* Alice Example\nCEO\n* Bob Example\nCFO\n* Carol Example\nCTO"
    result = _validate(
        _base_spec(allow_partial=True),
        [source],
        [
            _record("Alice Example", "CEO", name_quote="* Alice Example"),
            _record("Bob Example", "Wrong Role", name_quote="* Bob Example", role_quote="CFO"),
        ],
    )

    assert result.status == "partial"
    assert len(result.records) == 1
    assert result.completeness.status is StructuredCompletenessStatus.PARTIAL_SUPPORTED
    assert "ungrounded_field:role" in result.errors


def test_semantic_scope_evidence_is_independently_required_and_grounded():
    source = "Org B\nAlice Example\nCEO"
    result = _validate(
        _scoped_spec(),
        [source],
        [_record("Alice Example", "CEO", semantic_quote="Org B")],
    )

    assert result.status == "complete"
    assert result.records[0].semantic_evidence["scope.organization"] is not None


def test_generic_thai_record_values_are_supported():
    source = "คุณกิตติ สมานใจ\nผู้จัดการฝ่ายปฏิบัติการ"
    result = _validate(
        _base_spec(),
        [source],
        [_record("คุณกิตติ สมานใจ", "ผู้จัดการฝ่ายปฏิบัติการ")],
    )

    assert result.status == "complete"


def test_rendering_adds_citations_after_json_validation():
    spec = _base_spec()
    source = "Alice Example\nCEO"
    result = _validate(spec, [source], [_record("Alice Example", "CEO")])
    rendered = render_structured_records(result, spec)

    assert rendered == "- Alice Example — CEO [1]"
    assert validate_rendered_records(rendered, [source], spec)


def test_wrong_source_id_fails_closed():
    source_texts = ["Alice Example\nCEO", "Bob Example\nCFO"]
    result = _validate(
        _base_spec(),
        source_texts,
        [_record("Bob Example", "CFO", source=1)],
    )

    assert result.status == "invalid"
    assert "ungrounded_field:name" in result.errors


def test_nonexistent_source_id_fails_closed():
    result = _validate(
        _base_spec(),
        ["Alice Example\nCEO"],
        [_record("Alice Example", "CEO", source=99)],
    )

    assert result.status == "invalid"
    assert "ungrounded_field:name" in result.errors


def test_wrong_field_value_is_not_rescued_by_a_grounded_quote():
    result = _validate(
        _base_spec(),
        ["Alice Example\nCEO"],
        [_record("Alice Example", "CFO", role_quote="CEO")],
    )

    assert result.status == "invalid"
    assert "ungrounded_field:role" in result.errors


def test_numeric_difference_is_not_normalized_away():
    result = _validate(
        _base_spec(),
        ["Alice Example\nversion 119"],
        [_record("Alice Example", "version 199", role_quote="version 119")],
    )

    assert result.status == "invalid"
    assert "ungrounded_field:role" in result.errors


def test_cross_row_pairing_is_rejected_without_a_proximity_guess():
    source = "Alice Example\nCEO\nBob Example\nCFO"
    result = _validate(
        _base_spec(),
        [source],
        [_record("Alice Example", "CFO")],
    )

    assert result.status == "invalid"
    assert "cross_column_or_row_pairing" in result.errors


def test_explicit_cross_row_pairing_is_rejected():
    source = "[Table row 1]\nAlice Example\n[/Table row 1]\n[Table row 2]\nCFO\n[/Table row 2]"
    result = _validate(_base_spec(), [source], [_record("Alice Example", "CFO")])

    assert result.status == "invalid"
    assert "cross_column_or_row_pairing" in result.errors


def test_cross_column_pairing_is_rejected():
    source = (
        "[Table column 1]\nAlice Example\n[/Table column 1]\n"
        "[Table column 2]\nCFO\n[/Table column 2]"
    )
    result = _validate(_base_spec(), [source], [_record("Alice Example", "CFO")])

    assert result.status == "invalid"
    assert "cross_column_or_row_pairing" in result.errors


def test_organization_scope_from_the_wrong_column_is_not_accepted():
    source = (
        "[Table column 1]\nOrg A\n* Alice Example\nCEO\n[/Table column 1]\n"
        "[Table column 2]\nOrg B\n[/Table column 2]"
    )
    result = _validate(
        _scoped_spec(),
        [source],
        [_record("Alice Example", "CEO", semantic_quote="Org B")],
    )

    assert result.status == "invalid"
    assert "cross_column_or_row_pairing" in result.errors


def test_unsupported_organization_scope_stays_partial_not_full_match():
    result = _validate(
        _scoped_spec(),
        ["Org A\nAlice Example\nCEO"],
        [_record("Alice Example", "CEO", semantic_quote="Org A")],
    )

    assert result.status == "partial"
    assert any(issue.constraint_id == "scope.organization" for issue in result.unsupported_constraints)


def test_missing_required_field_is_never_fabricated():
    spec = _base_spec(allow_partial=True)
    result = _validate(spec, ["Alice Example"], [_record("Alice Example", None)])
    rendered = render_structured_records(result, spec)

    assert result.status == "partial"
    assert result.records[0].fields["role"] is None
    assert rendered is not None
    assert "CEO" not in rendered


def test_hallucinated_record_is_rejected():
    result = _validate(
        _base_spec(),
        ["The document contains no matching people."],
        [_record("Alice Example", "CEO")],
    )

    assert result.status == "invalid"
    assert not result.records


def test_one_of_many_is_not_classified_complete():
    source = "* Alice Example\nCEO\n* Bob Example\nCFO\n* Carol Example\nCTO\n* Dan Example\nCOO"
    result = _validate(
        _base_spec(allow_partial=True),
        [source],
        [_record("Alice Example", "CEO", name_quote="* Alice Example")],
    )

    assert result.status == "partial"
    assert result.completeness.status is StructuredCompletenessStatus.PARTIAL_SUPPORTED
    assert result.completeness.expected_bounded_record_count == 4


def test_similar_names_are_not_deduplicated():
    source = "* Sam K.\nCEO\n* Sam L.\nCEO"
    result = _validate(
        _base_spec(),
        [source],
        [
            _record("Sam K.", "CEO", name_quote="* Sam K."),
            _record("Sam L.", "CEO", name_quote="* Sam L."),
        ],
    )

    assert len(result.records) == 2
    assert result.deduplicated_record_count == 0


def test_same_name_with_different_roles_is_not_deduplicated():
    source = "* Sam K.\nCEO\n* Sam K.\nCFO"
    result = _validate(
        _base_spec(),
        [source],
        [
            _record("Sam K.", "CEO", name_quote="* Sam K."),
            _record("Sam K.", "CFO", name_quote="* Sam K."),
        ],
    )

    assert len(result.records) == 2
    assert result.deduplicated_record_count == 0


def test_unsafe_prefix_normalization_is_rejected():
    result = _validate(
        _base_spec(),
        ["คุณกิตติ สมานใจ\nรองประธาน"],
        [_record("คุณกิตติ สมานใจ", "ประธาน", role_quote="รองประธาน")],
    )

    assert result.status == "invalid"
    assert "ungrounded_field:role" in result.errors


def test_negation_is_not_erased_by_text_normalization():
    result = _validate(
        _base_spec(),
        ["Alice Example\nไม่อนุมัติ"],
        [_record("Alice Example", "อนุมัติ", role_quote="ไม่อนุมัติ")],
    )

    assert result.status == "invalid"
    assert "ungrounded_field:role" in result.errors


def test_missing_generic_evidence_quote_fails_closed():
    result = _validate(
        _base_spec(),
        ["Alice Example\nCEO"],
        [
            {
                "fields": {"name": "Alice Example", "role": "CEO"},
                "evidence": {
                    "name": {"source": 1},
                    "role": {"source": 1, "quote": "CEO"},
                },
            }
        ],
    )

    assert result.status == "invalid"
    assert "missing_evidence:name" in result.errors


def test_malformed_json_fails_closed():
    result = parse_and_validate_records("{not-json", _base_spec(), ["Alice Example\nCEO"])

    assert result.status == "invalid"
    assert result.errors == ("invalid_json",)


def test_empty_record_set_with_answerable_evidence_is_not_successful():
    spec = _base_spec()
    result = _validate(spec, ["* Alice Example\nCEO"], [])

    assert result.status == "not_found"
    assert result.completeness.status is StructuredCompletenessStatus.INCOMPLETE_UNSAFE
    assert render_structured_records(result, spec) is None


def test_completeness_complete_when_all_five_bounded_records_are_returned():
    source = "\n".join(
        line
        for name, role in (
            ("Alice Example", "CEO"),
            ("Bob Example", "CFO"),
            ("Carol Example", "CTO"),
            ("Dan Example", "COO"),
            ("Eve Example", "CPO"),
        )
        for line in (f"* {name}", role)
    )
    records = [
        _record(name, role, name_quote=f"* {name}")
        for name, role in (
            ("Alice Example", "CEO"),
            ("Bob Example", "CFO"),
            ("Carol Example", "CTO"),
            ("Dan Example", "COO"),
            ("Eve Example", "CPO"),
        )
    ]
    result = _validate(_base_spec(), [source], records)

    assert result.completeness.status is StructuredCompletenessStatus.COMPLETE
    assert result.completeness.expected_bounded_record_count == 5


def test_completeness_partial_when_three_of_five_are_returned():
    source = "\n".join(
        line
        for name, role in (
            ("Alice Example", "CEO"),
            ("Bob Example", "CFO"),
            ("Carol Example", "CTO"),
            ("Dan Example", "COO"),
            ("Eve Example", "CPO"),
        )
        for line in (f"* {name}", role)
    )
    result = _validate(
        _base_spec(allow_partial=True),
        [source],
        [
            _record("Alice Example", "CEO", name_quote="* Alice Example"),
            _record("Bob Example", "CFO", name_quote="* Bob Example"),
            _record("Carol Example", "CTO", name_quote="* Carol Example"),
        ],
    )

    assert result.status == "partial"
    assert result.completeness.status is StructuredCompletenessStatus.PARTIAL_SUPPORTED
    assert result.completeness.expected_bounded_record_count == 5


def test_partial_completeness_does_not_claim_grounded_fields_are_missing():
    source = "[Table column 2]\nOrg B\n* Alice Example\nCEO\n* Bob Example\nCFO\n[/Table column 2]"
    result = _validate(
        _scoped_spec(allow_partial=True),
        [source],
        [_record("Alice Example", "CEO", name_quote="* Alice Example", semantic_quote="Org B")],
    )

    assert result.status == "partial"
    assert result.missing_fields == ()
    rendered = render_structured_records(result, _scoped_spec())

    assert rendered is not None
    assert "แสดงเฉพาะรายการที่มีหลักฐานรองรับ" in rendered
    assert "เอกสารไม่ระบุหลักฐานสำหรับ" not in rendered


def test_completeness_unknown_for_ambiguous_unmarked_scope():
    source = "Alice Example\nCEO\nBob Example\nCFO\nCarol Example\nCTO"
    result = _validate(_base_spec(), [source], [_record("Alice Example", "CEO")])

    assert result.status == "partial"
    assert result.completeness.status is StructuredCompletenessStatus.UNKNOWN
    assert result.completeness.expected_bounded_record_count is None


def test_max_records_can_cap_a_complete_bounded_result():
    pairs = [(f"Person {index}", f"Role {index}") for index in range(1, 11)]
    source = "\n".join(line for name, role in pairs for line in (f"* {name}", role))
    spec = replace(_base_spec(), max_records=3)
    result = _validate(
        spec,
        [source],
        [_record(name, role, name_quote=f"* {name}") for name, role in pairs[:3]],
    )

    assert result.status == "complete"
    assert result.completeness.status is StructuredCompletenessStatus.COMPLETE
    assert result.completeness.max_records_applied is True
    assert result.completeness.partial_reason == "truncated_by_limit"
    assert result.completeness.expected_bounded_record_count == 10


def test_duplicate_source_units_do_not_inflate_expected_completeness():
    source = "* Alice Example\nCEO\n* Alice Example\nCEO"
    result = _validate(
        _base_spec(),
        [source],
        [_record("Alice Example", "CEO", name_quote="* Alice Example")],
    )

    assert result.completeness.status is StructuredCompletenessStatus.COMPLETE
    assert result.completeness.expected_bounded_record_count == 1


def test_phase_three_scope_extractor_discards_deictic_placeholder():
    query = "ในส่วนนี้ มีบุคคลใดบ้าง และแต่ละคนมีตำแหน่งอะไร"
    spec = build_answer_spec(query, classify_query(query))

    assert spec.scope == {}


def test_phase_three_scope_extractor_keeps_explicit_organization_before_deictic_phrase():
    query = "มหาวิทยาลัยตัวอย่าง มีบุคคลใดอยู่ในส่วนนี้ แต่ละคนดำรงตำแหน่งใด"
    spec = build_answer_spec(query, classify_query(query))

    assert spec.scope == {"organization": "มหาวิทยาลัยตัวอย่าง"}
