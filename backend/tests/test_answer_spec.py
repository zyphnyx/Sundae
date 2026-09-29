"""Cross-domain, evidence-first tests for the generic record pipeline."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from app.services.answer_spec import (
    AnswerShape,
    AnswerSpecification,
    RequestedField,
    build_answer_spec,
    parse_and_validate_records,
    render_structured_records,
    validate_rendered_records,
)
from app.services.citation_utils import build_extractive_fallback_answer, validate_citation_coverage
from app.services.citation_utils import finalize_grounded_answer_detailed
from app.services.llm_generator import _focus_record_contexts
from app.utils.query_intent import AnswerContract, QueryIntent
from app.utils.query_intent import classify_query


def _spec(query: str):
    classification = classify_query(query)
    return build_answer_spec(query, classification)


def test_author_count_is_derived_only_from_the_cited_complete_byline() -> None:
    title = "การประยุกต์ใช้โมเดลภาษาขนาดใหญ่ในระบบบริการภาครัฐ"
    printed_title = title.replace("ใหญ่ใน", "ใหญ่(LLM)ใน")
    byline = "กิตติพงศ์ ศรีนวัตกรรม1,พิมพ์ชนก วัฒนดิจิทัล1และ ธนกฤต อนันต์ระบบ2"
    source = f"{printed_title}\n{byline}"
    spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORD,
        operation="extract",
        cardinality="one",
        requested_fields=(
            RequestedField("จำนวนผู้เขียน", "จำนวนผู้เขียน", True),
            RequestedField("ชื่อผู้เขียน", "ชื่อผู้เขียน", True),
        ),
        scope={"subject": f"บทความวิชาการเรื่อง{title}"},
    )
    record = {
        "fields": {
            "จำนวนผู้เขียน": "3",
            "ชื่อผู้เขียน": "กิตติพงศ์ ศรีนวัตกรรม, พิมพ์ชนก วัฒนดิจิทัล, ธนกฤต อนันต์ระบบ",
        },
        "evidence": {
            field: {"source": 1, "quote": byline}
            for field in ("จำนวนผู้เขียน", "ชื่อผู้เขียน")
        },
        "semantic_evidence": {
            "scope.subject": {"source": 1, "quote": printed_title}
        },
    }
    accepted = parse_and_validate_records(
        json.dumps({"records": [record]}, ensure_ascii=False), spec, [source]
    )
    assert accepted.status == "complete"
    assert "จำนวนผู้เขียน: 3 คน" in render_structured_records(accepted, spec)

    wrong_count = json.loads(json.dumps(record, ensure_ascii=False))
    wrong_count["fields"]["จำนวนผู้เขียน"] = "4"
    rejected = parse_and_validate_records(
        json.dumps({"records": [wrong_count]}, ensure_ascii=False), spec, [source]
    )
    assert "ungrounded_field:จำนวนผู้เขียน" in rejected.errors

    wrong_title = source.replace(printed_title, "บทความอื่น")
    rejected_scope = parse_and_validate_records(
        json.dumps({"records": [record]}, ensure_ascii=False), spec, [wrong_title]
    )
    assert rejected_scope.status != "complete"


def test_announcement_date_and_signer_share_only_adjacent_legal_block():
    issuer = "สถาบันส่งเสริมเทคโนโลยีปัญญาประดิษฐ์แห่งชาติ"
    date = "ประกาศ ณ วันที่ ๑ ตุลาคม พ.ศ.๒๕68"
    signature = f"(ศาสตราจารย์ดร.ตัวอย่าง ปัญญาประดิษฐ์) ประธานกรรมการ {issuer}"
    source = f"บทเฉพาะกาล\n{date}\n\nบทเฉพาะกาล\n{signature}"
    spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORD,
        requested_fields=(
            RequestedField(key="ผู้ลงนาม", description="ผู้ลงนามประกาศ"),
            RequestedField(key="วันที่ประกาศ", description="วันที่ประกาศข้อบังคับ"),
        ),
        scope={"subject": issuer},
        unsupported_qualifier_policy="refusal",
    )
    payload = json.dumps({
        "records": [{
            "fields": {
                "ผู้ลงนาม": "ศาสตราจารย์ดร.ตัวอย่าง ปัญญาประดิษฐ์",
                "วันที่ประกาศ": "๑ ตุลาคม พ.ศ.๒๕68",
            },
            "evidence": {
                "ผู้ลงนาม": {"source": 1, "quote": signature},
                "วันที่ประกาศ": {"source": 1, "quote": date},
            },
            "semantic_evidence": {
                "scope.subject": {"source": 1, "quote": issuer},
            },
        }],
        "unpaired_values": [],
    }, ensure_ascii=False)
    assert parse_and_validate_records(payload, spec, [source]).status == "complete"
    interrupted = source.replace("\n\nบทเฉพาะกาล\n", "\nข้อ ๑๖ เริ่มเรื่องใหม่\n")
    invalid = parse_and_validate_records(payload, spec, [interrupted])
    assert "cross_column_or_row_pairing" in invalid.errors


@pytest.mark.parametrize(
    "query",
    [
        "ข้อ 31 เขียนว่าอย่างไร",
        "ข้อ 31 เขียนว่ายังไงบ้าง",
        "ข้อ 31 ระบุว่าอย่างไร",
        "ข้อ 31 กล่าวว่ายังไง",
    ],
)
def test_literal_structural_wording_is_planned_as_extract(query: str) -> None:
    assert _spec(query).operation == "extract"


def test_scalar_property_question_is_not_promoted_to_record_by_entity_words() -> None:
    spec = _spec("กรรมการของบริษัทต้องมีสัญชาติอะไร")

    assert spec.answer_shape is AnswerShape.SCALAR
    assert spec.operation == "extract"


def _records_payload(spec, values: dict[str, str], source: int = 1) -> str:
    fields = {field.key: values.get(field.key) for field in spec.requested_fields}
    evidence = {
        key: {"source": source, "quote": value}
        for key, value in fields.items()
        if value
    }
    return json.dumps(
        {"records": [{"fields": fields, "evidence": evidence}]},
        ensure_ascii=False,
    )


def _semantic_record_payload(
    spec,
    *,
    name: str,
    source: int,
    source_text: str,
    semantic_quotes: dict[str, str] | None = None,
) -> str:
    payload = {
        "records": [
            {
                "fields": {"name": name},
                "evidence": {"name": {"source": source, "quote": name}},
                "semantic_evidence": {
                    key: {"source": source, "quote": quote}
                    for key, quote in (semantic_quotes or {}).items()
                },
            }
        ]
    }
    # Keep the source argument visible at call sites: semantic quotes must be
    # source-owned; the validator receives it separately below.
    assert source_text
    return json.dumps(payload, ensure_ascii=False)


def test_person_paraphrases_share_one_shape_and_field_contract():
    queries = [
        "ส.อ.ท. มีบุคคลใดบ้าง แต่ละคนดำรงตำแหน่งอะไร",
        "ขอรายชื่อผู้แทน ส.อ.ท. พร้อมตำแหน่ง",
        "ใครอยู่ฝั่ง ส.อ.ท. และมีหน้าที่อะไร",
        "ช่วยสรุปชื่อกับบทบาทของบุคคลจาก ส.อ.ท.",
        "รายชื่อคนของ ส.อ.ท. แต่ละคนดำรงตำแหน่งอะไร",
    ]

    specs = [_spec(query) for query in queries]

    assert all(spec.is_records for spec in specs), [
        (spec.answer_shape.value, tuple(field.key for field in spec.requested_fields), spec.planner_reason)
        for spec in specs
    ]
    assert {spec.answer_shape for spec in specs} <= {
        AnswerShape.RECORD,
        AnswerShape.RECORDS,
    }
    assert {tuple(field.key for field in spec.requested_fields) for spec in specs} == {
        ("name", "role")
    }


@pytest.mark.parametrize(
    ("query", "expected_fields"),
    [
        ("สินค้าทุกรายการมีราคาเท่าไร", {"product", "price"}),
        ("แต่ละวิชาเรียนวัน เวลา และห้องใด", {"course", "day", "time", "room"}),
        (
            "โครงการแต่ละโครงการมีผู้รับผิดชอบและงบประมาณเท่าไร",
            {"project", "owner", "budget"},
        ),
        ("กิจกรรมแต่ละรายการจัดวันที่และสถานที่ใด", {"event", "date", "location"}),
        ("เอกสารนี้ระบุบริษัทใดบ้างพร้อมเลขทะเบียน", {"company", "registration_number"}),
    ],
)
def test_cross_domain_questions_use_the_same_record_pipeline(query, expected_fields):
    spec = _spec(query)

    assert spec.is_records
    assert {field.key for field in spec.requested_fields} == expected_fields
    assert spec.record_type is not None


@pytest.mark.parametrize("source_mode", ["native", "scanned", "image", "plain_text"])
def test_complete_records_validate_across_document_modalities(source_mode):
    spec = _spec("ขอรายชื่อบุคคลพร้อมตำแหน่ง")
    source = (
        "[native text] "
        if source_mode == "native"
        else "[OCR text] "
        if source_mode == "scanned"
        else "[image OCR text] "
        if source_mode == "image"
        else ""
    ) + "ดร.สมชาย ใจดี\nอธิการบดี"

    validation = parse_and_validate_records(
        _records_payload(
            spec,
            {"name": "ดร.สมชาย ใจดี", "role": "อธิการบดี"},
        ),
        spec,
        [source],
    )

    assert validation.status == "complete"
    rendered = render_structured_records(validation, spec)
    assert rendered is not None
    assert "ดร.สมชาย ใจดี" in rendered
    assert "อธิการบดี" in rendered
    assert "[1]" in rendered


def test_missing_requested_field_is_partial_and_never_invented():
    # The locked contract is strict by default; this legacy test explicitly
    # exercises the opt-in partial-answer behavior.
    spec = replace(_spec("ขอรายชื่อบุคคลพร้อมตำแหน่ง"), allow_partial=True)
    source = "ดร.สมชาย ใจดี"

    validation = parse_and_validate_records(
        _records_payload(spec, {"name": "ดร.สมชาย ใจดี", "role": ""}),
        spec,
        [source],
    )

    assert validation.status == "partial"
    assert validation.records[0].fields["name"] == "ดร.สมชาย ใจดี"
    assert validation.records[0].fields["role"] is None
    assert validation.missing_fields
    rendered = render_structured_records(validation, spec)
    assert rendered is not None
    assert "partial" in rendered
    assert "ดร.สมชาย ใจดี" in rendered
    assert validate_rendered_records(rendered, [source], spec), repr(rendered)
    assert validate_citation_coverage(rendered, 1), repr(rendered)
    finalized = finalize_grounded_answer_detailed(
        rendered,
        [source],
        query_text="ขอรายชื่อบุคคลพร้อมตำแหน่ง",
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
        answer_spec=spec,
    )
    assert finalized.answer is not None
    assert "partial" in finalized.answer


def test_unpaired_field_is_retained_without_cross_record_guessing():
    spec = replace(_spec("ขอรายชื่อบุคคลพร้อมตำแหน่ง"), allow_partial=True)
    source = "ดร.สมชาย ใจดี\nอธิการบดี"
    payload = {
        "records": [
            {
                "fields": {"name": "ดร.สมชาย ใจดี", "role": None},
                "evidence": {
                    "name": {"source": 1, "quote": "ดร.สมชาย ใจดี"},
                },
            }
        ],
        "unpaired_values": [
            {"field": "role", "value": "อธิการบดี", "source": 1}
        ],
    }

    validation = parse_and_validate_records(
        json.dumps(payload, ensure_ascii=False),
        spec,
        [source],
    )

    assert validation.status == "partial"
    assert len(validation.unpaired_values) == 1
    assert validation.records[0].fields["role"] is None
    rendered = render_structured_records(validation, spec)
    assert rendered is not None
    assert "อธิการบดี" in rendered


def test_cross_column_values_are_not_paired_into_one_record():
    spec = _spec("ขอรายชื่อบุคคลพร้อมตำแหน่ง")
    source = (
        "[Table column 1]\nดร.สมชาย ใจดี\n[/Table column 1]\n\n"
        "[Table column 2]\nอธิการบดี\n[/Table column 2]"
    )

    validation = parse_and_validate_records(
        _records_payload(
            spec,
            {"name": "ดร.สมชาย ใจดี", "role": "อธิการบดี"},
        ),
        spec,
        [source],
    )

    assert validation.status == "invalid"
    assert "cross_column_or_row_pairing" in validation.errors
    assert render_structured_records(validation, spec) is None


def test_explicit_row_markers_are_not_cross_paired():
    spec = _spec("ขอรายชื่อบุคคลพร้อมตำแหน่ง")
    source = (
        "[Table row 1]\nดร.สมชาย ใจดี\n[/Table row 1]\n"
        "[Table row 2]\nอธิการบดี\n[/Table row 2]"
    )

    validation = parse_and_validate_records(
        _records_payload(
            spec,
            {"name": "ดร.สมชาย ใจดี", "role": "อธิการบดี"},
        ),
        spec,
        [source],
    )

    assert validation.status == "invalid"
    assert "cross_column_or_row_pairing" in validation.errors


def test_no_evidence_is_not_rendered_as_a_record():
    spec = _spec("ขอรายชื่อบุคคลพร้อมตำแหน่ง")
    validation = parse_and_validate_records(
        json.dumps({"records": []}),
        spec,
        ["เอกสารไม่มีข้อมูลที่ตรงคำถาม"],
    )

    assert validation.status == "not_found"
    assert render_structured_records(validation, spec) is None


def test_grounded_but_irrelevant_fallback_is_rejected_for_records():
    query = "ขอรายชื่อบุคคลพร้อมตำแหน่ง"
    source = "วันที่ประชุมคือ 8 กันยายน 2568\nดร.สมชาย ใจดี"

    assert build_extractive_fallback_answer(query, [source]) is None


def test_unknown_requested_field_gets_a_dynamic_spec_key():
    spec = _spec("แต่ละรายการมีรหัสภายในอะไร")

    assert spec.is_records
    dynamic = [field for field in spec.requested_fields if field.key.startswith("field_")]
    assert len(dynamic) == 1, [(field.key, field.description) for field in spec.requested_fields]
    assert dynamic[0].required is True
    assert "รหัสภายใน" in dynamic[0].description


def test_generic_answer_path_contains_no_fixture_specific_answer_mapping():
    root = Path(__file__).parents[1] / "app"
    production_files = [
        root / "services" / "answer_spec.py",
        root / "services" / "llm_generator.py",
        root / "services" / "citation_utils.py",
        root / "services" / "query_orchestrator.py",
    ]
    forbidden_literals = {
        "organization-page",
        "expected_answer",
        "มหาวิทยาลัยธรรมศาสตร์",
        "ส.อ.ท.",
    }

    for path in production_files:
        source = path.read_text(encoding="utf-8")
        assert not (forbidden_literals & {literal for literal in forbidden_literals if literal in source}), path


def test_semantic_planner_preserves_scope_qualifier_and_relation():
    spec = _spec("อาจารย์จากธรรมศาสตร์ที่มาทำงานได้บ้าง ชื่ออะไรบ้าง")

    assert spec.scope == {"organization": "ธรรมศาสตร์"}
    assert [(item.key, item.value) for item in spec.qualifiers] == [
        ("role_type", "อาจารย์")
    ]
    assert [(item.key, item.value) for item in spec.relations] == [
        ("participation", "มาทำงาน")
    ]
    assert tuple(field.key for field in spec.requested_fields) == ("name",)


def test_exact_semantic_evidence_renders_single_field_without_internal_label():
    query = "อาจารย์จากธรรมศาสตร์ที่มาทำงานได้บ้าง ชื่ออะไรบ้าง"
    spec = _spec(query)
    source = "มหาวิทยาลัยธรรมศาสตร์\nอาจารย์\nมาทำงาน\nAlice"
    raw = _semantic_record_payload(
        spec,
        name="Alice",
        source=1,
        source_text=source,
        semantic_quotes={
            "scope.organization": "มหาวิทยาลัยธรรมศาสตร์",
            "qualifier.role_type": "อาจารย์",
            "relation.participation": "มาทำงาน",
        },
    )

    validation = parse_and_validate_records(raw, spec, [source])
    rendered = render_structured_records(validation, spec)

    assert validation.status == "complete"
    assert rendered == "- Alice [1]"
    assert "ชื่อหรือรายการ" not in rendered
    assert validate_rendered_records(rendered, [source], spec)


@pytest.mark.parametrize(
    ("query", "source", "semantic_quotes", "requested", "observed"),
    [
        (
            "อาจารย์จากมหาวิทยาลัยตัวอย่างมีใครบ้าง",
            "มหาวิทยาลัยตัวอย่าง\nผู้บริหาร\nAlice",
            {
                "scope.organization": "มหาวิทยาลัยตัวอย่าง",
                "qualifier.role_type": "ผู้บริหาร",
            },
            "อาจารย์",
            "ผู้บริหาร",
        ),
        (
            "พนักงานที่เข้าร่วมมีใครบ้าง",
            "บริษัทตัวอย่าง\nผู้เข้าร่วม\nAlice",
            {
                "qualifier.role_type": "ผู้เข้าร่วม",
                "relation.participation": "เข้าร่วม",
            },
            "พนักงาน",
            "ผู้เข้าร่วม",
        ),
    ],
)
def test_near_semantic_terms_are_qualified_partial_not_silently_broadened(
    query,
    source,
    semantic_quotes,
    requested,
    observed,
):
    spec = _spec(query)
    raw = _semantic_record_payload(
        spec,
        name="Alice",
        source=1,
        source_text=source,
        semantic_quotes=semantic_quotes,
    )

    validation = parse_and_validate_records(raw, spec, [source])
    rendered = render_structured_records(validation, spec)

    assert validation.status == "partial"
    assert any(
        issue.requested == requested and issue.observed == observed
        for issue in validation.unsupported_constraints
    )
    assert rendered is not None
    assert "partial" in rendered
    assert requested in rendered and observed in rendered
    finalized = finalize_grounded_answer_detailed(
        rendered,
        [source],
        query_text=query,
        query_intent=QueryIntent.FACT_QA,
        answer_contract=AnswerContract.DIRECT,
        answer_spec=spec,
    )
    assert finalized.answer == rendered


def test_company_mentioned_but_approval_relation_missing_is_not_answered():
    query = "บริษัทใดเป็นผู้อนุมัติ"
    spec = replace(_spec(query), allow_partial=True)
    source = "บริษัท Alpha ถูกกล่าวถึงในเอกสาร"
    raw = json.dumps(
        {
            "records": [
                {
                    "fields": {"company": "บริษัท Alpha"},
                    "evidence": {
                        "company": {"source": 1, "quote": "บริษัท Alpha"}
                    },
                    "semantic_evidence": {},
                }
            ]
        },
        ensure_ascii=False,
    )

    validation = parse_and_validate_records(raw, spec, [source])

    assert validation.status == "partial"
    assert any(
        issue.kind == "relation"
        and issue.key == "approval"
        and issue.reason == "missing_semantic_evidence"
        for issue in validation.unsupported_constraints
    )
    assert render_structured_records(validation, spec) is not None


def test_person_from_wrong_organization_is_not_treated_as_in_scope():
    query = "อาจารย์จากมหาวิทยาลัยธรรมศาสตร์มีใครบ้าง"
    spec = _spec(query)
    source = (
        "มหาวิทยาลัยเกษตรศาสตร์\nอาจารย์\nAlice\n"
        "มหาวิทยาลัยธรรมศาสตร์\nอาจารย์\nBob"
    )
    raw = _semantic_record_payload(
        spec,
        name="Alice",
        source=1,
        source_text=source,
        semantic_quotes={
            "scope.organization": "มหาวิทยาลัยเกษตรศาสตร์",
            "qualifier.role_type": "อาจารย์",
        },
    )

    validation = parse_and_validate_records(raw, spec, [source])

    assert validation.status == "partial"
    assert any(
        issue.kind == "scope"
        and issue.key == "organization"
        and issue.observed == "มหาวิทยาลัยเกษตรศาสตร์"
        for issue in validation.unsupported_constraints
    )


def test_name_evidence_without_relation_evidence_stays_partial():
    query = "อาจารย์จากธรรมศาสตร์ที่มาทำงานได้บ้าง ชื่ออะไรบ้าง"
    spec = _spec(query)
    source = "มหาวิทยาลัยธรรมศาสตร์\nอาจารย์\nAlice"
    raw = _semantic_record_payload(
        spec,
        name="Alice",
        source=1,
        source_text=source,
        semantic_quotes={
            "scope.organization": "มหาวิทยาลัยธรรมศาสตร์",
            "qualifier.role_type": "อาจารย์",
        },
    )

    validation = parse_and_validate_records(raw, spec, [source])

    assert validation.status == "partial"
    assert any(
        issue.constraint_id == "relation.participation"
        and issue.reason == "missing_semantic_evidence"
        for issue in validation.unsupported_constraints
    )


def test_unsupported_semantic_policy_can_refuse_or_request_clarification():
    query = "อาจารย์จากธรรมศาสตร์มีใครบ้าง"
    base_spec = _spec(query)
    source = "มหาวิทยาลัยธรรมศาสตร์\nผู้บริหาร\nAlice"
    raw = _semantic_record_payload(
        base_spec,
        name="Alice",
        source=1,
        source_text=source,
        semantic_quotes={
            "scope.organization": "มหาวิทยาลัยธรรมศาสตร์",
            "qualifier.role_type": "ผู้บริหาร",
        },
    )

    refusal = parse_and_validate_records(
        raw,
        replace(base_spec, unsupported_qualifier_policy="refusal"),
        [source],
    )
    clarify = parse_and_validate_records(
        raw,
        replace(base_spec, unsupported_qualifier_policy="clarify"),
        [source],
    )

    assert refusal.status == "invalid"
    assert render_structured_records(refusal, replace(base_spec, unsupported_qualifier_policy="refusal")) is None
    assert clarify.status == "clarify"
    assert render_structured_records(clarify, replace(base_spec, unsupported_qualifier_policy="clarify")) is None


def test_record_context_focus_retains_scope_column_for_semantic_evidence():
    query = "อาจารย์จากธรรมศาสตร์มีใครบ้าง"
    spec = _spec(query)
    source = (
        "[Table column 1]\nScope\nมหาวิทยาลัยธรรมศาสตร์\n[/Table column 1]\n\n"
        "[Table column 2]\nอาจารย์\nAlice\n[/Table column 2]"
    )

    focused = _focus_record_contexts(query, [source], spec)

    assert len(focused) == 1
    assert "มหาวิทยาลัยธรรมศาสตร์" in focused[0]
    assert "Alice" in focused[0]


@pytest.mark.parametrize(
    "query",
    [
        "Which staff record has quota 81 and what is its status?",
        "แจกแจง Record ID ของบุคลากรที่มีสถานะ Active",
    ],
)
def test_record_subject_descriptors_do_not_become_dynamic_fields(query: str):
    spec = _spec(query)

    assert spec.is_records
    assert {field.key for field in spec.requested_fields} >= {"item"}
    assert not any(field.key.startswith("field_") for field in spec.requested_fields)


def test_policy_question_with_record_as_subject_is_not_promoted_to_records():
    spec = _spec(
        "For a record created in 2026, identify the effective archive policy "
        "revision and its retention period rather than the obsolete revision."
    )

    assert not spec.is_records


def test_single_cardinality_rejects_multiple_source_owned_records():
    spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORD,
        operation="extract",
        cardinality="one",
        requested_fields=(
            RequestedField("name", "name", required=True),
            RequestedField("role", "role", required=True),
        ),
        allow_partial=False,
    )
    raw = json.dumps(
        {
            "records": [
                {
                    "fields": {"name": "Ada", "role": "Analyst"},
                    "evidence": {
                        "name": {"source": 1, "quote": "Ada"},
                        "role": {"source": 1, "quote": "Analyst"},
                    },
                },
                {
                    "fields": {"name": "Bea", "role": "Designer"},
                    "evidence": {
                        "name": {"source": 1, "quote": "Bea"},
                        "role": {"source": 1, "quote": "Designer"},
                    },
                },
            ]
        }
    )
    validation = parse_and_validate_records(
        raw,
        spec,
        ["Ada\nAnalyst\nBea\nDesigner"],
    )

    assert validation.status == "invalid"
    assert validation.completeness.partial_reason == (
        "multiple_records_for_single_cardinality"
    )
    assert render_structured_records(validation, spec) is None


@pytest.mark.parametrize(
    ("query", "expected_operation", "expected_shape"),
    [
        ("สรุปหมวดที่ 2", "summarize", AnswerShape.SUMMARY),
        ("อธิบายข้อ 6", "explain", AnswerShape.SCALAR),
        ("เปรียบเทียบข้อ 6 กับข้อ 7", "compare", AnswerShape.COMPARISON),
        ("แสดงข้อ 6", "extract", AnswerShape.SCALAR),
    ],
)
def test_answer_operation_is_independent_from_structural_locator(
    query,
    expected_operation,
    expected_shape,
):
    spec = _spec(query)

    assert spec.operation == expected_operation
    assert spec.answer_shape is expected_shape
