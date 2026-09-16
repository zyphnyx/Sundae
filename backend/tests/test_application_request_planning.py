"""Planning contracts for natural-language application questions."""

import pytest

from app.services.answer_spec import AnswerShape
from app.services.llm_generator import build_clarification_response
from app.services.query_orchestrator import build_query_plan
from app.utils.query_intent import AnswerContract, QueryIntent


@pytest.mark.parametrize(
    "query",
    [
        "ถ้าต้องการสมัครต้องมีอะไรบ้าง",
        "สมัครต้องเตรียมอะไรบ้างครับ",
        "What do I need to apply?",
        "What do we need to apply as a supplier?",
    ],
)
def test_broad_application_request_requires_category_clarification(query):
    plan = build_query_plan(query)

    assert plan.answer_contract is AnswerContract.CLARIFY
    assert plan.effective_intent is QueryIntent.FACT_QA
    assert plan.evidence_slot_plan.required_slots == ()
    assert build_clarification_response(plan.standalone_query) == (
        "ต้องการทราบคุณสมบัติผู้สมัคร เอกสารที่ต้องเตรียม "
        "หรือขั้นตอนการสมัครครับ?"
    )


@pytest.mark.parametrize(
    "query,category,property_name",
    [
        ("สมัครต้องใช้เอกสารอะไรบ้าง", "documents", "name"),
        ("แสดงรายการเอกสารทั้งหมดที่ต้องใช้สมัคร", "documents", "name"),
        ("ผู้สมัครต้องมีคุณสมบัติอะไรบ้าง", "eligibility", "name"),
        ("ขั้นตอนสมัครมีอะไรบ้าง", "procedure", "step"),
        ("Which documents are required to apply?", "documents", "name"),
        ("What qualifications are required to apply?", "eligibility", "name"),
        ("What are the steps to apply?", "procedure", "step"),
    ],
)
def test_specific_application_category_owns_one_collection_spec(
    query, category, property_name
):
    plan = build_query_plan(query)

    assert plan.answer_contract is AnswerContract.DIRECT
    assert plan.answer_spec.answer_shape is AnswerShape.RECORDS
    assert plan.answer_spec.cardinality == "many"
    assert plan.answer_spec.scope["application_category"] == category
    assert plan.answer_spec.scope["application_request"] == plan.standalone_query
    assert plan.evidence_slot_plan.decomposition_reason == "record_fields"
    assert len(plan.evidence_slot_plan.required_slots) == 1
    slot = plan.evidence_slot_plan.required_slots[0]
    assert slot.property == property_name
    assert slot.expected_cardinality == "many"
    assert any(
        constraint.kind == "scope.application_category"
        and constraint.value == category
        for constraint in slot.source_constraints
    )


@pytest.mark.parametrize(
    "query",
    [
        "ใช้เอกสารกี่ฉบับ",
        "How many documents are required to apply?",
    ],
)
def test_application_document_count_remains_scalar(query):
    plan = build_query_plan(query)

    assert plan.answer_contract is AnswerContract.DIRECT
    assert plan.answer_spec.answer_shape is AnswerShape.SCALAR
    assert plan.answer_spec.cardinality == "one"


@pytest.mark.parametrize(
    "reply,expected_query,category",
    [
        ("เอกสารครับ", "สมัครต้องใช้เอกสารอะไรบ้าง", "documents"),
        ("คุณสมบัติ", "ผู้สมัครต้องมีคุณสมบัติอะไรบ้าง", "eligibility"),
        ("ขั้นตอนการสมัคร", "ขั้นตอนการสมัครมีอะไรบ้าง", "procedure"),
        ("documents", "Which documents are required to apply?", "documents"),
    ],
)
def test_category_reply_resolves_only_an_ambiguous_application_request(
    reply, expected_query, category
):
    plan = build_query_plan(
        reply,
        previous_query="ถ้าต้องการสมัครต้องมีอะไรบ้าง",
    )

    assert plan.intent is QueryIntent.FOLLOW_UP
    assert plan.history_used is True
    assert plan.standalone_query == expected_query
    assert plan.answer_contract is AnswerContract.DIRECT
    assert plan.answer_spec.scope["application_category"] == category
    assert plan.answer_spec.scope["application_request"] == plan.standalone_query


def test_category_word_does_not_borrow_unrelated_previous_scope():
    plan = build_query_plan(
        "เอกสารครับ",
        previous_query="สำนักงานเปิดกี่โมง",
    )

    assert plan.history_used is False
    assert plan.standalone_query == "เอกสารครับ"
    assert plan.answer_spec.scope != {"application_category": "documents"}
