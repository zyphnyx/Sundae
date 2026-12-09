"""Synthetic document absence versus world negation contracts."""
from dataclasses import replace
import json

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.refusal_utils import is_pure_refusal
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_review
from tests.test_reviewer_consistency import response, request, verdict, EXAMPLES
from app.services.answer_outcome import AnswerOutcome
from app.services.grounded_answer import finalize_response_for_path
from tests.test_lean_generation_retry import _mock_generation_transport


# ABSENCE_CLAIM_FIELD_SUPPORT_PROMOTION. The semantic disposition comes from
# the mock reviewer; assertions exercise the production wire and final outcome.
ABSENCE_CONTROLS = [
    ("The nursery shelves are green.", "What are the visitor admission rules?",
     "Visitor admission details remain unspecified in the supplied material."),
    ("ชั้นวางในเรือนเพาะชำมีสีเขียว", "เรือนเพาะชำอนุญาตให้เข้าชมยามค่ำหรือไม่",
     "ไม่พบข้อมูลในเอกสารที่ระบุว่าเรือนเพาะชำอนุญาตให้เข้าชมยามค่ำ"),
]


def _absence_plan(source, query, *, mixed=False, allow_partial=False):
    fields = (RequestedField("admission", "Visitor admission rules", True),)
    if mixed:
        fields += (RequestedField("shelf", "Shelf description", True),)
    p = planned(source, query=query)
    return replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, requested_fields=fields, allow_partial=allow_partial)))


@pytest.mark.asyncio
@pytest.mark.parametrize("source,query,absence", ABSENCE_CONTROLS)
@pytest.mark.parametrize("mapped", [False, True])
async def test_semantic_absence_overrides_supported_and_field_mapping(monkeypatch, source, query, absence, mapped):
    value = {"supported": [True], "absence_claims": [1],
             "field_support": {"admission": [1] if mapped else []}, "entity_mentions": [[]]}
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": json.dumps(value)}}])
    trace = {}
    result = await finalize_response_for_path(
        response(absence), _absence_plan(source, query), generation_trace=trace)
    assert len(calls) == 1
    assert "absence_claims" in calls[0]["format"]["required"]
    assert "absence_drops" not in calls[0]["format"]["properties"]
    assert result.outcome is AnswerOutcome.REFUSED
    assert result.parent_chunks == () and result.rejection_reason is None
    assert trace["lean_effective_field_support"] == {"admission": []}
    assert trace["lean_status"] == "not_found"
    assert trace["lean_support"]["supported"] == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("source,query,absence", ABSENCE_CONTROLS)
@pytest.mark.parametrize("allow_partial", [False, True])
async def test_mixed_absence_cannot_complete_required_scope(monkeypatch, source, query, absence, allow_partial):
    payload = json.loads(response(absence))
    payload["claims"].append({"text": source, "spans": ["s1.b1"], "entities": []})
    value = {"supported": [True, True], "absence_claims": [1],
             "field_support": {"admission": [1], "shelf": [2]}, "entity_mentions": [[], []]}
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": json.dumps(value)}}])
    trace = {}
    result = await finalize_response_for_path(
        json.dumps(payload), _absence_plan(source, query, mixed=True, allow_partial=allow_partial),
        generation_trace=trace)
    assert len(calls) == 1
    assert trace["lean_effective_field_support"] == {"admission": [], "shelf": [2]}
    if allow_partial:
        assert result.outcome is AnswerOutcome.PARTIAL
        assert source in result.answer
        assert absence not in result.answer
        assert len(result.parent_chunks) == 1
        assert any(n.code == "partial_answer_limitation" and "admission" in n.message.lower()
                   for n in result.system_notices)
    else:
        assert result.outcome is AnswerOutcome.INSUFFICIENT_EVIDENCE
        assert result.rejection_reason == "lean_required_scope_incomplete"
        assert result.parent_chunks == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("source,shelf_question,both_questions,absence", [
    ("The nursery shelves are green.", "What color are the shelves?",
     "What color are the shelves and what are the admission rules?", ABSENCE_CONTROLS[0][2]),
    ("ชั้นวางในเรือนเพาะชำมีสีเขียว", "ชั้นวางมีสีอะไร",
     "ชั้นวางมีสีอะไรและมีกฎการเข้าชมอย่างไร", ABSENCE_CONTROLS[1][2]),
])
@pytest.mark.parametrize("declares_shelf", [False, True])
@pytest.mark.parametrize("asks_admission,allow_partial,outcome", [
    (True, False, AnswerOutcome.INSUFFICIENT_EVIDENCE),
    (True, True, AnswerOutcome.PARTIAL),
    (False, False, AnswerOutcome.ANSWERED),
])
async def test_mixed_absence_uses_user_scope_when_fields_are_incomplete(
    monkeypatch, source, shelf_question, both_questions, absence, declares_shelf,
    asks_admission, allow_partial, outcome,
):
    question = both_questions if asks_admission else shelf_question
    p = planned("Nursery inventory.", source, query=question)
    fields = (RequestedField("shelf", "Shelf description", True),) if declares_shelf else ()
    p = replace(p, plan=replace(p.plan, standalone_query=shelf_question,
        answer_spec=AnswerSpecification(AnswerShape.RECORD, requested_fields=fields, allow_partial=allow_partial)))
    payload = json.loads(response(absence))
    payload["claims"].append({"text": source, "spans": ["s2.b1"], "entities": []})
    value = {"supported": [True, True], "absence_claims": [1],
             "auxiliary_claims": [] if asks_admission else [1], "entity_mentions": [[], []]}
    if declares_shelf:
        value["field_support"] = {"shelf": [2]}
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": json.dumps(value)}}])
    trace = {}
    result = await finalize_response_for_path(json.dumps(payload), p, generation_trace=trace)
    assert len(calls) == 1
    request = json.loads(calls[0]["messages"][-1]["content"])["request"]
    assert request.get("original_question", request["question"]) == question
    assert trace["lean_requested_absence_claims"] == ([1] if asks_admission else [])
    assert result.outcome is outcome
    if outcome is AnswerOutcome.INSUFFICIENT_EVIDENCE:
        assert result.rejection_reason == "lean_required_scope_incomplete"
        assert result.parent_chunks == ()
    else:
        assert source in result.answer and absence not in result.answer
        assert result.parent_chunks == (p.rag_result.parent_chunks[1],)


@pytest.mark.asyncio
@pytest.mark.parametrize("fact,short_query,full_query,venue,notice", [
    ("The nursery shelves are green.", "What color are the shelves?",
     "What color are the shelves and what are the entry rules for Cedar Hall?",
     "Cedar Hall", "Entry rules for Cedar Hall are unspecified in the supplied material."),
    ("ชั้นวางในเรือนเพาะชำมีสีเขียว", "ชั้นวางมีสีอะไร",
     "ชั้นวางมีสีอะไรและกฎการเข้าชมหอเมฆมีอะไรบ้าง",
     "หอเมฆ", "ไม่พบข้อมูลในเอกสารที่ระบุกฎการเข้าชมหอเมฆ"),
])
@pytest.mark.parametrize("reason", ["unsupported_entity", "incomplete_claim_fragment"])
@pytest.mark.parametrize("requested,allow_partial,expected", [
    (True, False, AnswerOutcome.INSUFFICIENT_EVIDENCE),
    (True, True, AnswerOutcome.PARTIAL),
    (False, False, AnswerOutcome.ANSWERED),
    (False, True, AnswerOutcome.ANSWERED),
])
async def test_excluded_absence_preserves_requested_scope(monkeypatch, fact, short_query, full_query,
                                                          venue, notice, reason, requested, allow_partial, expected):
    p = planned("Nursery inventory.", fact, query=full_query if requested else short_query)
    p = replace(p, plan=replace(p.plan, standalone_query=short_query, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, cardinality="one", allow_partial=allow_partial,
        requested_fields=(RequestedField("shelf", "Shelf description", True),))))
    if reason == "incomplete_claim_fragment":
        notice += " ("
    draft = json.loads(response(notice, [venue]))
    draft["claims"].append({"text": fact, "spans": ["s2.b1"], "entities": []})
    value = {"supported": [True], "entity_mentions": [[]], "field_support": {"shelf": [1]},
             "absence_claims": [], "auxiliary_claims": [], "absence_drops": [1],
             "auxiliary_drops": [] if requested else [1]}
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": json.dumps(value)}}])
    trace = {}
    result = await finalize_response_for_path(json.dumps(draft), p, generation_trace=trace)
    assert len(calls) == 1
    payload = json.loads(calls[0]["messages"][-1]["content"])
    assert payload["excluded_claims"] == [{"text": notice, "reason": reason}]
    assert [claim["text"] for claim in payload["draft"]["claims"]] == [fact]
    assert "absence_drops" in calls[0]["format"]["required"]
    assert trace["lean_requested_absence_drops"] == ([1] if requested else [])
    assert result.outcome is expected
    if expected is AnswerOutcome.INSUFFICIENT_EVIDENCE:
        assert result.rejection_reason == "lean_required_scope_incomplete"
        assert result.parent_chunks == ()
    else:
        assert trace["lean_scope_completeness"]["scope_complete"] is (not requested)
        assert fact in result.answer and venue not in result.answer
        assert result.parent_chunks == (p.rag_result.parent_chunks[1],)


@pytest.mark.asyncio
@pytest.mark.parametrize("indices", [None, [0], [2], [1, 1], [True], ["1"]])
async def test_excluded_absence_wire_requires_unique_valid_indices(monkeypatch, indices):
    fact = "The shelves are green."
    draft = json.loads(response("Entry rules for Cedar Hall are unspecified.", ["Cedar Hall"]))
    draft["claims"].append({"text": fact, "spans": ["s1.b1"], "entities": []})
    value = {"supported": [True], "entity_mentions": [[]], "absence_claims": [],
             "field_support": {"admission": []}, "auxiliary_claims": [], "auxiliary_drops": []}
    if indices is not None:
        value["absence_drops"] = indices
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": json.dumps(value)}}])
    result = await finalize_response_for_path(json.dumps(draft), _absence_plan(fact, "What are the entry rules?"),
                                              generation_trace={})
    assert len(calls) == 1 and calls[0]["format"]["properties"]["absence_drops"]["maxItems"] == 1
    assert result.outcome is AnswerOutcome.SYSTEM_ERROR
    assert result.rejection_reason == "lean_support_review_failed"


@pytest.mark.asyncio
@pytest.mark.parametrize("source,query", [
    ("Visitors must not enter the seed vault.", "Can visitors enter the seed vault?"),
    ("ห้ามผู้เข้าชมเข้าไปในห้องเก็บเมล็ด", "ผู้เข้าชมเข้าห้องเก็บเมล็ดได้หรือไม่"),
    ("No visitor information was found.", "Quote the notice."),
    ("ไม่พบข้อมูลผู้เข้าชม", "คัดลอกข้อความบนป้าย"),
])
async def test_negative_fact_and_requested_notice_remain_answers(monkeypatch, source, query):
    value = {"supported": [True], "absence_claims": [],
             "field_support": {"admission": [1]}, "entity_mentions": [[]]}
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": json.dumps(value)}}])
    result = await finalize_response_for_path(
        response(source), _absence_plan(source, query), generation_trace={})
    assert len(calls) == 1
    assert result.outcome is AnswerOutcome.ANSWERED
    assert source in result.answer and len(result.parent_chunks) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("indices", [None, [0], [2], [True], ["1"], [1, 1]])
async def test_absence_wire_disposition_is_required_and_bounded(monkeypatch, indices):
    source = "Visitors may enter the nursery."
    value = {"supported": [True], "entity_mentions": [[]], "field_support": {"admission": [1]}}
    if indices is not None:
        value["absence_claims"] = indices
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": json.dumps(value)}}])
    result = await finalize_response_for_path(
        response(source), _absence_plan(source, "Can visitors enter the nursery?"), generation_trace={})
    assert len(calls) == 1
    assert result.outcome is AnswerOutcome.SYSTEM_ERROR
    assert result.rejection_reason == "lean_support_review_failed"
    assert result.parent_chunks == ()


@pytest.mark.parametrize('text,query', [
    ('ไม่มีลิฟต์ในอาคาร', 'อาคารมีลิฟต์หรือไม่'),
    ('ไม่มีการเปิดรับสมัครในปีนี้', 'ปีนี้มีการเปิดรับสมัครหรือไม่'),
    ('ไม่ได้เปิดรับสมัคร', 'เปิดรับสมัครหรือไม่'),
    ('does not offer maintenance', 'Does this facility offer maintenance?'),
    ('ไม่มี', 'มีบริการหรือไม่'),
    ('บริการ: ไม่มี', 'มีบริการหรือไม่'),
    ('service: false', 'Is service available?'),
])
def test_world_negation_is_not_refusal_even_when_query_matches(text, query):
    assert not is_pure_refusal(text, query_text=query)
    assert not is_pure_refusal(text)


@pytest.mark.parametrize('text', [
    'ไม่พบข้อมูลในเอกสาร',
    'ไม่มีการระบุข้อมูลในเอกสารเกี่ยวกับเวลาทำการ',
    'เอกสารไม่ได้ระบุ',
    'The documents do not state the opening hours.',
])
def test_explicit_document_absence_is_refusal(text):
    assert is_pure_refusal(text)


@pytest.mark.parametrize('text', [
    'The documents do not state opening hours, but maintenance is not available.',
    'The documents do not state opening hours and do not offer maintenance.',
    'ไม่พบข้อมูลในเอกสาร\nไม่มีบริการบำรุงรักษา',
])
def test_factual_clause_cannot_be_hidden_in_absence_notice(text):
    assert not is_pure_refusal(text, query_text='มีบริการบำรุงรักษาหรือไม่')


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,query', [
    ('ตู้เก็บอุปกรณ์มีสีเขียว', 'ไม่มีบริการบำรุงรักษา', 'มีบริการบำรุงรักษาหรือไม่'),
    ('ห้องเก็บเครื่องมือมีผนังสีขาว', 'ไม่มีการเปิดรับสมัครในปีนี้', 'ปีนี้มีการเปิดรับสมัครหรือไม่'),
])
async def test_omission_cannot_support_query_matching_negative(source, claim, query):
    review = unit_review(True)
    result = await lean.finalize_lean_response(response(claim), planned(source, query=query), review_fn=review)
    assert result.answer is None
    assert result.rejection_reason == 'lean_unsupported_negative_assertion'
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('prefix', ['The documents do not state opening hours', 'No information in the documents'])
@pytest.mark.parametrize('connector', ['but', 'and'])
async def test_english_absence_prefix_does_not_erase_negative_assertion(connector, prefix):
    review = unit_review(True)
    claim = f'{prefix} {connector} maintenance is not available.'
    result = await lean.finalize_lean_response(response(claim),
        planned('The cabinet is green.', query='Is maintenance available?'), review_fn=review)
    assert result.answer is None and result.rejection_reason == 'lean_unsupported_negative_assertion'
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('source', ['ห้ามเปิดตู้เก็บอุปกรณ์', 'Visitors must not open the service chamber.'])
async def test_explicit_supported_negative_is_answerable(source):
    result = await lean.finalize_lean_response(response(source), planned(source), review_fn=unit_review(True))
    assert result.answer == f'- {source} [1]' and not result.refused


@pytest.mark.asyncio
async def test_english_document_absence_routes_to_refusal_without_review():
    review = unit_review(True)
    trace = {}
    result = await lean.finalize_lean_response(
        response('The supplied documents do not state the opening hours.'),
        planned('The service chamber has green walls.', query='What are the opening hours?'),
        review_fn=review, trace=trace)
    assert result.refused and result.answer is None and result.rejection_reason is None
    assert trace['lean_status'] == 'not_found'
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('source,owner,date', EXAMPLES)
async def test_populated_fields_do_not_override_unsatisfied_review(source, owner, date):
    result = await lean.finalize_lean_response(response(source, [owner]), request(source), review_fn=verdict())
    assert result.answer is None
    assert result.rejection_reason == 'lean_query_unsatisfied'


@pytest.mark.asyncio
async def test_negative_plus_auxiliary_fact_cannot_pass_contradictory_review():
    source = 'The cabinet is green. Do not smoke near the cabinet.'
    p = planned(source, query='Is cabinet maintenance available?')
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.SCALAR, requested_fields=(RequestedField('availability', 'Maintenance availability', True),))))
    payload = json.loads(response('Maintenance is not available.'))
    payload['claims'].append({'text': 'The cabinet is green.', 'spans': ['s1.b1'], 'entities': []})
    # Only the auxiliary claim reaches review after proposition binding.
    review = verdict(fields={'availability': [1]}, complete=False)
    review.return_value.supported = [True]
    review.return_value.entities_complete = [True]
    result = await lean.finalize_lean_response(json.dumps(payload), p, review_fn=review)
    assert result.answer is None
    assert result.rejection_reason == 'lean_query_unsatisfied'


@pytest.mark.parametrize('claim,query', [
    ('ไม่พบข้อมูลเวลาเปิดในเอกสารและไม่มีบริการซ่อม', 'เวลาเปิดและบริการซ่อม'),
    ('ไม่พบข้อมูลความชื้นในเอกสารและไม่เปิดรับสมัคร', 'ข้อมูลความชื้นและเปิดรับสมัคร'),
])
@pytest.mark.asyncio
async def test_thai_absence_followed_by_negative_fact_is_not_pure_refusal(claim, query):
    assert not is_pure_refusal(claim, query_text=query)
    review = unit_review(True)
    result = await lean.finalize_lean_response(response(claim),
        planned('The storage room has a green door.', query=query), review_fn=review)
    assert not result.refused and result.answer is None
    assert result.rejection_reason == 'lean_unsupported_negative_assertion'
    review.assert_not_awaited()


@pytest.mark.parametrize('text,query', [
    ('ไม่พบข้อมูลเวลาเปิดในเอกสารและไม่พบข้อมูลวันปิดในเอกสาร', 'เวลาเปิดและวันปิด'),
    ('ไม่พบข้อมูลความชื้นและอุณหภูมิในเอกสาร', 'ความชื้นและอุณหภูมิ'),
])
def test_thai_multiple_absences_remain_refusals(text, query):
    assert is_pure_refusal(text, query_text=query)


@pytest.mark.asyncio
@pytest.mark.parametrize("source,query,absence", ABSENCE_CONTROLS)
async def test_absence_with_supported_false_refuses_and_wire_prompt_requires_disposition(
    monkeypatch, source, query, absence
):
    """ABSENCE_CLAIM_LIVE_MISCLASSIFICATION: absence_claims still determines refusal when supported=false."""
    value = {
        "supported": [False],
        "absence_claims": [1],
        "field_support": {"admission": []},
        "entity_mentions": [[]],
    }
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": json.dumps(value)}}])
    trace = {}
    result = await finalize_response_for_path(
        response(absence), _absence_plan(source, query), generation_trace=trace
    )
    assert len(calls) == 1
    sys_prompt = calls[0]["messages"][0]["content"]
    assert "including when you mark supported=false" in sys_prompt
    assert "evidence-absence notice" in sys_prompt
    assert "grounded negative fact" in sys_prompt
    assert result.outcome is AnswerOutcome.REFUSED
    assert result.rejection_reason is None and result.parent_chunks == ()
    assert trace["lean_status"] == "not_found"


@pytest.mark.asyncio
@pytest.mark.parametrize("source,query,claim", [
    (
        "Harbor Seed Guild published the coastal manual.",
        "Who published the coastal manual?",
        "Mountain Seed Guild published the coastal manual.",
    ),
    (
        "สมาคมพฤกษศาสตร์ชายฝั่งเป็นผู้จัดทำคู่มือเพาะชำ",
        "ใครเป็นผู้จัดทำคู่มือเพาะชำ",
        "สมาคมพฤกษศาสตร์ภูเขาเป็นผู้จัดทำคู่มือเพาะชำ",
    ),
])
async def test_unsupported_ordinary_factual_claim_does_not_trigger_absence_refusal_prompt_or_outcome(
    monkeypatch, source, query, claim
):
    """ABSENCE_CLAIM_FALSE_POSITIVE_ON_UNSUPPORTED_FACT: unsupported factual claims stay insufficient_evidence."""
    value = {
        "supported": [False],
        "absence_claims": [],
        "field_support": {"admission": []},
        "entity_mentions": [[]],
    }
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": json.dumps(value)}}])
    trace = {}
    result = await finalize_response_for_path(
        response(claim), _absence_plan(source, query), generation_trace=trace
    )
    assert len(calls) == 1
    sys_prompt = calls[0]["messages"][0]["content"]
    assert "never omit an evidence-absence notice from absence_claims merely because supported=false" in sys_prompt
    assert "ordinary factual claim that is simply unsupported" in sys_prompt
    assert result.outcome is AnswerOutcome.INSUFFICIENT_EVIDENCE
    assert result.rejection_reason == "lean_claim_unsupported" and result.parent_chunks == ()
    assert trace["lean_requested_absence_claims"] == []
    assert trace["lean_requested_absence_drops"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("source,query", [
    (
        "Article 12 of the Harbor Code states that boats must register within 14 days.",
        "Does Article 99 of the Harbor Code require fishing boats to be painted solid gold?",
    ),
    (
        "ข้อบังคับการจัดซื้อพัสดุของท่าเรือระบุวิธีประกวดราคาและวิธีเฉพาะเจาะจง",
        "ตามข้อบังคับการจัดซื้อพัสดุของท่าเรือ สามารถใช้วิธีทอยลูกเต๋าตัดสินผู้ชนะได้หรือไม่?",
    ),
])
async def test_generation_prompt_requires_not_found_for_absent_premise_and_finalizes_refused(
    monkeypatch, source, query
):
    """GENERATION_ABSENCE_STATUS_BYPASS: absent premise generation emits not_found and finalizes REFUSED."""
    plan = _absence_plan(source, query)
    calls = _mock_generation_transport(
        monkeypatch,
        [{"message": {"content": json.dumps({"claims": [], "status": "not_found", "missing_fields": []})}, "done_reason": "stop"}],
    )
    gen_trace = {}
    raw = await lean.generate_lean_response(plan, trace=gen_trace)
    assert len(calls) == 1
    assert calls[0]["options"]["temperature"] == 0.0
    sys_prompt = calls[0]["messages"][0]["content"]
    assert "If unsupported, use status not_found" in sys_prompt
    assert '{"claims":[],"status":"not_found","missing_fields":[]}' in sys_prompt
    assert "NEVER return status='answered' with omission or inferred-denial prose" in sys_prompt

    fin_trace = {}
    result = await finalize_response_for_path(raw, plan, generation_trace=fin_trace)
    assert len(calls) == 1
    assert result.outcome is AnswerOutcome.REFUSED
    assert result.rejection_reason is None and result.parent_chunks == ()
    assert fin_trace["lean_status"] == "not_found"


@pytest.mark.asyncio
@pytest.mark.parametrize("source,query,bad_claim,recovery_payload,review_payload,expected_outcome", [
    (
        "Article 12 of the Harbor Code states that boats must register within 14 days.",
        "Does Article 99 of the Harbor Code require boats to be painted gold?",
        "Article 99 of the Harbor Code does not require boats to be painted gold.",
        {"claims": [], "status": "not_found", "missing_fields": []},
        None,
        AnswerOutcome.REFUSED,
    ),
    (
        "ข้อบังคับการจัดซื้อพัสดุของท่าเรือระบุวิธีประกวดราคาและวิธีเฉพาะเจาะจง",
        "ตามข้อบังคับการจัดซื้อพัสดุของท่าเรือ สามารถใช้วิธีทอยลูกเต๋าได้หรือไม่?",
        "ข้อบังคับท่าเรือไม่ได้กำหนดให้ทอยลูกเต๋าเพื่อตัดสินผู้ชนะ",
        {"claims": [], "status": "not_found", "missing_fields": []},
        None,
        AnswerOutcome.REFUSED,
    ),
    (
        "ห้ามผู้เข้าชมนำภาชนะที่ไม่ได้ปิดผนึกเข้าห้องเก็บเมล็ดพันธุ์",
        "ผู้เข้าชมสามารถนำภาชนะที่ไม่ได้ปิดผนึกเข้าห้องเก็บเมล็ดพันธุ์ได้หรือไม่?",
        "ผู้เข้าชมไม่สามารถนำภาชนะที่ไม่ได้ปิดผนึกเข้าห้องเก็บเมล็ดพันธุ์ได้",
        {"claims": [{"text": "ห้ามผู้เข้าชมนำภาชนะที่ไม่ได้ปิดผนึกเข้าห้องเก็บเมล็ดพันธุ์", "spans": ["s1.b1"], "entities": []}], "status": "answered", "missing_fields": []},
        {"supported": [True], "absence_claims": [], "field_support": {"admission": [1]}, "entity_mentions": [[]]},
        AnswerOutcome.ANSWERED,
    ),
])
async def test_unsupported_negative_claim_triggers_bounded_generation_retry_to_refused_or_verbatim(
    monkeypatch, source, query, bad_claim, recovery_payload, review_payload, expected_outcome
):
    """Unit-cited omission/paraphrased negative claims trigger one bounded retry before finalization."""
    plan = _absence_plan(source, query)
    replies = [
        {"message": {"content": json.dumps({"claims": [{"text": bad_claim, "spans": ["s1.b1"], "entities": []}], "status": "answered", "missing_fields": []})}, "done_reason": "stop"},
        {"message": {"content": json.dumps(recovery_payload, ensure_ascii=False)}, "done_reason": "stop"},
    ]
    if review_payload is not None:
        replies.append({"message": {"content": json.dumps(review_payload)}, "done_reason": "stop"})
    calls = _mock_generation_transport(monkeypatch, replies)
    trace = {}
    raw = await lean.generate_lean_response(plan, trace=trace)
    assert len(calls) == 2
    assert trace["lean_generation_retry"] == {"attempted": True, "reason": "unsupported_negative_claim"}
    retry_user_prompt = calls[1]["messages"][-1]["content"]
    assert "Verification failed on negative/omission claim(s)" in retry_user_prompt
    assert '{"claims":[],"status":"not_found","missing_fields":[]}' in retry_user_prompt

    result = await finalize_response_for_path(raw, plan, generation_trace=trace)
    assert result.outcome is expected_outcome
    if expected_outcome is AnswerOutcome.REFUSED:
        assert len(calls) == 2
        assert result.rejection_reason is None and result.parent_chunks == ()
    else:
        assert len(calls) == 3
        assert result.parent_chunks


@pytest.mark.parametrize("claim,expected", [
    ("Pump B operates at 45 Nm.", False),
    ("ค่าธรรมเนียมการจดทะเบียนอยู่ที่ 500 บาท", False),
    ("ข้อ 5.2 กำหนดให้ส่งรายงานภายใน 30 วัน", False),
    ("https://example.org/register", False),
    ("Visitors must not enter the seed vault.", False),
    ("ห้ามผู้เข้าชมเข้าไปในห้องเก็บเมล็ด", False),
    ("ไม่มีลิฟต์ในอาคาร", False),
    ("อุณหภูมิต้องไม่เกิน 60 องศาเซลเซียส", False),
    ("Weekend tariffs are not mentioned in the provided text.", True),
    ("เอกสารไม่ได้กำหนดค่าธรรมเนียมเพิ่มเติมไว้", True),
    ("Visitor admission details remain unspecified in the supplied material.", True),
    ("ไม่พบข้อมูลในเอกสารที่ระบุเวลาเปิดทำการ", True),
])
def test_has_evidence_absence_cue_distinguishes_facts_and_world_negations_from_absence_notices(claim, expected):
    from app.services.refusal_utils import has_evidence_absence_cue

    assert has_evidence_absence_cue(claim) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("source,query,claim", [
    (
        "Pump B maximum shaft torque is 45 Nm.",
        "What is the admission rule for Pump B shaft torque?",
        "Pump B maximum shaft torque is 45 Nm.",
    ),
    (
        "ค่าธรรมเนียมการจดทะเบียนท่าเรืออยู่ที่ 500 บาท",
        "กฎค่าธรรมเนียมการจดทะเบียนท่าเรือคือเท่าไร",
        "ค่าธรรมเนียมการจดทะเบียนท่าเรืออยู่ที่ 500 บาท",
    ),
    (
        "Visitors must not enter the seed vault.",
        "Can visitors enter the seed vault?",
        "Visitors must not enter the seed vault.",
    ),
    (
        "ห้ามผู้เข้าชมเข้าไปในห้องเก็บเมล็ด",
        "ผู้เข้าชมเข้าห้องเก็บเมล็ดได้หรือไม่",
        "ห้ามผู้เข้าชมเข้าไปในห้องเก็บเมล็ด",
    ),
])
async def test_spurious_absence_flag_on_supported_factual_or_negative_claim_delivers_answer(
    monkeypatch, source, query, claim
):
    value = {
        "supported": [True],
        "absence_claims": [1],
        "field_support": {"admission": [1]},
        "entity_mentions": [[]],
    }
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": json.dumps(value)}}])
    trace = {}
    result = await finalize_response_for_path(
        response(claim), _absence_plan(source, query), generation_trace=trace
    )
    assert len(calls) == 1
    sys_prompt = calls[0]["messages"][0]["content"]
    assert "Positive factual claims stating values, rules, dates, URLs, table entries" in sys_prompt
    assert "do NOT reject merely for faithful formatting or translation." in sys_prompt
    assert result.outcome is AnswerOutcome.ANSWERED
    assert claim in result.answer and result.rejection_reason is None
    assert trace["lean_ignored_spurious_absence_claims"] == [1]
    assert trace["lean_requested_absence_claims"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("source,query,claim", [
    (
        "Harbor Seed Guild approves visitor permits for Sector North.",
        "Who approves visitor permits?",
        "Mountain Seed Guild approves visitor permits for Sector North.",
    ),
    (
        "ศูนย์เพาะชำท่าเรือเป็นผู้พิจารณาอนุญาตเข้าพื้นที่โซนเหนือ",
        "ใครเป็นผู้พิจารณาอนุญาตเข้าพื้นที่โซนเหนือ",
        "ศูนย์เพาะชำภูเขาเป็นผู้พิจารณาอนุญาตเข้าพื้นที่โซนเหนือ",
    ),
])
async def test_spurious_absence_flag_on_unsupported_factual_claim_fails_closed(
    monkeypatch, source, query, claim
):
    value = {
        "supported": [False],
        "absence_claims": [1],
        "field_support": {"admission": []},
        "entity_mentions": [[]],
    }
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": json.dumps(value)}}])
    trace = {}
    result = await finalize_response_for_path(
        response(claim), _absence_plan(source, query), generation_trace=trace
    )
    assert len(calls) == 1
    assert trace["lean_ignored_spurious_absence_claims"] == [1]
    assert result.outcome is AnswerOutcome.INSUFFICIENT_EVIDENCE
    assert result.rejection_reason == "lean_claim_unsupported"


@pytest.mark.asyncio
@pytest.mark.parametrize("source,query,claim", [
    (
        "Harbor gate hours are Monday to Friday 08:00-17:00.",
        "What are the weekend tariffs?",
        "Weekend tariffs remain unstated in the supplied text.",
    ),
    (
        "เวลาเปิดท่าเรือคือวันจันทร์ถึงศุกร์ 08:00-17:00 น.",
        "ค่าธรรมเนียมเพิ่มเติมมีเท่าไร",
        "ไม่พบข้อมูลในเอกสารที่ระบุว่ากำหนดค่าธรรมเนียมเพิ่มเติมไว้เท่าไร",
    ),
])
async def test_genuine_absence_notices_still_route_to_refused(monkeypatch, source, query, claim):
    value = {
        "supported": [True],
        "absence_claims": [1],
        "field_support": {"admission": []},
        "entity_mentions": [[]],
    }
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": json.dumps(value)}}])
    trace = {}
    result = await finalize_response_for_path(
        response(claim), _absence_plan(source, query), generation_trace=trace
    )
    assert len(calls) == 1
    assert result.outcome is AnswerOutcome.REFUSED
    assert trace["lean_status"] == "not_found"
    assert "lean_ignored_spurious_absence_claims" not in trace


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_indices", [[99], ["1"]])
async def test_malformed_absence_indices_still_fail_closed_after_guard(monkeypatch, bad_indices):
    source = "Visitors must present an entry badge at Gate 1."
    value = {
        "supported": [True],
        "absence_claims": bad_indices,
        "field_support": {"admission": [1]},
        "entity_mentions": [[]],
    }
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": json.dumps(value)}}])
    result = await finalize_response_for_path(
        response(source), _absence_plan(source, "What is required at Gate 1?"), generation_trace={}
    )
    assert len(calls) == 1
    assert result.outcome is AnswerOutcome.SYSTEM_ERROR
    assert result.rejection_reason == "lean_support_review_failed"


def test_thai_unicode_nfkc_fixes_refusal_connector_and_substantive_sara_am():
    """THAI_UNICODE_NFKC: normalize_refusal_presentation keeps canonical U+0E33 so สำหรับ and จำนวน patterns match."""
    from app.services.refusal_utils import normalize_refusal_presentation

    norm = normalize_refusal_presentation("ไม่พบข้อมูลส\u0e4d\u0e32หรับจ\u0e4d\u0e32นวนพนักงาน")
    assert norm == "ไม่พบข้อมูลสำหรับจำนวนพนักงาน"
    assert "\u0e4d" not in norm
    assert is_pure_refusal("ไม่พบข้อมูลสำหรับเวลาเปิดทำการในเอกสาร", query_text="เวลาเปิดทำการ") is True
    assert is_pure_refusal("ไม่พบข้อมูลในเอกสาร จำนวน 5 รายการ", query_text="มีกี่รายการ") is False


@pytest.mark.asyncio
async def test_thai_threshold_and_conditional_connector_prompts_reach_generation_and_review(monkeypatch):
    """THAI_THRESHOLD_LINGUISTICS: both generation and review wire prompts carry Thai bound and เว้นแต่/ทั้งนี้ guidance."""
    source = "ห้ามบรรทุกเกินน้ำหนักสูงสุด เว้นแต่ได้รับอนุญาตเป็นลายลักษณ์อักษร\nอุณหภูมิต้องไม่เกิน 60 องศาเซลเซียส"
    plan = _absence_plan(source, "เกณฑ์อุณหภูมิและข้อยกเว้นการบรรทุกมีอะไรบ้าง")
    clean_draft = json.dumps({
        "status": "answered",
        "claims": [{"text": "อุณหภูมิต้องไม่เกิน 60 องศาเซลเซียส", "spans": ["s1.b1"], "entities": []}],
        "missing_fields": [],
    }, ensure_ascii=False)
    review_ok = json.dumps({
        "supported": [True],
        "absence_claims": [],
        "field_support": {"admission": [1]},
        "entity_mentions": [[]],
    })
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": clean_draft}, "done_reason": "stop"},
        {"message": {"content": review_ok}, "done_reason": "stop"},
    ])
    raw = await lean.generate_lean_response(plan, trace={})
    result = await finalize_response_for_path(raw, plan, generation_trace={})
    assert len(calls) == 2
    gen_sys = calls[0]["messages"][0]["content"]
    rev_sys = calls[1]["messages"][0]["content"]
    assert "เว้นแต่" in gen_sys and "ทั้งนี้" in gen_sys and "ไม่เกิน" in gen_sys
    assert "ไม่เกิน" in rev_sys and "NOT negations of existence or absence_claims" in rev_sys
    assert result.outcome is AnswerOutcome.ANSWERED
    assert "60 องศาเซลเซียส" in result.answer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_en", "fact_th", "venue_th", "notice_th", "query_th"),
    [
        (
            "Harbor depot inventory.",
            "ท่าเรือมีระบบไฟฟ้าสำรอง",
            "หอท่าเรือ",
            "ไม่พบข้อมูลในเอกสารที่ระบุกฎของหอท่าเรือ",
            "ท่าเรือมีอะไรบ้างและกฎของหอท่าเรือมีอะไรบ้าง",
        ),
        (
            "Cold-room log.",
            "ห้องเย็นมีบันทึกอุณหภูมิ",
            "อาคารห้องเย็น",
            "ไม่พบข้อมูลในเอกสารที่ระบุระเบียบของอาคารห้องเย็น",
            "ห้องเย็นมีบันทึกอะไรและระเบียบของอาคารห้องเย็นมีอะไรบ้าง",
        ),
    ],
)
async def test_thai_absence_notice_over_english_source_drops_fabricated_entity(
    monkeypatch, source_en: str, fact_th: str, venue_th: str, notice_th: str, query_th: str
) -> None:
    """Thai absence notices claiming an unbacked Thai entity over English quotes must drop as unsupported_entity."""
    p = planned(source_en, fact_th, query=query_th)
    p = replace(
        p,
        plan=replace(
            p.plan,
            standalone_query=query_th,
            answer_spec=AnswerSpecification(
                AnswerShape.RECORD,
                cardinality="one",
                allow_partial=False,
                requested_fields=(RequestedField("summary", "Requested summary", True),),
            ),
        ),
    )
    draft = json.loads(response(notice_th, [venue_th]))
    draft["claims"].append({"text": fact_th, "spans": ["s2.b1"], "entities": []})
    review_verdict = {
        "supported": [True],
        "entity_mentions": [[]],
        "field_support": {"summary": [1]},
        "absence_claims": [],
        "auxiliary_claims": [],
        "absence_drops": [1],
        "auxiliary_drops": [],
    }
    calls = _mock_generation_transport(
        monkeypatch, [{"message": {"content": json.dumps(review_verdict)}}]
    )
    trace: dict = {}
    result = await finalize_response_for_path(json.dumps(draft), p, generation_trace=trace)

    assert len(calls) == 1
    payload = json.loads(calls[0]["messages"][-1]["content"])
    assert payload["excluded_claims"] == [{"text": notice_th, "reason": "unsupported_entity"}]
    assert result.outcome is AnswerOutcome.INSUFFICIENT_EVIDENCE
    assert result.rejection_reason == "lean_required_scope_incomplete"




