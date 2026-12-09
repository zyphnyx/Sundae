from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from app.services.answer_rollout import choose_answer_path
from app.services.answer_spec import AnswerShape, AnswerSpecification
from app.services.grounded_answer import execute_grounded_turn, finalize_response_for_path
from app.services.lean_answer import (
    SupportReview, finalize_lean_response, prepare_lean_context,
)
from app.services.query_orchestrator import PlannedRetrieval, build_query_plan
from app.services.query_transformer import fallback_transformed_query
from app.services.rag_pipeline import RerankedResult
from app.services.vector_search import RetrievedParentChunk


def planned(*texts: str, query: str = "What is the pump capacity?") -> PlannedRetrieval:
    plan = build_query_plan(query)
    plan = replace(plan, answer_spec=AnswerSpecification(AnswerShape.SCALAR, operation="extract"))
    parents = [RetrievedParentChunk(id=f"p{i}", document_id=f"d{i}", text=text,
                                    ingestion_run_id="active") for i, text in enumerate(texts)]
    return PlannedRetrieval(plan, fallback_transformed_query(query, "test"), [],
                            RerankedResult(parents, list(texts)), answer_path="lean")


def draft(text: str, quote: str, *, source: int = 1, **extra) -> str:
    return json.dumps({"status": "answered", "evidence": [{"source": source, "quote": quote}],
                       "claims": [{"text": text, "evidence": [1]}], "missing_fields": [], **extra})


def reviewer(*supported: bool, complete: bool = True, items_supported=None):
    return AsyncMock(return_value=SupportReview(supported=list(supported), query_satisfied=True,
                                               scope_complete=complete, items_supported=items_supported))


@pytest.mark.asyncio
async def test_quote_and_claim_keep_source_metadata_and_server_citations():
    source = "Pump capacity is 7 litres."
    review = reviewer(True)
    result = await finalize_lean_response(draft(source, source, source=2),
                                          planned("Unrelated page.", source), review_fn=review)
    assert result.answer == "- Pump capacity is 7 litres. [1]"
    assert [parent.id for parent in result.parents] == ["p1"]
    review.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("raw,source,reason", [
    ("NOT_FOUND followed by facts", "Capacity is 2 litres.", "lean_invalid_schema"),
    (draft("Capacity is 7 litres.", "Capacity is 7 litres."), "Capacity is 2 litres.", "lean_quote_not_in_source"),
    (draft("Capacity is 7 litres.", "Capacity is 2 litres."), "Capacity is 2 litres.", "lean_unsupported_number"),
    (draft("Capacity is 75 litres.", "Capacity is 20 litres."), "Capacity is 20 litres.", "lean_unsupported_number"),
    (draft("ZX-43 has 7 litres.", "ZX-42 has 7 litres."), "ZX-42 has 7 litres.", "lean_unsupported_identifier"),
    (draft("Capacity is 2 litres.", "Capacity is 2 litres.", source=8), "Capacity is 2 litres.", "lean_quote_not_in_source"),
])
async def test_invalid_evidence_never_reaches_semantic_reviewer(raw, source, reason):
    review = reviewer(True)
    result = await finalize_lean_response(raw, planned(source, query="Is capacity 75 litres?"), review_fn=review)
    assert result.rejection_reason == reason
    assert not result.parents
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_thai_adjacent_signed_decimal_is_not_equal_to_positive_value():
    source = "อุณหภูมิ๗.๕องศา"
    review = reviewer(True)
    result = await finalize_lean_response(draft("อุณหภูมิ-7.5องศา", source), planned(source), review_fn=review)
    assert result.rejection_reason == "lean_unsupported_number"
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("claim,source", [
    ("Pump A has 30 litres.", "Pump A has 12 litres. Pump B has 30 litres."),
    ("Operate at 12 bar.", "Operate at 12 bar only while the cooling valve is open."),
    ("The valve may open.", "The valve must not open."),
    ("Alice is the chair.", "Bob is the chair."),
])
async def test_entity_condition_and_polarity_require_batched_support(claim, source):
    review = reviewer(False)
    result = await finalize_lean_response(draft(claim, source), planned(source), review_fn=review)
    assert result.rejection_reason == "lean_claim_unsupported"
    review.assert_awaited_once()


@pytest.mark.asyncio
async def test_review_failure_and_wrong_result_cardinality_cannot_accept():
    source = "Pump capacity is 2 litres."
    for review in (AsyncMock(side_effect=ValueError("bad JSON")), reviewer()):
        result = await finalize_lean_response(draft(source, source), planned(source), review_fn=review)
        assert result.answer is None and result.rejection_reason


@pytest.mark.asyncio
async def test_whitespace_normalization_preserves_order_and_negation():
    source = "Pump A\n must not\topen."
    result = await finalize_lean_response(draft("Pump A must not open.", "Pump A must not open."),
                                          planned(source), review_fn=reviewer(True))
    assert result.answer is not None
    result = await finalize_lean_response(draft("Pump A must open.", "Pump A must open."),
                                          planned(source), review_fn=reviewer(True))
    assert result.rejection_reason == "lean_quote_not_in_source"


@pytest.mark.asyncio
async def test_count_requires_distinct_source_items_and_complete_scope():
    source = "Approved pumps: Beacon, Cedar, Maple."
    payload = json.loads(draft("There are 3 approved pumps.", source))
    payload["claims"][0]["derivation"] = {"operation": "count", "items": ["Beacon", "Cedar", "Maple"]}
    p = planned(source)
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(AnswerShape.SCALAR, operation="count")))
    assert (await finalize_lean_response(json.dumps(payload), p, review_fn=reviewer(True, items_supported=[[True]*3]))).answer
    assert (await finalize_lean_response(json.dumps(payload), p, review_fn=reviewer(True, complete=False, items_supported=[[True]*3]))).answer is None
    payload["claims"][0]["derivation"]["items"] = ["Beacon", "Beacon", "Maple"]
    result = await finalize_lean_response(json.dumps(payload), p, review_fn=reviewer(True))
    assert result.rejection_reason == "lean_invalid_count_derivation"


@pytest.mark.asyncio
async def test_partial_answer_is_labeled_and_comparison_stays_strict():
    source = "Pump A capacity is 2 litres."
    p = planned(source)
    result = await finalize_lean_response(draft(source, source, status="partial"), p,
                                          review_fn=reviewer(True, complete=False))
    assert result.partial and "Limitation" in result.answer
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(AnswerShape.COMPARISON, operation="compare")))
    assert (await finalize_lean_response(draft(source, source, status="partial"), p,
                                         review_fn=reviewer(True, complete=False))).rejection_reason == "lean_required_scope_incomplete"


@pytest.mark.asyncio
@pytest.mark.parametrize("spec", [
    AnswerSpecification(AnswerShape.COMPARISON, operation="extract", allow_partial=True),
    AnswerSpecification(AnswerShape.SUMMARY, cardinality="exact:2", allow_partial=True),
    AnswerSpecification(AnswerShape.RECORDS, cardinality="all", allow_partial=True),
])
async def test_strict_scope_survives_partial_flag_and_generic_operation(spec):
    source = "Pump A capacity is 2 litres."
    p = planned(source)
    p = replace(p, plan=replace(p.plan, answer_spec=spec))
    result = await finalize_lean_response(draft(source, source, status="partial"), p,
                                          review_fn=reviewer(True, complete=False))
    assert result.rejection_reason == "lean_required_scope_incomplete"


def test_context_budget_keeps_whole_sources_and_matching_indices():
    p = planned("ใหญ่" * 9000, "Pump capacity is 2 litres.")
    bounded = prepare_lean_context(p)
    assert [parent.id for parent in bounded.rag_result.parent_chunks] == ["p1"]
    assert bounded.rag_result.surviving_texts == ["Pump capacity is 2 litres."]
    assert bounded.rag_result.context_budget_status == "lean_whole_units_selected"


def test_rollout_is_stable_and_explicit_evaluation_override_wins(monkeypatch):
    settings = SimpleNamespace(rag_answer_path="lean", rag_answer_lean_percent=0)
    monkeypatch.setattr("app.services.answer_rollout.get_settings", lambda: settings)
    assert choose_answer_path("org", "bot") == "legacy"
    assert choose_answer_path("org", "bot", override="lean") == "lean"
    settings.rag_answer_lean_percent = 100
    assert choose_answer_path("org", "bot") == "lean"
    settings.rag_answer_lean_percent = 50
    assert len({choose_answer_path("org", "bot") for _ in range(20)}) == 1
    with pytest.raises(ValueError):
        choose_answer_path("org", "bot", override="invalid")


@pytest.mark.asyncio
async def test_shared_executor_selects_lean_and_uses_its_verifier(monkeypatch):
    source = "Pump capacity is 2 litres."
    p = planned(source)
    planner = AsyncMock(return_value=p)
    legacy = AsyncMock(side_effect=AssertionError("legacy generator must not run"))
    monkeypatch.setattr("app.services.lean_answer.generate_lean_response", AsyncMock(return_value=draft(source, source)))
    monkeypatch.setattr("app.services.lean_answer.review_lean_claims", reviewer(True))
    turn = await execute_grounded_turn(user_query=p.plan.original_query, organization_id="org", bot_id="bot",
                                       answer_path="lean", plan_and_retrieve_fn=planner,
                                       generate_response_fn=legacy)
    assert planner.await_args.kwargs["answer_path"] == "lean"
    assert turn.generation_trace["answer_path"] == "lean"
    assert turn.answer_acceptance.passed
    assert turn.answer_strategy.value == "lean_validated"
    assert turn.answer == "- Pump capacity is 2 litres. [1]"
    legacy.assert_not_awaited()


@pytest.mark.asyncio
async def test_shared_finalizer_does_not_expose_unverified_json():
    result = await finalize_response_for_path('{"status":"answered"}', planned("Source."), generation_trace={})
    assert result.parent_chunks == ()
    assert result.rejection_reason == "lean_invalid_schema"
    assert '{"status"' not in result.answer


@pytest.mark.asyncio
@pytest.mark.parametrize("response", [[], {"message": None}, {"message": {"content": 7}},
                                      {"message": {"content": "partial"}, "done_reason": "length"}])
async def test_malformed_or_truncated_model_output_fails_closed(monkeypatch, response):
    import httpx
    from app.services import lean_answer

    client_class = httpx.AsyncClient
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=response))
    monkeypatch.setattr(lean_answer.httpx, "AsyncClient", lambda **kwargs: client_class(transport=transport, **kwargs))
    trace = {}
    result = await lean_answer.generate_lean_response(planned("Pump capacity is 2 litres."), trace=trace)
    assert result == ""
    assert trace["lean_error"] == "generation_failed"


@pytest.mark.asyncio
async def test_decoding_schema_avoids_large_repeats_but_server_still_enforces_quote_length(monkeypatch):
    import httpx
    from app.services import lean_answer

    def respond(request):
        payload = json.loads(request.content)
        assert "maxLength" not in json.dumps(payload["format"])
        assert payload["format"]["additionalProperties"] is False
        assert list(payload["format"]["properties"]) == ["claims", "status", "missing_fields"]
        assert '"spans":["s1.b1"]' in payload["messages"][0]["content"]
        return httpx.Response(200, json={"message": {"content": draft("Capacity is 2 litres.", "x" * 12001)}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(lean_answer.httpx, "AsyncClient", lambda **kwargs: client)
    p = planned("Capacity is 2 litres.")
    raw = await lean_answer.generate_lean_response(p)
    review = reviewer(True)
    result = await finalize_lean_response(raw, p, review_fn=review)
    assert result.rejection_reason == "lean_invalid_schema"
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_quote_normalizes_and_strips_synthetic_table_locator_tags():
    source = (
        "[Table row p1.t1.r6]\n"
        "Total budget: 179,600.00\n"
        "[/Table row p1.t1.r6]"
    )
    quote_with_tag = "[Table row p1.t1.r6]\nTotal budget: 179,600.00"
    claim = "Total budget is 179600.00"
    result = await finalize_lean_response(
        draft(claim, quote_with_tag),
        planned(source),
        review_fn=reviewer(True),
    )
    assert result.answer is not None
    assert "179600.00" in result.answer


@pytest.mark.asyncio
async def test_multiline_quote_cannot_skip_substantive_table_cells():
    source = "Item: Thermal Scanner\nQ2: 100.00\nQ3: 150.00\nStatus: Active"
    result = await finalize_lean_response(
        draft("Q3 is 150.00", "Item: Thermal Scanner\nQ3: 150.00"),
        planned(source), review_fn=reviewer(True),
    )
    assert result.rejection_reason == "lean_quote_not_in_source"


def test_review_schema_enforces_exact_claim_count_constraint():
    from app.services.lean_answer import _review_schema

    schema = _review_schema(3)
    assert schema["properties"]["supported"]["minItems"] == 3
    assert schema["properties"]["supported"]["maxItems"] == 3


@pytest.mark.asyncio
async def test_multiline_quote_rejects_reversed_lines():
    source = (
        "Item: GPU Cluster\n"
        "Q2: 100.00\n"
        "Q3: 150.00\n"
        "Status: Active"
    )
    quote_reversed = "Q3: 150.00\nItem: GPU Cluster"
    claim = "Q3 is 150.00"
    result = await finalize_lean_response(
        draft(claim, quote_reversed),
        planned(source),
        review_fn=reviewer(True),
    )
    assert result.rejection_reason == "lean_quote_not_in_source"


@pytest.mark.asyncio
async def test_multiline_quote_rejects_cross_table_row_lines():
    source = (
        "[Table row 1]\n"
        "Item: GPU Cluster\n"
        "Revenue: 50.00\n"
        "[/Table row 1]\n"
        "[Table row 2]\n"
        "Item: TPU Pod\n"
        "Revenue: 150.00\n"
        "[/Table row 2]"
    )
    quote_cross_row = "Item: GPU Cluster\nRevenue: 150.00"
    claim = "GPU Cluster has revenue of 150.00"
    result = await finalize_lean_response(
        draft(claim, quote_cross_row),
        planned(source),
        review_fn=reviewer(True),
    )
    assert result.rejection_reason == "lean_quote_not_in_source"


@pytest.mark.asyncio
async def test_verbatim_quotation_request_rejects_noncontiguous_quote():
    source = (
        "Item: GPU Cluster\n"
        "Q2: 100.00\n"
        "Q3: 150.00\n"
        "Status: Active"
    )
    quote_skipped_lines = "Item: GPU Cluster\nQ3: 150.00"
    claim = "Item: GPU Cluster Q3: 150.00"
    result = await finalize_lean_response(
        draft(claim, quote_skipped_lines),
        planned(source, query="Quote the sentence verbatim:"),
        review_fn=reviewer(True),
    )
    assert result.rejection_reason == "lean_quote_not_in_source"

    # When quote is contiguous in source, but claim text alters/skips words from quote
    contiguous_quote = "Item: GPU Cluster\nQ2: 100.00\nQ3: 150.00\nStatus: Active"
    paraphrased_claim = "Item: GPU Cluster is active at 150.00"
    result2 = await finalize_lean_response(
        draft(paraphrased_claim, contiguous_quote),
        planned(source, query="Quote the sentence verbatim:"),
        review_fn=reviewer(True),
    )
    assert result2.rejection_reason == "lean_nonverbatim_quotation"


@pytest.mark.asyncio
async def test_english_word_number_supports_translated_numbers():
    source = "Key capabilities include Three foundational pillars with a six-month roadmap."
    claim = "ระบบมีทั้งหมด 3 เสาหลัก ในระยะเวลา 6 เดือน"
    result = await finalize_lean_response(
        draft(claim, source),
        planned(source),
        review_fn=reviewer(True),
    )
    assert result.answer is not None
    assert "3 เสาหลัก" in result.answer


@pytest.mark.asyncio
@pytest.mark.parametrize('heading,row,query,claim,absent_query', [
    ('Nursery irrigation table, volume in litres.',
     '[Table row p1.t1.r1]\nCedar zone: 37\n[/Table row p1.t1.r1]',
     'What is the Cedar zone irrigation volume?', 'Cedar zone irrigation volume is 37 litres.',
     'What is the Cedar zone water temperature?'),
    ('ตารางปริมาณเมล็ดพันธุ์ หน่วยเป็นกิโลกรัม',
     '[Table row p1.t1.r1]\nแปลงเหนือ: 24\n[/Table row p1.t1.r1]',
     'แปลงเหนือมีเมล็ดพันธุ์กี่กิโลกรัม', 'แปลงเหนือมีเมล็ดพันธุ์ 24 กิโลกรัม',
     'แปลงเหนือมีอุณหภูมิเท่าไร'),
])
async def test_distributed_table_units_and_absence_use_same_prepared_context(
        monkeypatch, heading, row, query, claim, absent_query):
    from app.services import lean_answer as lean
    from tests.test_lean_generation_retry import _mock_generation_transport
    from tests.test_lean_unit_citations import unit_review

    source = heading + '\n\n' + row
    present_plan = lean.prepare_lean_context(planned(source, query=query))
    absent_plan = lean.prepare_lean_context(planned(source, query=absent_query))
    payload = {'status': 'answered', 'missing_fields': [], 'claims': [
        {'text': claim, 'spans': ['s1.b1', 's1.b2'], 'entities': []}]}
    absent = {'status': 'not_found', 'missing_fields': [], 'claims': []}
    calls = _mock_generation_transport(monkeypatch, [
        {'message': {'content': json.dumps(payload, ensure_ascii=False)}},
        {'message': {'content': json.dumps(absent)}},
    ])
    raw = await lean.generate_lean_response(present_plan)
    absent_raw = await lean.generate_lean_response(absent_plan)
    for call in calls:
        prompt = call['messages'][0]['content']
        assert 'combine the matching units into an atomic claim' in prompt
        assert 'If unsupported, use status not_found' in prompt
        units = json.loads(call['messages'][1]['content'])['sources'][0]['units']
        assert [(u['span_id'], u['text']) for u in units] == [('s1.b1', heading), ('s1.b2', row)]
    review = unit_review(True)
    result = await lean.finalize_lean_response(raw, present_plan, review_fn=review)
    assert result.answer and result.grounded
    assert [quote.span_id for quote in review.await_args.args[1].evidence] == ['s1.b1', 's1.b2']
    assert json.loads(absent_raw)['status'] == 'not_found'
    absent_result = await lean.finalize_lean_response(absent_raw, absent_plan, review_fn=unit_review(True))
    assert absent_result.refused


@pytest.mark.asyncio
async def test_truncation_error_code_preserved_over_invalid_schema():
    source = "Some text."
    trace = {"lean_error_code": "lean_output_truncated"}
    p = planned(source)
    result = await finalize_lean_response("", p, trace=trace, review_fn=reviewer(True))
    assert result.rejection_reason == "lean_output_truncated"


def _mock_unit_review_transport(monkeypatch, *, supported: list[bool], entity_mentions: list[list[str]], field_key: str = "rule"):
    captured: list[dict] = []
    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={
            "message": {
                "content": json.dumps({
                    "absence_claims": [],
                    "supported": supported,
                    "field_support": {field_key: [1]} if any(supported) else {field_key: []},
                    "entity_mentions": entity_mentions,
                    "auxiliary_claims": [],
                    "auxiliary_drops": [],
                }, ensure_ascii=False),
            },
        })

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr("app.services.lean_answer.httpx.AsyncClient", lambda **kwargs: real_async_client(transport=transport, **kwargs))
    return captured


@pytest.mark.asyncio
@pytest.mark.parametrize("source,claim,extracted_mentions", [
    (
        "This regulation does not apply to purely personal or household activity with no connection to a professional or commercial activity.",
        "ข้อกำหนดนี้ไม่ใช้บังคับกับการดำเนินการที่เป็นกิจกรรมส่วนตัวหรือกิจกรรมภายในครัวเรือนอย่างแท้จริงและไม่มีส่วนเกี่ยวข้องกับกิจกรรมทางวิชาชีพหรือเชิงพาณิชย์",
        [["กิจกรรมส่วนตัวหรือกิจกรรมภายในครัวเรือนอย่างแท้จริง", "กิจกรรมทางวิชาชีพหรือเชิงพาณิชย์"]],
    ),
    (
        "The coolant valve closes automatically during emergency thermal overload.",
        "วาล์วหล่อเย็นจะปิดอัตโนมัติในกรณีความร้อนเกินฉุกเฉิน",
        [["กรณีความร้อนเกินฉุกเฉิน"]],
    ),
])
async def test_cross_lingual_descriptive_thai_phrase_passes_after_positive_review(
    monkeypatch, source, claim, extracted_mentions,
):
    """CROSS_LINGUAL_COMMON_NOUN_ENTITY_FALSE_POSITIVE: English-only cited quotes exempt positively reviewed descriptive Thai noun phrases."""
    from app.services.answer_spec import RequestedField

    captured = _mock_unit_review_transport(
        monkeypatch, supported=[True], entity_mentions=extracted_mentions,
    )
    p = planned(source, query="หลักเกณฑ์และข้อยกเว้นนี้มีอะไรบ้าง")
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.SCALAR, operation="extract", cardinality="one",
        requested_fields=(RequestedField("rule", "เงื่อนไขและหลักเกณฑ์ที่เกี่ยวข้อง", True),),
    )))
    raw = json.dumps({
        "evidence": [{"source": 1, "span_id": "s1.b1"}],
        "claims": [{"text": claim, "evidence": [1], "entities": []}],
        "status": "answered",
        "missing_fields": [],
    }, ensure_ascii=False)
    trace: dict = {}
    result = await finalize_lean_response(raw, p, trace=trace)

    assert len(captured) == 1
    assert captured[0]["options"]["temperature"] == 0.0
    assert result.answer and claim in result.answer
    assert result.rejection_reason is None


@pytest.mark.asyncio
@pytest.mark.parametrize("source,claim,invented_mention", [
    (
        "This regulation does not apply to purely personal or household activity.",
        "ข้อกำหนดนี้ไม่ใช้บังคับกับบริษัท ออชาร์ด โลจิสติกส์ จำกัด ในกิจกรรมส่วนตัว",
        "บริษัท ออชาร์ด โลจิสติกส์ จำกัด",
    ),
    (
        "The coolant valve closes automatically during emergency thermal overload.",
        "นายกานต์ ใจดี ระบุว่าวาล์วหล่อเย็นจะปิดอัตโนมัติ",
        "นายกานต์ ใจดี",
    ),
    (
        "HBR Holdings recorded emergency overload shutdowns across all berths.",
        "ระบบของ HBRX บันทึกการปิดฉุกเฉินอัตโนมัติ",
        "HBRX",
    ),
    (
        "ประตูคลังสินค้าหมายเลข 2 เปิดระหว่างเวลาทำงานปกติเท่านั้น",
        "ประตูคลังสินค้าจะปิดในกรณีความร้อนเกินฉุกเฉิน",
        "กรณีความร้อนเกินฉุกเฉิน",
    ),
])
async def test_cross_lingual_entity_exemption_still_rejects_invented_names_and_same_language_claims(
    monkeypatch, source, claim, invented_mention,
):
    """Named orgs, people, Latin identifiers, and Thai-source claims must still fail lean_claim_unsupported."""
    from app.services.answer_spec import RequestedField

    captured = _mock_unit_review_transport(
        monkeypatch, supported=[True], entity_mentions=[[invented_mention]],
    )
    p = planned(source, query="ระบบทำงานอย่างไร")
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.SCALAR, operation="extract", cardinality="one",
        requested_fields=(RequestedField("rule", "ข้อมูลการทำงานของระบบ", True),),
    )))
    raw = json.dumps({
        "evidence": [{"source": 1, "span_id": "s1.b1"}],
        "claims": [{"text": claim, "evidence": [1], "entities": []}],
        "status": "answered",
        "missing_fields": [],
    }, ensure_ascii=False)
    result = await finalize_lean_response(raw, p)

    assert len(captured) == 1
    assert result.answer is None
    assert result.rejection_reason == "lean_claim_unsupported"


def _mock_json_review_transport(monkeypatch, *, verdicts_factory):
    captured: list[dict] = []
    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        req_body = json.loads(request.content)
        captured.append({"method": request.method, "url": str(request.url), "body": req_body})
        payload = verdicts_factory(req_body)
        return httpx.Response(200, json={"message": {"content": json.dumps(payload, ensure_ascii=False)}})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "app.services.lean_answer.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=transport, **kwargs),
    )
    return captured


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "doc_name", "parent_id", "shared_text", "first_claim", "second_claim"),
    [
        (
            "In harbor_charter.pdf, compare Article 11 and Article 12.",
            "harbor_charter.pdf",
            "p-harbor-shared",
            (
                "Article 11 Berth Allocation\n"
                "Vessels carrying grain, timber,\n"
                "and refrigerated crates dock at Pier North.\n"
                "Article 12 Pilotage Fees\n"
                "Standard pilotage fee is 1200 THB per transit."
            ),
            "Article 11 applies to grain, timber, and refrigerated crates docking at Pier North.",
            "Article 12 sets the standard pilotage fee at 1200 THB per transit.",
        ),
        (
            "ในคู่มือสวน orchard_manual.pdf ข้อ 4 และ ข้อ 5 กำหนดอะไรบ้าง",
            "orchard_manual.pdf",
            "p-orchard-shared",
            (
                "ข้อ 4 การรดน้ำแปลงต้นกล้า\n"
                "ให้รดน้ำในตอนเช้า และ\n"
                "ช่วงเย็นรวมวันละ 2 ครั้ง\n"
                "ข้อ 5 การใส่ปุ๋ยบำรุง\n"
                "ใส่ปุ๋ยอินทรีย์ทุก 14 วัน"
            ),
            "ข้อ 4 กำหนดให้รดน้ำตอนเช้าและช่วงเย็นรวมวันละ 2 ครั้ง",
            "ข้อ 5 กำหนดให้ใส่ปุ๋ยอินทรีย์ทุก 14 วัน",
        ),
    ],
)
async def test_duplicate_parent_locator_slices_survive_end_to_end_and_deliver_both_claims(
    monkeypatch,
    query: str,
    doc_name: str,
    parent_id: str,
    shared_text: str,
    first_claim: str,
    second_claim: str,
) -> None:
    """DUPLICATE_PARENT_LOCATOR_SLICE_DROP: two locators sharing one parent keep distinct slices through generation & review."""
    from app.services.answer_spec import RequestedField
    from app.services.evidence_ownership import assess_evidence_ownership
    from app.services.lean_retrieval import _ownership_proofs_for_parents
    from app.services.locator_navigation import merge_structural_evidence, navigate_locator_plan
    from app.services.locator_resolver import resolve_locator_plan_against_parents
    from app.services.semantic_query_planner import AuthorizedDocument
    from app.utils.document_structure import build_locator_plan

    parent = RetrievedParentChunk(
        id=parent_id,
        document_id="doc-shared",
        document_name=doc_name,
        ingestion_run_id="run-1",
        chunk_index=0,
        text=shared_text,
        page_start=1,
        page_end=1,
    )
    locator = resolve_locator_plan_against_parents(build_locator_plan(query), [parent])
    navigation = await navigate_locator_plan(
        locator,
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=10_000,
    )
    assert len(navigation.parent_chunks) == 2
    assert navigation.parent_chunks[0].id == navigation.parent_chunks[1].id == parent_id
    assert navigation.parent_chunks[0].structural_slice_id != navigation.parent_chunks[1].structural_slice_id

    merged = merge_structural_evidence(
        RerankedResult(parent_chunks=[], surviving_texts=[]),
        navigation,
        context_budget_chars=10_000,
    )
    assert len(merged.parent_chunks) == 2

    doc = AuthorizedDocument(id="doc-shared", name=doc_name, status="ready", active_ingestion_run_id="run-1")
    spec = AnswerSpecification(
        AnswerShape.RECORD,
        operation="extract",
        cardinality="many",
        scope={"document": doc_name},
        requested_fields=(
            RequestedField("first_rule", "First locator rule", True),
            RequestedField("second_rule", "Second locator rule", True),
        ),
    )
    plan = replace(
        build_query_plan(query),
        answer_spec=spec,
        resolved_documents=(doc,),
        verified_document_ids=("doc-shared",),
        locator_plan=locator,
    )
    proofs = _ownership_proofs_for_parents(
        parents=merged.parent_chunks,
        plan=plan,
        authorized_document_ids=("doc-shared",),
    )
    merged = replace(merged, retrieval_trace={"ownership_proofs_by_parent_id": proofs})
    planned_retrieval = PlannedRetrieval(
        plan=plan,
        transformed_query=fallback_transformed_query(query, "test"),
        query_embedding=[],
        rag_result=merged,
        locator_plan=locator,
        structural_navigation=navigation,
        answer_path="lean",
    )

    bounded = prepare_lean_context(planned_retrieval)
    assert len(bounded.rag_result.parent_chunks) == 2
    assert bounded.rag_result.context_omitted_parent_ids == ()
    assert bounded.rag_result.parent_chunks[0].structural_slice_id != bounded.rag_result.parent_chunks[1].structural_slice_id
    assert second_claim not in bounded.rag_result.parent_chunks[0].text
    assert first_claim not in bounded.rag_result.parent_chunks[1].text

    from app.services.lean_source_spans import catalog_source_spans
    spans = catalog_source_spans(bounded.rag_result.parent_chunks)
    s1_span = next(s["span_id"] for s in spans if s["source"] == 1)
    s2_span = next(s["span_id"] for s in spans if s["source"] == 2)
    raw_draft = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "evidence": [
            {"source": 1, "span_id": s1_span},
            {"source": 2, "span_id": s2_span},
        ],
        "claims": [
            {"text": first_claim, "evidence": [1], "entities": []},
            {"text": second_claim, "evidence": [2], "entities": []},
        ],
    }, ensure_ascii=False)

    captured = _mock_json_review_transport(
        monkeypatch,
        verdicts_factory=lambda _body: {
            "absence_claims": [],
            "supported": [True, True],
            "field_support": {"first_rule": [1], "second_rule": [2]},
            "entity_mentions": [[], []],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        },
    )
    trace: dict = {}
    result = await finalize_lean_response(raw_draft, bounded, trace=trace)

    assert len(captured) == 1
    req = captured[0]
    assert req["method"] == "POST"
    assert req["body"]["options"]["temperature"] == 0.0
    assert "format" in req["body"] and isinstance(req["body"]["format"], dict)
    assert result.rejection_reason is None
    assert result.grounded is True
    assert result.answer is not None
    assert "[1]" in result.answer and "[2]" in result.answer
    assert first_claim in result.answer and second_claim in result.answer

    # Also ensure ownership helper accepts both distinct slices cleanly
    assert assess_evidence_ownership(
        scope=spec.scope,
        document_id="doc-shared",
        document_name=doc_name,
        text_surfaces=(bounded.rag_result.parent_chunks[1].text,),
        query_text=query,
        resolved_document_ids=("doc-shared",),
        verified_document_ids=("doc-shared",),
    ).accepted


@pytest.mark.asyncio
async def test_missing_numeric_span_triggers_single_retry_and_blocks_absent_numbers(monkeypatch) -> None:
    """TABLE_HEADER_AND_UNIT_SPAN_BINDING: Orchard multi-column sibling-span retry vs fabricated number."""
    from app.services.answer_spec import RequestedField
    from app.services.lean_answer import LeanDraft, _missing_numeric_span_retry_instruction, generate_lean_response
    from app.services.lean_source_spans import catalog_source_spans

    orchard_source = (
        "Orchard Irrigation Indicator 1: Target flow is 15 liters per minute.\n\n"
        "Observed peak discharge measured 12 liters per minute in Zone B."
    )
    p = planned(orchard_source, query="What are the target flow and observed peak discharge in Zone B?")
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                AnswerShape.RECORD,
                operation="extract",
                cardinality="one",
                requested_fields=(
                    RequestedField("target_flow", "Target flow", True),
                    RequestedField("observed_flow", "Observed discharge", True),
                ),
            ),
        ),
    )
    spans = catalog_source_spans(p.rag_result.parent_chunks)
    span_target = next(s["span_id"] for s in spans if "15" in orchard_source[s["start"]:s["end"]])
    span_observed = next(s["span_id"] for s in spans if "12" in orchard_source[s["start"]:s["end"]])

    first_bad = json.dumps({
        "status": "answered",
        "evidence": [{"source": 1, "span_id": span_observed}],
        "claims": [{
            "text": "The target flow is 15 liters per minute and observed peak discharge is 12 liters per minute.",
            "evidence": [1],
            "entities": [],
        }],
        "missing_fields": [],
    })
    repaired_good = json.dumps({
        "status": "answered",
        "evidence": [{"source": 1, "span_id": span_target}, {"source": 1, "span_id": span_observed}],
        "claims": [{
            "text": "The target flow is 15 liters per minute and observed peak discharge is 12 liters per minute.",
            "evidence": [1, 2],
            "entities": [],
        }],
        "missing_fields": [],
    })

    responses = [
        {"message": {"content": first_bad}, "done_reason": "stop", "prompt_eval_count": 90, "eval_count": 50},
        {"message": {"content": repaired_good}, "done_reason": "stop", "prompt_eval_count": 110, "eval_count": 60},
    ]
    requests: list[dict] = []
    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        req_json = json.loads(request.content)
        requests.append(req_json)
        if "messages" in req_json and len(req_json["messages"]) > 2 or "claims" in str(req_json["messages"][-1]["content"]):
            # Semantic review request from finalize_lean_response
            if "Numeric/span binding check failed" in str(req_json["messages"][-1]["content"]):
                return httpx.Response(200, json=responses.pop(0))
            if '"evidence"' in str(req_json["messages"][-1]["content"]) and "requested_fields" in str(req_json["messages"][-1]["content"]):
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "content": json.dumps({
                                "absence_claims": [],
                                "supported": [True],
                                "field_support": {"target_flow": [1], "observed_flow": [1]},
                                "entity_mentions": [[]],
                                "auxiliary_claims": [],
                                "auxiliary_drops": [],
                            }),
                        },
                    },
                )
        return httpx.Response(200, json=responses.pop(0))

    monkeypatch.setattr(
        "app.services.lean_answer.httpx.AsyncClient",
        lambda **kw: real_async_client(transport=httpx.MockTransport(handler), **kw),
    )

    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    assert trace.get("lean_retry", {}).get("reason") == "missing_numeric_span"
    assert trace.get("lean_retry", {}).get("recovered") is True
    assert len(requests) == 2
    assert span_target in requests[1]["messages"][-1]["content"]

    final_res = await finalize_lean_response(raw, p)
    assert final_res.rejection_reason is None
    assert final_res.answer and "15" in final_res.answer and "12" in final_res.answer

    # Adversarial: a number absent from ALL spans in the source (99) does NOT trigger sibling-span hint
    fabricated_draft = json.dumps({
        "status": "answered",
        "evidence": [{"source": 1, "span_id": span_observed}],
        "claims": [{
            "text": "The target flow is 99 liters per minute and observed peak discharge is 12 liters per minute.",
            "evidence": [1],
            "entities": [],
        }],
        "missing_fields": [],
    })
    assert _missing_numeric_span_retry_instruction(
        LeanDraft.model_validate_json(fabricated_draft), p, spans
    ) is None
    fab_res = await finalize_lean_response(fabricated_draft, p)
    assert fab_res.answer is None
    assert fab_res.rejection_reason == "lean_unsupported_number"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("thai_source", "en_query", "en_claim", "reviewer_mentions", "accepted"),
    [
        (
            "เจ้าหน้าที่ความปลอดภัยต้องตรวจสอบพื้นที่ทุก 30 วัน",
            "How often must the safety officer inspect the area?",
            "The safety officer must inspect the area every 30 days.",
            [["safety officer"]],
            True,
        ),
        (
            "ผู้ควบคุมข้อมูลต้องแจ้งสำนักงานภายใน 72 ชั่วโมง",
            "Within how many hours must the Data Controller notify the Office?",
            "The Data Controller must notify the Office within 72 hours.",
            [["Data Controller", "Office"]],
            True,
        ),
        (
            "เจ้าหน้าที่ความปลอดภัยต้องตรวจสอบพื้นที่ทุก 30 วัน",
            "Which contractor must inspect the area every 30 days?",
            "Acme Corp must inspect the area every 30 days.",
            [["Acme Corp"]],
            False,
        ),
        (
            "เจ้าหน้าที่ความปลอดภัยต้องตรวจสอบพื้นที่ทุก 30 วัน",
            "Who inspects the area every 30 days?",
            "John Miller inspects the area every 30 days.",
            [["John Miller"]],
            False,
        ),
        (
            "เจ้าหน้าที่ความปลอดภัยต้องตรวจสอบพื้นที่ทุก 30 วัน",
            "Which body inspects the area every 30 days?",
            "The ISO officer inspects the area every 30 days.",
            [["ISO"]],
            False,
        ),
    ],
)
async def test_cross_lingual_english_generic_role_audit_vs_fabricated_entities(
    monkeypatch,
    thai_source: str,
    en_query: str,
    en_claim: str,
    reviewer_mentions: list[list[str]],
    accepted: bool,
) -> None:
    """CROSS_LINGUAL_ENGLISH_ENTITY_AUDIT_FALSE_POSITIVE: generic EN roles pass after positive review while fabricated names/acronyms fail."""
    from app.services.answer_spec import RequestedField

    p = planned(thai_source, query=en_query)
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                AnswerShape.SCALAR,
                operation="extract",
                cardinality="one",
                requested_fields=(RequestedField("rule", "Applicable rule", True),),
            ),
        ),
    )
    raw = json.dumps({
        "status": "answered",
        "evidence": [{"source": 1, "span_id": "s1.b1"}],
        "claims": [{"text": en_claim, "evidence": [1], "entities": []}],
        "missing_fields": [],
    })
    _mock_json_review_transport(
        monkeypatch,
        verdicts_factory=lambda _body: {
            "absence_claims": [],
            "supported": [True],
            "field_support": {"rule": [1]},
            "entity_mentions": reviewer_mentions,
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        },
    )
    trace: dict = {}
    res = await finalize_lean_response(raw, p, trace=trace)
    assert bool(res.answer) is accepted
    if accepted:
        assert res.rejection_reason is None
        assert res.grounded is True
    else:
        assert res.answer is None
        assert res.rejection_reason == "lean_claim_unsupported"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "query", "bad_claim", "clean_claim", "field_desc"),
    [
        (
            "Visitors must wear badges and register at the gate.",
            "What are the visitor entry rules?",
            "Item 1: Visitors must wear badges.",
            "Visitors must wear badges.",
            "Visitor entry rules",
        ),
        (
            "ผู้เข้าชมต้องสวมบัตรประจำตัวและลงทะเบียนที่ทางเข้า",
            "กฎการเข้าชมสำหรับผู้เข้าชมมีอะไรบ้าง?",
            "รายการที่ 1 ผู้เข้าชมต้องสวมบัตรประจำตัว",
            "ผู้เข้าชมต้องสวมบัตรประจำตัว",
            "กฎการเข้าชม",
        ),
        (
            "Visitors must wear badges and register at the gate.",
            "What are the visitor entry rules?",
            "There are 2 requirements: visitors must wear badges and register at the gate.",
            "Visitors must wear badges and register at the gate.",
            "Visitor entry rules",
        ),
        (
            "ผู้เข้าชมต้องสวมบัตรประจำตัวและลงทะเบียนที่ทางเข้า",
            "กฎการเข้าชมสำหรับผู้เข้าชมมีอะไรบ้าง?",
            "มีทั้งหมด 2 เงื่อนไขคือผู้เข้าชมต้องสวมบัตรประจำตัวและลงทะเบียนที่ทางเข้า",
            "ผู้เข้าชมต้องสวมบัตรประจำตัวและลงทะเบียนที่ทางเข้า",
            "กฎการเข้าชม",
        ),
    ],
)
async def test_synthetic_list_numbering_and_unstated_count_trigger_retry_and_recover(
    monkeypatch,
    source: str,
    query: str,
    bad_claim: str,
    clean_claim: str,
    field_desc: str,
) -> None:
    """GENERATOR_SYNTHETIC_NUMBERING_RETRY: synthetic ordinals/unstated counts trigger one retry and deliver when cleared."""
    from app.services.answer_spec import RequestedField
    from app.services.lean_answer import generate_lean_response
    from app.services.lean_source_spans import catalog_source_spans

    p = planned(source, query=query)
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                AnswerShape.RECORD,
                operation="extract",
                cardinality="one",
                requested_fields=(RequestedField("rules", field_desc, True),),
            ),
        ),
    )
    spans = catalog_source_spans(p.rag_result.parent_chunks)
    first_span = spans[0]["span_id"]

    draft_bad = json.dumps({
        "status": "answered",
        "claims": [{"text": bad_claim, "spans": [first_span], "entities": []}],
        "missing_fields": [],
    }, ensure_ascii=False)
    draft_clean = json.dumps({
        "status": "answered",
        "claims": [{"text": clean_claim, "spans": [first_span], "entities": []}],
        "missing_fields": [],
    }, ensure_ascii=False)

    replies = [
        {"message": {"content": draft_bad}, "done_reason": "stop", "prompt_eval_count": 80, "eval_count": 40},
        {"message": {"content": draft_clean}, "done_reason": "stop", "prompt_eval_count": 100, "eval_count": 45},
        {
            "message": {
                "content": json.dumps({
                    "absence_claims": [],
                    "supported": [True],
                    "field_support": {"rules": [1]},
                    "entity_mentions": [[]],
                    "auxiliary_claims": [],
                    "auxiliary_drops": [],
                }),
            },
            "done_reason": "stop",
        },
    ]
    requests: list[dict] = []
    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        req_json = json.loads(request.content)
        requests.append(req_json)
        return httpx.Response(200, json=replies.pop(0))

    monkeypatch.setattr(
        "app.services.lean_answer.httpx.AsyncClient",
        lambda **kw: real_async_client(transport=httpx.MockTransport(handler), **kw),
    )

    gen_trace: dict = {}
    raw = await generate_lean_response(p, trace=gen_trace)
    assert len(requests) == 2
    assert "Use a list marker ONLY when that exact marker appears in the cited span" in requests[0]["messages"][0]["content"]
    assert "Do NOT return status='not_found'" in requests[1]["messages"][-1]["content"]
    assert gen_trace["lean_retry"]["reason"] == "synthetic_list_numbering"
    assert gen_trace["lean_retry"]["recovered"] is True
    assert gen_trace["lean_ollama"][1]["stage"] == "generation_synthetic_numbering_retry"

    final_res = await finalize_lean_response(raw, p, trace=gen_trace)
    assert len(requests) == 3
    assert final_res.rejection_reason is None
    assert final_res.answer and clean_claim in final_res.answer


@pytest.mark.asyncio
async def test_fabricated_content_number_does_not_trigger_synthetic_numbering_retry() -> None:
    """Adversarial: invented content numbers (99) must not match synthetic numbering and still fail closed."""
    from app.services.lean_answer import (
        _check_generation_protocol,
        _missing_numeric_span_retry_instruction,
        _synthetic_numbering_retry_instruction,
        _user_payload,
    )
    from app.services.lean_source_spans import catalog_source_spans

    source = "The target flow is 15 liters per minute in Zone B."
    p = planned(source, query="What is the target flow in Zone B?")
    spans = catalog_source_spans(p.rag_result.parent_chunks)
    fab_raw = json.dumps({
        "status": "answered",
        "claims": [{"text": "The target flow is 99 liters per minute in Zone B.", "spans": [spans[0]["span_id"]], "entities": []}],
        "missing_fields": [],
    })
    fab_proto = _check_generation_protocol(
        fab_raw,
        source_count=len(p.rag_result.parent_chunks),
        request_payload=json.loads(_user_payload(p, p.rag_result.parent_chunks)),
    )
    assert fab_proto.draft is not None
    assert _missing_numeric_span_retry_instruction(fab_proto.draft, p, spans) is None
    assert _synthetic_numbering_retry_instruction(fab_proto.draft, p, spans) is None
    res = await finalize_lean_response(fab_raw, p)
    assert res.answer is None
    assert res.rejection_reason == "lean_unsupported_number"


def test_missing_numeric_span_searches_same_document_sibling_and_isolates_other_documents() -> None:
    """Split same-document sources suggest sibling spans; different documents remain isolated."""
    from app.services.lean_answer import (
        _check_generation_protocol,
        _missing_numeric_span_retry_instruction,
        _user_payload,
    )
    from app.services.lean_source_spans import catalog_source_spans

    same_doc = planned(
        "Section 2: Orchard valve nominal diameter is listed below.",
        "Measured pressure rating for Orchard valve is 48 bar.",
        query="What is the Orchard valve pressure rating?",
    )
    same_doc_parents = [
        replace(parent, document_id="doc-shared")
        for parent in same_doc.rag_result.parent_chunks
    ]
    same_doc = replace(same_doc, rag_result=replace(same_doc.rag_result, parent_chunks=same_doc_parents))
    same_spans = catalog_source_spans(same_doc_parents)
    s1_span = next(s["span_id"] for s in same_spans if s["source"] == 1)
    s2_span = next(s["span_id"] for s in same_spans if s["source"] == 2)
    same_raw = json.dumps({
        "status": "answered",
        "claims": [{"text": "Measured pressure rating for Orchard valve is 48 bar.", "spans": [s1_span], "entities": []}],
        "missing_fields": [],
    })
    same_proto = _check_generation_protocol(
        same_raw,
        source_count=len(same_doc_parents),
        request_payload=json.loads(_user_payload(same_doc, same_doc_parents)),
    )
    assert same_proto.draft is not None
    hint = _missing_numeric_span_retry_instruction(same_proto.draft, same_doc, same_spans)
    assert hint is not None and s2_span in hint and "of the same document" in hint
    assert "Do NOT return status='not_found'" in hint

    diff_doc = planned(
        "Section 2: Orchard valve nominal diameter is listed below.",
        "Measured pressure rating for Harbor valve is 48 bar.",
        query="What is the Orchard valve pressure rating?",
    )
    diff_spans = catalog_source_spans(diff_doc.rag_result.parent_chunks)
    d1_span = next(s["span_id"] for s in diff_spans if s["source"] == 1)
    diff_raw = json.dumps({
        "status": "answered",
        "claims": [{"text": "Measured pressure rating for Orchard valve is 48 bar.", "spans": [d1_span], "entities": []}],
        "missing_fields": [],
    })
    diff_proto = _check_generation_protocol(
        diff_raw,
        source_count=len(diff_doc.rag_result.parent_chunks),
        request_payload=json.loads(_user_payload(diff_doc, diff_doc.rag_result.parent_chunks)),
    )
    assert diff_proto.draft is not None
    assert _missing_numeric_span_retry_instruction(diff_proto.draft, diff_doc, diff_spans) is None


@pytest.mark.asyncio
async def test_anti_panic_fallback_recovers_only_when_original_draft_has_passing_claim(monkeypatch) -> None:
    """Retry returning status='not_found' keeps valid partial claims from original draft, never wholly invalid drafts."""
    from app.services.answer_spec import RequestedField
    from app.services.lean_answer import generate_lean_response
    from app.services.lean_source_spans import catalog_source_spans

    source = "- Visitors must wear badges\n\n- Visitors must register at the gate"
    p = planned(source, query="What are the visitor rules?")
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                AnswerShape.RECORD,
                operation="extract",
                cardinality="one",
                requested_fields=(RequestedField("rules", "Visitor rules", True),),
            ),
        ),
    )
    spans = catalog_source_spans(p.rag_result.parent_chunks)
    s_badge = spans[0]["span_id"]
    s_gate = spans[1]["span_id"]

    mixed_draft = json.dumps({
        "status": "answered",
        "claims": [
            {"text": "Visitors must wear badges", "spans": [s_badge], "entities": []},
            {"text": "Item 1: Visitors must register at the gate", "spans": [s_gate], "entities": []},
        ],
        "missing_fields": [],
    })
    all_bad_draft = json.dumps({
        "status": "answered",
        "claims": [
            {"text": "Item 1: Visitors must wear badges", "spans": [s_badge], "entities": []},
        ],
        "missing_fields": [],
    })
    panic_not_found = json.dumps({"status": "not_found", "claims": [], "missing_fields": []})
    review_ok = json.dumps({
        "absence_claims": [],
        "absence_drops": [],
        "supported": [True],
        "field_support": {"rules": [1]},
        "entity_mentions": [[]],
        "auxiliary_claims": [],
        "auxiliary_drops": [],
    })

    # Positive anti-panic: mixed draft (1 valid + 1 synthetic) falls back safely and finalizes valid claim
    replies_pos = [
        {"message": {"content": mixed_draft}, "done_reason": "stop"},
        {"message": {"content": panic_not_found}, "done_reason": "stop"},
        {"message": {"content": review_ok}, "done_reason": "stop"},
    ]
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "app.services.lean_answer.httpx.AsyncClient",
        lambda **kw: real_async_client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=replies_pos.pop(0))), **kw),
    )
    trace_pos: dict = {}
    raw_pos = await generate_lean_response(p, trace=trace_pos)
    assert trace_pos["lean_retry"]["reason"] == "synthetic_list_numbering"
    assert trace_pos["lean_retry"]["recovered"] is False
    assert trace_pos["lean_retry"]["fallback_from_not_found"] is True
    res_pos = await finalize_lean_response(raw_pos, p, trace=trace_pos)
    assert res_pos.answer and "Visitors must wear badges" in res_pos.answer
    assert "register at the gate" not in res_pos.answer
    assert res_pos.dropped == (("Item 1: Visitors must register at the gate", "unsupported_number"),)

    # Adversarial anti-panic: 0 passing claims in original draft -> keeps not_found
    replies_adv = [
        {"message": {"content": all_bad_draft}, "done_reason": "stop"},
        {"message": {"content": panic_not_found}, "done_reason": "stop"},
    ]
    monkeypatch.setattr(
        "app.services.lean_answer.httpx.AsyncClient",
        lambda **kw: real_async_client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=replies_adv.pop(0))), **kw),
    )
    trace_adv: dict = {}
    raw_adv = await generate_lean_response(p, trace=trace_adv)
    assert trace_adv["lean_retry"]["recovered"] is True
    assert "fallback_from_not_found" not in trace_adv["lean_retry"]
    res_adv = await finalize_lean_response(raw_adv, p, trace=trace_adv)
    assert res_adv.refused is True and res_adv.answer is None


@pytest.mark.asyncio
async def test_precision_shield_e2e_mock_transport_reviewer_contract_and_negative_retry(monkeypatch) -> None:
    """E2E production-path MockTransport test for reviewer anti-fabrication prompt, entity audit, adversarial rejections, and negative retry recovery."""
    from app.services.answer_spec import RequestedField
    from app.services.lean_answer import _unsupported_negative_retry_instruction, generate_lean_response
    from app.services.lean_source_spans import catalog_source_spans

    # 1. Threshold claim failing unsupported_number does NOT trigger negative-retry refusal path.
    th_src = "อัตราค่าธรรมเนียมต่อปีต้องไม่เกิน 500 บาท"
    p_thresh = planned(th_src, query="ค่าธรรมเนียมไม่เกินกี่บาท")
    spans_th = catalog_source_spans(p_thresh.rag_result.parent_chunks)
    bad_num_draft = json.dumps({
        "status": "answered",
        "claims": [{"text": "อัตราค่าธรรมเนียมต่อปีต้องไม่เกิน 900 บาท", "spans": [spans_th[0]["span_id"]], "entities": []}],
        "missing_fields": [],
    }, ensure_ascii=False)
    from app.services.lean_verification import LeanDraft, normalize_span_payload
    normalized_th = LeanDraft.model_validate(normalize_span_payload(json.loads(bad_num_draft), spans_th))
    assert _unsupported_negative_retry_instruction(normalized_th, p_thresh, spans_th, "Thai") is None

    # 2. E2E httpx.MockTransport verification capturing outbound request, schema, prompt contract, and cross-lingual generic entity audit.
    src_en = "Subsidiary board approved the standby cooling valve mechanism on 10 March."
    p_req = planned(src_en, query="บอร์ดอนุมัติกลไกใด")
    p_req = replace(
        p_req,
        plan=replace(
            p_req.plan,
            answer_spec=AnswerSpecification(
                AnswerShape.RECORD,
                operation="extract",
                cardinality="one",
                requested_fields=(RequestedField("policy", "Approved cooling valve mechanism", True),),
            ),
        ),
    )
    spans_req = catalog_source_spans(p_req.rag_result.parent_chunks)
    sid_req = spans_req[0]["span_id"]
    raw_ok_draft = json.dumps({
        "status": "answered",
        "claims": [{"text": "บริษัทย่อยอนุมัติกลไกควบคุมวาล์วหล่อเย็นสำรอง", "spans": [sid_req], "entities": []}],
        "missing_fields": [],
    }, ensure_ascii=False)

    captured_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append({"method": request.method, "url": str(request.url), "body": body})
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps({
                        "supported": [True],
                        "absence_claims": [],
                        "entity_mentions": [["กลไกควบคุมวาล์วหล่อเย็นสำรอง"]],
                        "field_support": {"policy": [1]},
                        "auxiliary_claims": [],
                    }, ensure_ascii=False),
                },
                "done_reason": "stop",
            },
        )

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "app.services.lean_answer.httpx.AsyncClient",
        lambda **kw: real_async_client(transport=httpx.MockTransport(handler), **kw),
    )
    res_ok = await finalize_lean_response(raw_ok_draft, p_req)
    assert res_ok.answer and "กลไกควบคุมวาล์วหล่อเย็นสำรอง" in res_ok.answer
    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req["method"] == "POST" and req["url"].endswith("/api/chat")
    assert req["body"]["options"]["temperature"] == 0.0
    assert req["body"]["options"]["num_ctx"] > 0
    assert "format" in req["body"] and "properties" in req["body"]["format"]
    sys_prompt = req["body"]["messages"][0]["content"]
    assert "(a) appends ANY unretrieved sub-item" in sys_prompt
    assert "(b) conflates distinct entities" in sys_prompt
    assert "(c) inverts causality" in sys_prompt
    assert "shall not apply to" in sys_prompt
    user_payload = json.loads(req["body"]["messages"][1]["content"])
    assert user_payload["request"]["answer_specification"]["requested_fields"][0]["description"] == "Approved cooling valve mechanism"
    assert len(user_payload["draft"]["evidence"]) == 1

    # 3. Adversarial MockTransport checks: HTTP 500, malformed JSON, wrong nested types, out-of-bounds auxiliary, conflicting field/aux.
    for bad_response in [
        httpx.Response(500, text="upstream error"),
        httpx.Response(200, json={"message": {"content": "{bad json"}, "done_reason": "stop"}),
        httpx.Response(200, json={"message": {"content": json.dumps({
            "supported": [True], "absence_claims": [], "entity_mentions": 123,
            "field_support": {"policy": [1]}, "auxiliary_claims": [],
        })}, "done_reason": "stop"}),
        httpx.Response(200, json={"message": {"content": json.dumps({
            "supported": [True], "absence_claims": [], "entity_mentions": [[]],
            "field_support": {"policy": [1]}, "auxiliary_claims": [99],
        })}, "done_reason": "stop"}),
        httpx.Response(200, json={"message": {"content": json.dumps({
            "supported": [True], "absence_claims": [], "entity_mentions": [[]],
            "field_support": {"policy": [1]}, "auxiliary_claims": [1],
        })}, "done_reason": "stop"}),
    ]:
        monkeypatch.setattr(
            "app.services.lean_answer.httpx.AsyncClient",
            lambda resp=bad_response, **kw: real_async_client(transport=httpx.MockTransport(lambda _r, r=resp: r), **kw),
        )
        bad_res = await finalize_lean_response(raw_ok_draft, p_req)
        assert bad_res.answer is None
        assert bad_res.rejection_reason in {"lean_support_review_failed", "lean_review_malformed_response"}

    # 4. Negative retry anti-panic fallback: mixed positive + unsupported negative claim falls back from panic not_found to valid claim.
    neg_src = "- Operators must log pressure daily\n\n- Emergency vents stay closed during testing"
    p_neg = planned(neg_src, query="What are the operator logging rules?")
    p_neg = replace(
        p_neg,
        plan=replace(
            p_neg.plan,
            answer_spec=AnswerSpecification(
                AnswerShape.RECORD,
                operation="extract",
                cardinality="one",
                requested_fields=(RequestedField("rules", "Operator rules", True),),
            ),
        ),
    )
    sp_neg = catalog_source_spans(p_neg.rag_result.parent_chunks)
    mixed_neg_draft = json.dumps({
        "status": "answered",
        "claims": [
            {"text": "Operators must log pressure daily", "spans": [sp_neg[0]["span_id"]], "entities": []},
            {"text": "Operators need not obtain special clearance on weekends", "spans": [sp_neg[1]["span_id"]], "entities": []},
        ],
        "missing_fields": [],
    })
    panic_nf = json.dumps({"status": "not_found", "claims": [], "missing_fields": []})
    rev_neg_ok = json.dumps({
        "absence_claims": [], "absence_drops": [], "supported": [True],
        "field_support": {"rules": [1]}, "entity_mentions": [[]], "auxiliary_claims": [], "auxiliary_drops": [],
    })
    seq_replies = [
        {"message": {"content": mixed_neg_draft}, "done_reason": "stop"},
        {"message": {"content": panic_nf}, "done_reason": "stop"},
        {"message": {"content": rev_neg_ok}, "done_reason": "stop"},
    ]
    monkeypatch.setattr(
        "app.services.lean_answer.httpx.AsyncClient",
        lambda **kw: real_async_client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=seq_replies.pop(0))), **kw),
    )
    trace_neg: dict = {}
    raw_neg = await generate_lean_response(p_neg, trace=trace_neg)
    assert trace_neg["lean_retry"]["reason"] == "unsupported_negative_claim"
    assert trace_neg["lean_retry"]["fallback_from_not_found"] is True
    res_neg = await finalize_lean_response(raw_neg, p_neg, trace=trace_neg)
    assert res_neg.answer and "Operators must log pressure daily" in res_neg.answer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("en_source", "th_query", "th_claim", "reviewer_mentions", "accepted"),
    [
        (
            "Thermal shutoff activates when line pressure sensors exceed 14 bar.",
            "ระบบตัดความร้อนทำงานเมื่อใด",
            "ระบบตัดความร้อนทำงานเมื่อเซนเซอร์วัดแรงดันท่อตรวจพบค่าเกิน 14 บาร์",
            [["เซนเซอร์วัดแรงดันท่อ"]],
            True,
        ),
        (
            "Main temperature controller resets after cooling cycles complete.",
            "ตัวควบคุมอุณหภูมิทำงานอย่างไร",
            "เครื่องควบคุมอุณหภูมิหลักจะรีเซ็ตหลังจบรอบการหล่อเย็น",
            [["เครื่องควบคุมอุณหภูมิหลัก"]],
            True,
        ),
        (
            "Main temperature controller resets after cooling cycles complete.",
            "บริษัทใดผลิตตัวควบคุมอุณหภูมิ",
            "บริษัท ออร์ชาร์ด เป็นผู้ควบคุมเครื่องควบคุมอุณหภูมิหลัก",
            [["บริษัท ออร์ชาร์ด"]],
            False,
        ),
        (
            "Main temperature controller resets after cooling cycles complete.",
            "บริษัทใดผลิตตัวควบคุมอุณหภูมิ",
            "บมจ. ท่าเรือเหนือ ใช้เครื่องควบคุมอุณหภูมิหลัก",
            [["บมจ. ท่าเรือเหนือ"]],
            False,
        ),
        (
            "Main temperature controller resets after cooling cycles complete.",
            "ใครเป็นผู้ตรวจเครื่องควบคุมอุณหภูมิ",
            "นายสมชาย ใจดี ตรวจเครื่องควบคุมอุณหภูมิหลัก",
            [["นายสมชาย ใจดี"]],
            False,
        ),
        (
            "Main temperature controller resets after cooling cycles complete.",
            "ใช้มาตรฐานใด",
            "เครื่องควบคุมอุณหภูมิหลักใช้มาตรฐาน ASTM",
            [["ASTM"]],
            False,
        ),
    ],
)
async def test_cross_lingual_thai_technical_phrases_pass_while_fabricated_orgs_and_acronyms_fail(
    monkeypatch,
    en_source: str,
    th_query: str,
    th_claim: str,
    reviewer_mentions: list[list[str]],
    accepted: bool,
) -> None:
    """CROSS_LINGUAL_THAI_TECHNICAL_ENTITY_AUDIT_FALSE_DROP: technical Thai phrases pass after review while fabricated proper orgs/persons/acronyms fail."""
    from app.services.answer_spec import RequestedField

    p = planned(en_source, query=th_query)
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                AnswerShape.SCALAR,
                operation="extract",
                cardinality="one",
                requested_fields=(RequestedField("rule", "Applicable technical rule", True),),
            ),
        ),
    )
    raw = json.dumps({
        "status": "answered",
        "evidence": [{"source": 1, "span_id": "s1.b1"}],
        "claims": [{"text": th_claim, "evidence": [1], "entities": []}],
        "missing_fields": [],
    }, ensure_ascii=False)
    captured_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_prompts.append(body["messages"][0]["content"])
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps({
                        "absence_claims": [],
                        "supported": [True],
                        "field_support": {"rule": [1]},
                        "entity_mentions": reviewer_mentions,
                        "auxiliary_claims": [],
                        "auxiliary_drops": [],
                    }, ensure_ascii=False),
                },
                "done_reason": "stop",
            },
        )

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "app.services.lean_answer.httpx.AsyncClient",
        lambda **kw: real_async_client(transport=httpx.MockTransport(handler), **kw),
    )
    trace: dict = {}
    res = await finalize_lean_response(raw, p, trace=trace)
    assert len(captured_prompts) == 1
    assert "technical components/devices/sensors" in captured_prompts[0]
    assert bool(res.answer) is accepted
    if accepted:
        assert res.rejection_reason is None
        assert res.grounded is True
    else:
        assert res.answer is None
        assert res.rejection_reason == "lean_claim_unsupported"



