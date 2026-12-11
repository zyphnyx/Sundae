"""TABLE_MEASURE_UNIT_CITATION: independent nursery and freight tables."""
import json

import pytest

from app.services import lean_answer as lean
from app.services.lean_source_spans import catalog_source_spans
from app.services.lean_verification import LeanDraft, check_claim, normalize_span_payload, resolve_evidence_spans
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport
from tests.test_lean_unit_citations import unit_review


EXAMPLES = [
    ("Nursery", 2526, "Q1/26", "37.2", "พันลิตร"),
    ("Freight", 2554, "Q4/54", "4.5", "ล้านกรัม"),
]


def table_plan(subject, year, period, amount, unit):
    heading = f"Year {year}; measurement unit: {unit}."
    row = f"[Table row p1.t1.r1]\nSubject: {subject}\nOutput / {period}: {amount}\n[/Table row p1.t1.r1]"
    p = planned(heading + "\n\n" + row,
                query=f"What was {subject} output in quarter {period[1]} of year {year}?")
    claim = f"{subject} output in quarter {period[1]} of year {year} was {amount} {unit}."
    return p, heading, row, claim


def table_payload(claim, *, heading=True):
    return json.dumps({"status": "answered", "missing_fields": [],
        "evidence": ([{"source": 1, "span_id": "s1.b1"}] if heading else [])
                    + [{"source": 1, "span_id": "s1.b2"}],
        "claims": [{"text": claim, "evidence": [1, 2] if heading else [1], "entities": []}]})


@pytest.mark.asyncio
@pytest.mark.parametrize("example", EXAMPLES)
async def test_generation_links_unit_heading_and_row_from_same_parent(monkeypatch, example):
    p, heading, row, claim = table_plan(*example)
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": table_payload(claim)}}])
    raw = await lean.generate_lean_response(p)
    prompt = calls[0]["messages"][0]["content"]
    assert "at most ONE unit per cited source" not in prompt
    assert "measurement unit or scaling factor" in prompt
    assert '"spans":["s1.b1"]' in prompt
    assert "Cite every unit necessary" in prompt
    review = unit_review(True)
    result = await lean.finalize_lean_response(raw, p, review_fn=review)
    assert result.answer and claim in result.answer and result.grounded
    assert [q.quote for q in review.await_args.args[1].evidence] == [heading, row]
    review.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("example", EXAMPLES)
async def test_uncited_unit_heading_cannot_supply_scale_number(example):
    p, _, _, claim = table_plan(*example)
    review = unit_review(True)
    result = await lean.finalize_lean_response(table_payload(claim, heading=False), p, review_fn=review)
    assert result.answer is None and result.rejection_reason == "lean_unsupported_number"
    review.assert_not_awaited()


@pytest.mark.parametrize('table', [
    '[Table column p1.t1.c1]\nNursery\n[/Table column p1.t1.c1]',
    '[Table column 1]\nFreight\n[/Table column 1]',
    '| Depot | Output |\n|---|---|\n| West | 18 |',
])
def test_generation_selects_table_prompt_for_column_formatted_tables(table):
    prompt = lean._generation_prompt(planned(table))
    assert prompt.startswith(lean._TABLE_GENERATION_PROMPT)
    assert 'measurement unit or scaling factor' in prompt


@pytest.mark.parametrize('subject,period,amount,unit', [
    ('Nursery', 'spring', '23.7', 'litres'),
    ('Freight', 'autumn', '81.6', 'tonnes'),
])
def test_multi_span_table_citation_validates_cleanly(subject, period, amount, unit):
    source = (f'Measurement unit: {unit}.\n\n'
              f'[Table column p1.t1.c1]\nEntity: {subject}\n[/Table column p1.t1.c1]\n\n'
              f'[Table column p1.t1.c3]\nOutput / {period}: {amount}\n[/Table column p1.t1.c3]')
    p = planned(source, query=f'What was {subject} output in {period}?')
    spans = catalog_source_spans(p.rag_result.parent_chunks)
    assert len(spans) == 3
    raw = {'claims': [{'text': f'{subject} output in {period} was {amount} {unit}.',
                      'entities': [subject], 'spans': [span['span_id'] for span in spans]}],
           'status': 'answered', 'missing_fields': []}
    draft = LeanDraft.model_validate(normalize_span_payload(raw, spans))
    draft, valid = resolve_evidence_spans(draft, spans, {1: source}, stage='test')
    checked, reason = check_claim(draft.claims[0], draft, valid, p.rag_result.parent_chunks,
                                  set(), p.plan.standalone_query)
    assert checked is not None and reason is None
    # Entity text alone cannot establish the numeric value, even when the
    # omitted value appears elsewhere in the same retrieved parent.
    under_cited = draft.claims[0].model_copy(update={'evidence': [2]})
    checked, reason = check_claim(under_cited, draft, valid, p.rag_result.parent_chunks,
                                  set(), p.plan.standalone_query)
    assert checked is None and reason == 'unsupported_number'


@pytest.mark.asyncio
async def test_scalar_table_value_is_partial_when_measurement_unit_is_rejected():
    source = (
        "Financial Unit: Million Baht\n\n"
        "[Table row p1.t1.r1]\n"
        "Business: Robotics Lab\n"
        "Revenue / Q3: 500.00\n"
        "[/Table row p1.t1.r1]"
    )
    p = planned(source, query="What was Robotics Lab revenue in Q3?")
    from dataclasses import replace
    from app.services.answer_spec import AnswerSpecification, AnswerShape, RequestedField
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.SCALAR, operation="lookup",
        requested_fields=(RequestedField("revenue", "Robotics Lab revenue", required=True),),
        scope={"subject": "Robotics Lab"}
    )))
    spans = catalog_source_spans(p.rag_result.parent_chunks)
    raw = {
        "claims": [
            {"text": "500.00", "entities": ["Robotics Lab"], "spans": [spans[1]["span_id"]]},
            {"text": "Million Baht", "entities": [], "spans": [spans[0]["span_id"]]},
        ],
        "status": "answered",
        "missing_fields": [],
    }

    async def mock_review(planned_q, draft):
        from app.services.lean_answer import SupportReview
        return SupportReview(
            supported=[True, False],
            entities_complete=[True, False],
            field_support={"revenue": [1]},
        )

    result = await lean.finalize_lean_response(json.dumps(raw), p, review_fn=mock_review)
    assert result.answer is not None
    assert "- 500.00 [1]" in result.answer
    assert "ข้อจำกัดของข้อมูล" not in result.answer
    # Dropping the measurement unit is substantive; a value alone must not
    # silently become a complete value-and-unit answer.
    assert "Limitation:" in result.answer
    assert result.partial
    assert result.query_satisfied
    assert not result.scope_complete


@pytest.mark.asyncio
async def test_intra_parent_sibling_span_recovers_missing_numbers_from_heading_citation():
    source = (
        "Water Quality Inspection Standards for Storage Tanks\n\n"
        "Facility operators maintain written inspection logs.\n\n"
        "Maximum turbidity limit for treated water in storage tanks is 5 NTU and pH range is 6.5 to 8.5."
    )
    p = planned(source, query="What are the turbidity and pH limits for storage tanks?")
    claim = (
        "Under Water Quality Inspection Standards for Storage Tanks, "
        "the maximum turbidity limit is 5 NTU and the pH range is 6.5 to 8.5."
    )
    raw = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{"text": claim, "spans": ["s1.b1"], "entities": []}],
    })
    trace: dict = {}
    review = unit_review(True)
    result = await lean.finalize_lean_response(raw, p, review_fn=review, trace=trace)
    assert result.answer is not None and claim in result.answer
    assert result.rejection_reason is None
    assert any(link["span_id"] == "s1.b3" for link in trace.get("lean_sibling_heading_links", []))
    review.assert_awaited_once()


@pytest.mark.asyncio
async def test_intra_parent_sibling_span_recovers_upstream_and_downstream_numbers():
    source = (
        "เกณฑ์คุณภาพน้ำทิ้งประจำอาคารทดลอง ปี 2566\n\n"
        "ผู้ดูแลระบบบำบัดบันทึกผลตรวจวัดประจำเดือนทุกเดือน\n\n"
        "ค่าความชื้นสัมพัทธ์ในห้องเก็บเมล็ดพันธุ์ต้องอยู่ระหว่าง 60 ถึง 75 เปอร์เซ็นต์\n\n"
        "ค่าความนำไฟฟ้าของสารละลายต้องมีค่าไม่ต่ำกว่า 120 ไมโครซีเมนส์"
    )
    p = planned(source, query="เกณฑ์ความชื้นสัมพัทธ์และการบันทึกผลตรวจวัดเป็นอย่างไร?")
    claim = (
        "เกณฑ์คุณภาพน้ำทิ้งประจำอาคารทดลอง ปี 2566 กำหนดว่าผู้ดูแลระบบบำบัดบันทึกผลตรวจวัดประจำเดือน "
        "และความชื้นสัมพัทธ์ในห้องเก็บเมล็ดพันธุ์ต้องอยู่ระหว่าง 60 ถึง 75 เปอร์เซ็นต์"
    )
    raw = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{"text": claim, "spans": ["s1.b2"], "entities": []}],
    }, ensure_ascii=False)
    trace: dict = {}
    review = unit_review(True)
    result = await lean.finalize_lean_response(raw, p, review_fn=review, trace=trace)
    assert result.answer is not None and "60" in result.answer and "75" in result.answer
    assert result.rejection_reason is None
    linked_ids = {link["span_id"] for link in trace.get("lean_sibling_heading_links", [])}
    assert {"s1.b1", "s1.b3"}.issubset(linked_ids)
    review.assert_awaited_once()


@pytest.mark.asyncio
async def test_intra_parent_sibling_span_recovers_when_cited_span_has_unbalanced_delimiter(monkeypatch):
    """Unclosed parenthesis on a cited heading/span must not block sibling numeric recovery."""
    import httpx

    heading = "(1) แนวทางการบำรุงรักษาตู้เพาะเลี้ยงสาหร่าย (ปรับปรุงล่าสุด ปี 2565"
    middle = "(2) เจ้าหน้าที่ตรวจเช็กความสะอาดของกระจกหน้าตู้เป็นประจำ"
    body = "(3) ระดับความเค็มของน้ำสำหรับตู้เพาะเลี้ยงสาหร่ายกำหนดไว้ที่ 28 ถึง 34 ส่วนในพันส่วน"
    p = planned(f"{heading}\n\n{middle}\n\n{body}", query="ความเค็มของน้ำในตู้เพาะเลี้ยงสาหร่ายต้องอยู่ในช่วงเท่าใด?")
    claim = "แนวทางการบำรุงรักษาตู้เพาะเลี้ยงสาหร่ายระบุว่าความเค็มของน้ำในตู้เพาะเลี้ยงสาหร่ายอยู่ระหว่าง 28 ถึง 34 ส่วนในพันส่วน"
    raw = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{"text": claim, "spans": ["s1.b1"], "entities": []}],
    }, ensure_ascii=False)

    captured_requests: list[tuple[str, str, dict]] = []
    real_async_client = httpx.AsyncClient

    def handler(req: httpx.Request) -> httpx.Response:
        body_json = json.loads(req.content.decode("utf-8"))
        captured_requests.append((req.method, str(req.url), body_json))
        return httpx.Response(200, json={"message": {"content": json.dumps({
            "absence_claims": [],
            "supported": [True],
            "entities_complete": [True],
            "entity_mentions": [[]],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        })}})

    monkeypatch.setattr(lean.httpx, "AsyncClient", lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler), **kwargs))
    trace: dict = {}
    result = await lean.finalize_lean_response(raw, p, trace=trace)
    assert result.answer is not None and "28" in result.answer and "34" in result.answer
    assert result.rejection_reason is None
    assert len(captured_requests) == 1
    method, _url, req_body = captured_requests[0]
    assert method == "POST"
    assert isinstance(req_body.get("format"), dict) and req_body["format"].get("type") == "object"
    assert req_body["options"]["temperature"] == 0.0
    user_payload = json.loads(req_body["messages"][-1]["content"])
    assert len(user_payload["draft"]["evidence"]) == 2
    assert len(user_payload["claim_evidence"][0]["evidence"]) == 2
    assert any(link["span_id"] == "s1.b3" for link in trace.get("lean_sibling_heading_links", []))

    # Negative control: true dangling grammatical complement still blocks non-adjacent sibling numeric linking.
    dangling_heading = "(1) แนวทางการบำรุงรักษาตู้เพาะเลี้ยงสาหร่ายและ"
    p_neg = planned(f"{dangling_heading}\n\n{middle}\n\n{body}", query="ความเค็มของน้ำในตู้เพาะเลี้ยงสาหร่ายต้องอยู่ในช่วงเท่าใด?")
    captured_requests.clear()
    neg_result = await lean.finalize_lean_response(raw, p_neg)
    assert neg_result.answer is None
    assert neg_result.rejection_reason == "lean_unsupported_number"
    assert captured_requests == []


@pytest.mark.asyncio
async def test_intra_parent_sibling_span_links_matching_negative_constraint_body_from_affirmative_heading(monkeypatch):
    """A negative claim citing an affirmative heading may link a matching negative numeric body span."""
    import httpx

    heading = "(1) แนวทางการบำรุงรักษาตู้เพาะเลี้ยงสาหร่ายประจำอาคารวิจัย ปี 2566"
    middle = "(2) เจ้าหน้าที่ตรวจเช็กความสะอาดของกระจกหน้าตู้เป็นประจำทุกวัน"
    body = "(3) ระบบกรองน้ำในตู้เพาะเลี้ยงสาหร่ายต้องเติมเกลือไม่เกิน 18 กรัมต่อลิตร."
    p = planned(f"{heading}\n\n{middle}\n\n{body}", query="ปริมาณเกลือสูงสุดสำหรับระบบกรองน้ำในตู้เพาะเลี้ยงสาหร่ายเป็นเท่าใด?")
    neg_claim = "แนวทางการบำรุงรักษาตู้เพาะเลี้ยงสาหร่ายกำหนดให้ระบบกรองน้ำในตู้เพาะเลี้ยงสาหร่ายต้องเติมเกลือไม่เกิน 18 กรัมต่อลิตร"
    raw = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{"text": neg_claim, "spans": ["s1.b1"], "entities": []}],
    }, ensure_ascii=False)

    captured_requests: list[tuple[str, dict]] = []
    real_async_client = httpx.AsyncClient

    def handler(req: httpx.Request) -> httpx.Response:
        body_json = json.loads(req.content.decode("utf-8"))
        captured_requests.append((req.method, body_json))
        return httpx.Response(200, json={"message": {"content": json.dumps({
            "absence_claims": [],
            "supported": [True],
            "entities_complete": [True],
            "entity_mentions": [[]],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        })}})

    monkeypatch.setattr(lean.httpx, "AsyncClient", lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler), **kwargs))
    trace: dict = {}
    result = await lean.finalize_lean_response(raw, p, trace=trace)
    assert result.answer is not None and "18" in result.answer
    assert result.rejection_reason is None
    assert len(captured_requests) == 1
    assert captured_requests[0][0] == "POST"
    assert captured_requests[0][1]["options"]["temperature"] == 0.0
    user_payload = json.loads(captured_requests[0][1]["messages"][-1]["content"])
    assert len(user_payload["draft"]["evidence"]) == 2
    assert len(user_payload["claim_evidence"][0]["evidence"]) == 2
    assert any(link["span_id"] == "s1.b3" for link in trace.get("lean_sibling_heading_links", []))

    # Negative control: an affirmative claim citing an affirmative heading cannot pull a negative body span.
    aff_claim = "แนวทางการบำรุงรักษาตู้เพาะเลี้ยงสาหร่ายกำหนดให้ระบบกรองน้ำในตู้เพาะเลี้ยงสาหร่ายต้องเติมเกลือจำนวน 18 กรัมต่อลิตร"
    raw_aff = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{"text": aff_claim, "spans": ["s1.b1"], "entities": []}],
    }, ensure_ascii=False)
    captured_requests.clear()
    neg_result = await lean.finalize_lean_response(raw_aff, p)
    assert neg_result.answer is None
    assert neg_result.rejection_reason == "lean_unsupported_number"
    assert captured_requests == []



