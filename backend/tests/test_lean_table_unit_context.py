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
    assert prompt == lean._TABLE_GENERATION_PROMPT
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

