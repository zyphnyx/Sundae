"""TABLE_MEASURE_UNIT_CITATION: independent nursery and freight tables."""
import json

import pytest

from app.services import lean_answer as lean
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
