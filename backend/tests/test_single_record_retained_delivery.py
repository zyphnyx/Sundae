"""SUPPLEMENTARY_CLAIM_DROP_ON_SATISFIED_SINGLE_RECORD: synthetic inventories."""
from dataclasses import replace
import json

import pytest

from app.services import lean_answer as lean
from tests.test_field_scope_completeness import setup, review


@pytest.mark.asyncio
@pytest.mark.parametrize('source,extra', [
    ('Inspection is on Monday.', 'The depot charges 83 credits.'),
    ('Inspection is on Tuesday.', 'The nursery receives 91 trays.'),
])
async def test_satisfied_record_survives_supplementary_numeric_drop(source, extra):
    p, raw = setup(source, [source, extra], allow_partial=False)
    verdict = review([True], [1])
    result = await lean.finalize_lean_response(raw, p, review_fn=verdict)
    assert result.answer and source in result.answer and extra not in result.answer
    assert result.partial and result.query_satisfied and not result.scope_complete
    assert 'part of the answer could not be verified' in result.answer
    assert result.dropped == ((extra, 'unsupported_number'),)


@pytest.mark.asyncio
@pytest.mark.parametrize('operation,query', [
    ('compare', 'Compare the inspection dates.'),
    ('calculate', 'Calculate the inspection interval.'),
    ('extract', 'Quote the inspection rule verbatim.'),
    ('extract', 'How many inspections are required?'),
])
async def test_supplementary_drop_does_not_bypass_strict_operation(operation, query):
    source = 'Inspection is on Monday.'
    p, raw = setup(source, [source, 'Delivery costs 83 credits.'], allow_partial=False)
    p = replace(p, plan=replace(p.plan, standalone_query=query,
        answer_spec=replace(p.plan.answer_spec, operation=operation)))
    result = await lean.finalize_lean_response(raw, p, review_fn=review([True], [1]))
    assert result.answer is None


@pytest.mark.asyncio
@pytest.mark.parametrize('missing,query_satisfied', [(True, None), (False, False)])
async def test_missing_required_field_or_unsatisfied_query_still_rejects(missing, query_satisfied):
    source = 'Inspection is on Monday.'
    p, raw = setup(source, [source, 'Delivery costs 83 credits.'], allow_partial=False)
    verdict = review([True], [] if missing else [1])
    verdict.return_value.query_satisfied = query_satisfied
    result = await lean.finalize_lean_response(raw, p, review_fn=verdict)
    assert result.answer is None


@pytest.mark.asyncio
async def test_explicitly_missing_draft_field_is_not_just_a_supplementary_drop():
    source = 'Inspection is on Monday.'
    p, raw = setup(source, [source, 'Delivery costs 83 credits.'], allow_partial=False)
    payload = json.loads(raw)
    payload['missing_fields'] = ['inspection']
    result = await lean.finalize_lean_response(json.dumps(payload), p, review_fn=review([True], [1]))
    assert result.answer is None
