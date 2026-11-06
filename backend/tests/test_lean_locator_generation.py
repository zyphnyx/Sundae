"""Locator heading/body linking, independent synthetic equipment regulations."""
from dataclasses import replace
import json

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport
from tests.test_lean_unit_citations import unit_review
from app.services.locator_navigation import navigate_locator_plan
from app.services.locator_resolver import resolve_locator_plan_against_parents


EXAMPLES = [
    ("Article 5", "Equipment must be inspected before use."),
    ("Section 8", "Records must be archived after each calibration."),
]


def _plan(heading, body):
    query = f"What does {heading.lower()} require?"
    p = planned(f"{heading}\n\n{body}\n\nUnrelated budget is 47 credits.", query=query)
    return replace(p, locator_plan=p.plan.locator_plan, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORDS, requested_fields=(RequestedField("requirement", "Required action", True),),
    )))


def _payload(heading, body, *, links=(1, 2), extra=""):
    return json.dumps({"status": "answered", "missing_fields": [], "evidence": [
        {"source": 1, "span_id": "s1.b1"}, {"source": 1, "span_id": "s1.b2"}],
        "claims": [{"text": f"Under {heading}, {body}{extra}", "evidence": list(links), "entities": []}]})


@pytest.mark.asyncio
@pytest.mark.parametrize("heading,body", EXAMPLES)
async def test_locator_generation_allows_heading_and_body_units(monkeypatch, heading, body):
    p = _plan(heading, body)
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": _payload(heading, body)}}])
    raw = await lean.generate_lean_response(p)
    assert raw and len(calls) == 1
    prompt = calls[0]["messages"][0]["content"]
    assert "at most ONE unit per cited source" not in prompt
    assert "cite its heading unit AND the body units" in prompt
    assert '"spans":["s1.b1"]' in prompt
    assert "evidence-array indexes" not in prompt
    review = unit_review(True)
    result = await lean.finalize_lean_response(raw, p, review_fn=review)
    assert result.answer and heading in result.answer and body in result.answer
    assert result.scope_complete and not result.partial
    assert len(review.await_args.args[1].evidence) == 2
    review.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("heading,body", EXAMPLES)
async def test_body_only_citation_cannot_ground_a_heading_number(heading, body):
    review = unit_review(True)
    trace = {}
    result = await lean.finalize_lean_response(_payload(heading, body, links=(2,)),
                                              _plan(heading, body), review_fn=review, trace=trace)
    assert result.rejection_reason == "lean_unsupported_number"
    assert trace["lean_dropped_claims"][0][1] == "unsupported_number"
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("heading,body", EXAMPLES)
async def test_heading_link_cannot_borrow_other_parent_numbers(heading, body):
    review = unit_review(True)
    result = await lean.finalize_lean_response(
        _payload(heading, body, extra=" Costs are 47 credits."), _plan(heading, body), review_fn=review,
    )
    assert result.rejection_reason == "lean_unsupported_number"
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("heading,body", EXAMPLES)
async def test_heading_and_body_links_still_require_semantic_scope(heading, body):
    review = unit_review(True, complete=False)
    result = await lean.finalize_lean_response(_payload(heading, body), _plan(heading, body), review_fn=review)
    assert result.rejection_reason == "lean_required_scope_incomplete"
    review.assert_awaited_once()


async def _structural_plan(heading, body):
    p = _plan(heading, body)
    locator = resolve_locator_plan_against_parents(p.locator_plan, p.rag_result.parent_chunks)
    navigation = await navigate_locator_plan(locator, organization_id="org", bot_id="bot", context_budget_chars=8000)
    return replace(p, locator_plan=locator, plan=replace(p.plan, locator_plan=locator),
                   rag_result=replace(p.rag_result, parent_chunks=list(navigation.parent_chunks)))


@pytest.mark.asyncio
@pytest.mark.parametrize("heading,body", EXAMPLES)
async def test_proven_structural_scope_recovers_missing_heading_citation(heading, body):
    p = await _structural_plan(heading, body)
    raw = json.loads(_payload(heading, body, links=(2,)))
    raw["evidence"] = raw["evidence"][1:]
    raw["claims"][0]["evidence"] = [1]
    review = unit_review(True)
    trace = {}
    result = await lean.finalize_lean_response(json.dumps(raw), p, review_fn=review, trace=trace)
    assert result.answer and heading in result.answer and body in result.answer
    assert result.scope_complete and not result.partial
    reviewed = review.await_args.args[1]
    assert {q.span_id for q in reviewed.evidence} == {"s1.b1", "s1.b2"}
    assert trace["lean_locator_heading_links"][0]["span_id"] == "s1.b1"
    review.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('heading,body', EXAMPLES)
@pytest.mark.parametrize('mutation', ['none', 'scope', 'scope_record', 'run', 'document', 'ambiguous', 'multiple'])
async def test_concise_claim_links_only_single_verified_scope(heading, body, mutation):
    from app.services.lean_source_spans import catalog_source_spans
    from app.utils.document_structure import LocatorResolutionStatus

    p = await _structural_plan(heading, body)
    parent = p.rag_result.parent_chunks[0]
    if mutation == 'scope':
        parent = replace(parent, structural_scope_id='wrong')
    elif mutation == 'run':
        parent = replace(parent, ingestion_run_id='wrong')
    elif mutation == 'document':
        parent = replace(parent, document_id='wrong')
    p = replace(p, rag_result=replace(p.rag_result, parent_chunks=[parent]))
    resolution = p.locator_plan.resolutions[0]
    if mutation == 'ambiguous':
        p = replace(p, locator_plan=p.locator_plan.with_resolutions((
            replace(resolution, status=LocatorResolutionStatus.AMBIGUOUS),)))
    elif mutation == 'scope_record':
        scope = replace(resolution.selected_scopes[0], scope_id='wrong')
        p = replace(p, locator_plan=p.locator_plan.with_resolutions((
            replace(resolution, selected_scopes=(scope,)),)))
    elif mutation == 'multiple':
        p = replace(p, locator_plan=p.locator_plan.with_resolutions((resolution, resolution)))
    quote = lean.LeanQuote(source=1, span_id='s1.b2', quote=body)
    quote._unit_citation = True
    draft = lean.LeanDraft(status='answered', missing_fields=[], evidence=[quote],
                           claims=[lean.LeanClaim(text=body, evidence=[1], entities=[])])
    linked = lean._link_locator_heading_units(draft, p, catalog_source_spans([parent]), {1})
    assert [q.span_id for q in linked.evidence] == (
        ['s1.b2', 's1.b1'] if mutation == 'none' else ['s1.b2'])


@pytest.mark.asyncio
@pytest.mark.parametrize("heading,body", EXAMPLES)
@pytest.mark.parametrize("mutation", ["scope", "run", "document", "ordinal", "number", "heading-body", "boundary"])
async def test_structural_heading_recovery_keeps_relation_boundaries(heading, body, mutation):
    p = await _structural_plan(heading, body)
    raw = json.loads(_payload(heading, body, links=(2,)))
    parent = p.rag_result.parent_chunks[0]
    if mutation == "scope":
        parent = replace(parent, structural_scope_id="different-scope")
    elif mutation == "run":
        parent = replace(parent, ingestion_run_id="retired")
    elif mutation == "document":
        parent = replace(parent, document_id="unrelated-document")
    elif mutation == "ordinal":
        raw["claims"][0]["text"] = raw["claims"][0]["text"].replace(heading, "Article 9")
    elif mutation == "number":
        raw["claims"][0]["text"] += " Costs are 47 credits."
    elif mutation == "heading-body":
        # A heading-plus-body unit cannot donate its other factual values.
        parent = replace(parent, text=f"{heading}\nBudget is 47 credits.\n\n{body}")
    elif mutation == "boundary":
        resolution = p.locator_plan.resolutions[0]
        scope = resolution.selected_scopes[0]
        locator = p.locator_plan.with_resolutions((replace(resolution, selected_scopes=(
            replace(scope, span=replace(scope.span, boundary_complete=False)),
        )),))
        p = replace(p, locator_plan=locator)
    p = replace(p, rag_result=replace(p.rag_result, parent_chunks=[parent]))
    review = unit_review(True)
    result = await lean.finalize_lean_response(json.dumps(raw), p, review_fn=review)
    assert result.answer is None
    assert result.rejection_reason == "lean_unsupported_number"
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("heading,body", EXAMPLES)
async def test_recovered_heading_still_requires_semantic_scope(heading, body):
    p = await _structural_plan(heading, body)
    review = unit_review(True, complete=False)
    result = await lean.finalize_lean_response(_payload(heading, body, links=(2,)), p, review_fn=review)
    assert result.rejection_reason == "lean_required_scope_incomplete"
    review.assert_awaited_once()
