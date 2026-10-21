"""GOVERNING_CLAUSE_SCOPE_LOSS: canonical synthetic orchard/depot scopes."""
from dataclasses import replace
import json
from unittest.mock import AsyncMock
import pytest
from app.services import lean_answer as lean
from app.services.lean_retrieval import _locator_owned_parents, _parent_in_complete_scope
from app.services.locator_navigation import navigate_locator_plan
from app.services.locator_resolver import resolve_locator_plan_against_parents
from app.services.lean_source_spans import catalog_source_spans
from app.utils.document_structure import build_locator_plan
from tests.test_lean_answer import planned
from tests.test_locator_navigation import _parent


@pytest.mark.parametrize('target',['seedlings','pallets'])
def test_single_literal_target_requires_the_same_open_predicate(target):
    from app.services.lean_verification import _governed_negative_fragment_supported
    header='This policy does not apply to:'
    assert _governed_negative_fragment_supported('not apply to ' + target,header,target + ' under inspection')
    assert not _governed_negative_fragment_supported('not store ' + target,header,target + ' under inspection')
    assert not _governed_negative_fragment_supported('not apply to invented cargo',header,target + ' under inspection')


async def scoped(domain):
    parents=[_parent('first',f'มาตรา 17\n\nThis policy does not apply to:\n\n(1) {domain} red trays\n\n(2) {domain} blue trays',chunk_index=5),
             _parent('second',f'(3) {domain} green trays\n\nมาตรา 18\n\nOther storage rules.',chunk_index=6)]
    locator=resolve_locator_plan_against_parents(build_locator_plan('อธิบายมาตรา ๑๗'),parents)
    nav=await navigate_locator_plan(locator,organization_id='synthetic',bot_id='synthetic',context_budget_chars=10000)
    return locator, nav


@pytest.mark.asyncio
@pytest.mark.parametrize('domain',['orchard','depot'])
async def test_complete_scope_retains_governing_and_child_parents(domain):
    locator,nav=await scoped(domain)
    assert nav.status.value == 'sufficient'
    kept=_locator_owned_parents(locator,nav.parent_chunks)
    assert [p.id for p in kept]==['first','second']
    assert 'มาตรา 18' not in kept[-1].text
    scope=locator.resolutions[0].selected_scopes[0]
    assert not _parent_in_complete_scope(replace(kept[-1],text='altered payload'),scope)
    assert not _parent_in_complete_scope(replace(kept[-1],ingestion_run_id='stale'),scope)


@pytest.mark.asyncio
@pytest.mark.parametrize('domain',['orchard','depot'])
async def test_cross_parent_negative_clause_is_cited_before_review(domain):
    locator,nav=await scoped(domain)
    parents=_locator_owned_parents(locator,nav.parent_chunks)
    p=planned(*(x.text for x in parents),query='อธิบายมาตรา 17')
    p=replace(p,locator_plan=locator,plan=replace(p.plan,locator_plan=locator),
              rag_result=replace(p.rag_result,parent_chunks=parents))
    target=next(s for s in catalog_source_spans(parents) if f'(3) {domain}' in parents[s['source']-1].text[s['start']:s['end']])
    raw=json.dumps({'claims':[{'text':f'This policy does not apply to {domain} green trays.',
        'spans':[target['span_id']], 'entities':[]}],'status':'answered','missing_fields':[]})
    review=AsyncMock(return_value=lean.SupportReview(supported=[True],entity_mentions=[[]]))
    trace={}
    result=await lean.finalize_lean_response(raw,p,review_fn=review,trace=trace)
    assert result.answer and not result.dropped
    quotes=review.await_args.args[1].evidence
    assert any('does not apply to:' in q.quote for q in quotes)
    assert {q.source for q in quotes}=={1,2}
    assert trace['lean_negative_header_bindings']


@pytest.mark.asyncio
@pytest.mark.parametrize('change',['scope','run','gap'])
async def test_scope_run_and_adjacency_mismatch_cannot_lend_polarity(change):
    locator,nav=await scoped('orchard')
    parents=list(nav.parent_chunks)
    edits={'scope':{'structural_scope_id':'other-scope'},'run':{'ingestion_run_id':'stale'},'gap':{'chunk_index':9}}
    parents[1]=replace(parents[1],**edits[change])
    from app.services.lean_verification import _negative_header_for_item
    spans=catalog_source_spans(parents)
    target=next(s for s in spans if s['source']==2 and '(3)' in parents[1].text[s['start']:s['end']])
    assert _negative_header_for_item(target,spans,parents[1].text,parents) is None
