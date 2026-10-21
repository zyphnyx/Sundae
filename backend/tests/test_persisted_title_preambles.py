"""PERSISTED_PREAMBLE_TITLE_LEAK: independent harbor and nursery covers."""
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_retrieval
from app.services.semantic_query_planner import AuthorizedDocument
from app.services.title_identity import SourceTitleIdentity
from app.services.vector_search import ActiveParentPage
from tests.test_lean_locator_disambiguation import _scenario


COVERS = (
    ('18.06.2034', 'Harbor Crane Inspection Protocol'),
    ('Copyright 2035 Nursery Cooperative. All rights reserved.', 'Nursery Irrigation Manual'),
)


@pytest.mark.parametrize('preamble,title', COVERS)
def test_persisted_preamble_is_never_an_active_or_model_facing_identity(preamble, title):
    identities = tuple(SourceTitleIdentity(value, 'first_page_heading', 1,
        source_block_ids=(f'cover:{index}',), ingestion_run_id='active')
        for index, value in enumerate((preamble, title)))
    document = AuthorizedDocument('document', 'opaque.pdf', 'ready', 'active', identities)
    assert [item.title for item in document.active_title_identities] == [title]
    assert document.prompt_dict()['verified_titles'] == [title]
    assert [item['title'] for item in document.to_dict()['title_identities']] == [title]
    assert replace(document, title_identities=identities[:1]).active_title_identities == ()


@pytest.mark.asyncio
@pytest.mark.parametrize('preamble,title', COVERS)
async def test_preamble_only_inventory_inspects_page_one_and_recovers_actual_title(monkeypatch, preamble, title):
    query = f'Under {title}, what does article 5 require?'
    plan, locator, boundaries, openings = _scenario(query,
        titles=(preamble, 'Workshop Ventilation Guide'), persisted=True)
    opening = replace(openings[0], text=f'Page 1 of 8\n[Column p1.c1]\n{preamble}\n{title}\nArticle 1')
    fetch = AsyncMock(return_value=ActiveParentPage(parents=(opening,)))
    monkeypatch.setattr(lean_retrieval, 'fetch_active_parent_page', fetch)
    trace, proofs = {'candidate_decisions': []}, {}
    result = await lean_retrieval._narrow_locator_by_ownership(locator=locator, parents=boundaries,
        plan=plan, authorized_document_ids=tuple(doc.id for doc in plan.resolved_documents),
        trace=trace, proof_context=proofs, organization_id='org', bot_id='bot', supabase=None)
    fetch.assert_awaited_once()
    assert fetch.await_args.kwargs['start_chunk_index'] == 0
    assert fetch.await_args.kwargs['document_id'] == 'doc-0'
    assert fetch.await_args.kwargs['ingestion_run_id'] == 'active'
    assert fetch.await_args.kwargs['organization_id'] == 'org' and fetch.await_args.kwargs['bot_id'] == 'bot'
    assert opening.chunk_index == 0 and opening.page_start == 1
    assert result and result.resolutions[0].selected[0].document_id == 'doc-0'
    proof = proofs['boundary-0']
    assert proof['document_owned'] and proof['accepted']
    assert proof['document_context_title'] == title


@pytest.mark.parametrize('preamble,title', COVERS)
def test_opening_title_filter_keeps_body_and_table_boundaries_strict(preamble, title):
    _, _, _, openings = _scenario('Explain article 5.')
    opening = replace(openings[0], text=f'{preamble}\n[Column p1.c1]\n{title}')
    assert lean_retrieval._opening_document_titles(opening) == (title,)
    assert lean_retrieval._opening_document_titles(replace(opening, page_start=2)) == ()
    assert lean_retrieval._opening_document_titles(replace(opening, chunk_index=1)) == ()
    body = replace(opening, text=f'{preamble}\nThis paragraph is ordinary body prose.\n{title}')
    assert lean_retrieval._opening_document_titles(body) == ()
    table = replace(opening, text=f'[Table row p1.t1.r1]\n{title}')
    assert lean_retrieval._opening_document_titles(table) == ()


@pytest.mark.parametrize('title', (
    'General Harbor Protection Regulation',
    'Freedom of Orchard Information Act',
))
def test_opening_parenthesized_title_is_available_for_locator_ownership(title):
    _, _, _, openings = _scenario('Explain article 5.')
    opening = replace(openings[0], text=f'2036-04-18\nRegional code\n({title})\nArticle 1')

    assert title in lean_retrieval._opening_document_titles(opening)


@pytest.mark.asyncio
@pytest.mark.parametrize(('title', 'acronym'), (
    ('Personal Device Protection Agreement', 'PDPA'),
    ('California Cargo Processing Act', 'CCPA'),
))
async def test_preamble_only_inventory_matches_parenthesized_opening_title_acronym(
    monkeypatch, title, acronym,
):
    query = f'Under Article 5 of the {acronym}, what is required?'
    plan, locator, boundaries, openings = _scenario(
        query, titles=('18.06.2034', 'Workshop Ventilation Guide'), persisted=True,
    )
    opening = replace(openings[0], text=f'18.06.2034\nRegional code\n({title})\nArticle 1')
    fetch = AsyncMock(return_value=ActiveParentPage(parents=(opening,)))
    monkeypatch.setattr(lean_retrieval, 'fetch_active_parent_page', fetch)
    trace, proofs = {'candidate_decisions': []}, {}

    result = await lean_retrieval._narrow_locator_by_ownership(
        locator=locator, parents=boundaries, plan=plan,
        authorized_document_ids=tuple(doc.id for doc in plan.resolved_documents),
        trace=trace, proof_context=proofs, organization_id='org', bot_id='bot', supabase=None,
    )

    assert result and result.resolutions[0].selected[0].document_id == 'doc-0'
    assert proofs['boundary-0']['document_context_title'] == title
