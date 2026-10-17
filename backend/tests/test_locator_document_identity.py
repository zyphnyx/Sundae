"""LOCATOR_DOCUMENT_OWNERSHIP_DESYNC: independent manual editions."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from app.services import lean_answer, lean_retrieval, grounded_answer
from app.services.answer_spec import AnswerShape, AnswerSpecification
from app.services.lean_answer import LeanAnswerResult
from app.services.locator_navigation import StructuralNavigationResult, StructuralNavigationStatus, StructuralReasonCode
from app.services.rag_pipeline import RerankedResult
from app.services.vector_search import ActiveParentPage
from app.services.evidence_ownership import assess_evidence_ownership
from tests.test_lean_locator_disambiguation import _scenario
from tests.test_lean_answer import planned


@pytest.mark.asyncio
@pytest.mark.parametrize('title', ['Cedar Laboratory Regulation', 'Orchard Workshop Regulation'])
async def test_server_proven_edition_identity_survives_locator_narrowing(title):
    query = f'Under {title} Q2 2031, what does article 5 require?'
    p, locator, boundaries, _ = _scenario(query, titles=(title + ' Q2 2031', 'Harbor Dispatch Manual'), persisted=True)
    p = replace(p, answer_spec=AnswerSpecification(AnswerShape.SCALAR, scope={'document': title}))
    trace, proofs = {'candidate_decisions': []}, {}
    result = await lean_retrieval._narrow_locator_by_ownership(locator=locator, parents=boundaries,
        plan=p, authorized_document_ids=tuple(d.id for d in p.resolved_documents), trace=trace,
        proof_context=proofs, organization_id='org', bot_id='bot', supabase=None)
    assert result and result.resolutions[0].selected[0].document_id == 'doc-0'
    assert proofs['boundary-0']['document_owned'] and proofs['boundary-0']['accepted']


@pytest.mark.asyncio
@pytest.mark.parametrize('title', ['Cedar Laboratory Regulation', 'Orchard Workshop Regulation'])
async def test_only_wrong_manual_has_requested_number_and_must_not_resolve(monkeypatch, title):
    query = f'Under {title}, what does article 5 require?'
    p, locator, boundaries, openings = _scenario(query, titles=(title, 'Harbor Dispatch Manual'), persisted=True)
    resolution = locator.resolutions[0]
    locator = locator.with_resolutions((replace(resolution, candidates=(resolution.candidates[1],)),))
    monkeypatch.setattr(lean_retrieval, 'fetch_active_parent_page', AsyncMock(return_value=ActiveParentPage(parents=(openings[1],))))
    result = await lean_retrieval._narrow_locator_by_ownership(locator=locator, parents=(boundaries[1],),
        plan=p, authorized_document_ids=tuple(d.id for d in p.resolved_documents),
        trace={'candidate_decisions': []}, proof_context={}, organization_id='org', bot_id='bot', supabase=None)
    assert result is None


@pytest.mark.asyncio
@pytest.mark.parametrize('verified', [False, True])
async def test_structural_status_requires_verified_document_identity(monkeypatch, verified):
    p = planned('Article 5\nInspect trays.', query='Under Nursery Safety Guide, explain article 5.')
    p = replace(p, structural_navigation=StructuralNavigationResult(StructuralNavigationStatus.SUFFICIENT,
        reason_code=StructuralReasonCode.STRUCTURE_FOUND, parent_chunks=tuple(p.rag_result.parent_chunks)))
    if verified:
        parent = p.rag_result.parent_chunks[0]
        proof = dict(parent_id=parent.id, document_id=parent.document_id,
                     ingestion_run_id=parent.ingestion_run_id, scope=dict(p.plan.answer_spec.scope),
                     accepted=True, document_owned=True)
        p = replace(p, rag_result=replace(p.rag_result,
            retrieval_trace={'ownership_proofs_by_parent_id': {parent.id: proof}}))
    monkeypatch.setattr(lean_answer, 'finalize_lean_response', AsyncMock(return_value=LeanAnswerResult(
        None, rejection_reason='lean_claim_unsupported')))
    result = await grounded_answer.finalize_response_for_path('rejected', p, generation_trace={})
    if verified:
        assert result.strategy is grounded_answer.GroundedAnswerStrategy.STRUCTURE_STATUS
    else:
        assert result.strategy is not grounded_answer.GroundedAnswerStrategy.STRUCTURE_STATUS
        assert result.outcome.value in {'INSUFFICIENT_EVIDENCE', 'REFUSED'}


@pytest.mark.parametrize('candidate,entity', [('outside', None), ('allowed', 'Unrelated Cooperative')])
def test_identity_attestation_cannot_override_authorization_or_entity_requirement(candidate, entity):
    result = assess_evidence_ownership(scope={'entity': entity} if entity else {}, document_id=candidate,
        document_name='Opaque.pdf', resolved_document_ids=('allowed',), verified_document_ids=(candidate,))
    assert not result.accepted
