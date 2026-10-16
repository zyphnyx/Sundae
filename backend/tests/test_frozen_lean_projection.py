"""Synthetic replay evidence must not invent uncaptured reviewer decisions."""
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from evaluation import replay_lean_finalization as replay
from app.services import lean_answer as lean
from tests.test_field_scope_completeness import setup


def capture():
    p, raw = setup('Inspection covers crates.', ['Inspection covers crates.'],
                   collection=True, allow_partial=False)
    return {'id': 'synthetic-inventory', 'outcome': 'ANSWERED', 'generated_answer': 'Historical answer',
            'plan': {'answer_spec': p.plan.answer_spec.to_dict(),
                     'standalone_query': p.plan.standalone_query, 'original_query': p.plan.original_query,
                     'resolved_documents': [], 'locator_plan': {'mentions': []}},
            'selected_parent_chunks': [asdict(parent) for parent in p.rag_result.parent_chunks],
            'generation_trace': {'_lean_private_generation': [{'output': raw}],
                '_lean_private_evidence': {'sources': [{'parent_id': p.rag_result.parent_chunks[0].id}]},
                'lean_support': {'supported': [True], 'entities_complete': [True],
                                 'field_support': {'inspection': [1]}}},
            'generation_provenance': {'git_commit': 'synthetic-capture', 'config': {}}}


@pytest.mark.asyncio
async def test_newly_admitted_claim_has_no_projected_outcome(monkeypatch):
    source = 'def check_claim(*args):\n    return None, "unsupported_negative_assertion"\n'
    monkeypatch.setattr(replay.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout=source.encode()))
    result = await replay.project(capture())
    assert result['projection_status'] == 'review_required'
    assert result['projected_outcome'] is None
    assert result['newly_admitted_unreviewed_claims'] == [1]
    assert result['deterministic_verification'][0]['current_pass'] is True


@pytest.mark.asyncio
async def test_field_only_capture_cannot_be_promoted_to_complete(monkeypatch):
    source = 'def check_claim(claim, *args):\n    return claim, None\n'
    monkeypatch.setattr(replay.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout=source.encode()))
    monkeypatch.setattr(lean.get_settings(), 'rag_lean_semantic_review', True)
    result = await replay.project(capture())
    assert result['projection_status'] == 'frozen_reviewer_projection'
    assert result['projected_outcome'] == 'PARTIAL'
    assert result['scope_completeness']['coverage_attestation'] is None
