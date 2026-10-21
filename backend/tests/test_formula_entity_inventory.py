"""MATHEMATICAL_FORMULA_ENTITY_CONFLATION: synthetic symbolic values."""
from unittest.mock import AsyncMock
import pytest
from app.services import lean_answer as lean
from app.services.lean_verification import LeanClaim, LeanDraft, LeanQuote


@pytest.mark.asyncio
@pytest.mark.parametrize('formula', [
    'Blend(A, B)',
    'ratio(X^T / √n)',
    r'gain(Z / \sqrt{m})',
    'softmax(A^T / sqrt(d)) * B',
    'exp(W * x) / C',
])
async def test_symbolic_values_are_excluded_without_extraction(formula, monkeypatch):
    claim = LeanClaim(text='Measured relation: ' + formula, evidence=[1])
    draft = LeanDraft(claims=[claim], evidence=[LeanQuote(source=1, quote='Recorded relation.')], status='answered', missing_fields=[])
    chat = AsyncMock(side_effect=AssertionError('No extraction needed'))
    monkeypatch.setattr(lean, '_chat', chat)
    clean, ignored = await lean._sanitize_entity_mentions(draft, [[formula]])
    assert clean == [[]] and ignored == [[formula]]
    chat.assert_not_awaited()


@pytest.mark.parametrize('name', ['Iris Valex', 'Harbor*Works', 'Maple Council', 'Named Method'])
def test_names_are_never_symbolic_values(name):
    assert not lean._is_formula_mention(name)
