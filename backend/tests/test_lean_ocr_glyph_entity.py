"""Single OCR glyph errors in technical names; unrelated spellings stay strict."""
import json
from dataclasses import replace

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.lean_verification import _is_entity_in_text
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_draft, unit_review


@pytest.mark.parametrize('entity,source', [
    ('PrismID Session', 'PrismlD Session'),
    ('PrismlD Session', 'PrismID Session'),
    ('VoxelQL', 'VoxelQ1'),
    ('VoxelQ1', 'VoxelQL'),
    ('API', 'APl'),
    ('GraphQL', 'GraphQ1'),
    ('OpenID Connect', 'OpenlD Connect'),
])
def test_single_glyph_in_technical_token_matches(entity, source):
    assert _is_entity_in_text(entity, 'Required component: ' + source + '.')


@pytest.mark.parametrize('entity,source', [
    ('PrismID', 'PrismOD'),                 # Non-glyph substitution.
    ('PrismID', 'PrismD'),                  # Deletion.
    ('PrismID', 'PrismIID'),                # Insertion.
    ('PrismID', 'PrefixPrismlD'),           # Word boundary.
    ('PrismID', 'PrismlDSuffix'),
    ('PrismID Session', 'PrismlDSession'),  # No word merging.
    ('PrismID Session', 'Prism lD Session'),
    ('PrismID VoxelQL', 'PrismlD VoxelQ1'), # At most one edit per entity.
    ('file', 'f lie'),
    ('milling', 'milllng'),                 # Ordinary lowercase i/l distinct.
    ('Mile', 'Mlle'),                       # Title case is not an acronym.
    ('IL', 'lL'),                          # Too short.
    ('Grid 1', 'Grid I'),                   # Separate numbers unchanged.
    ('PrismID 5.2', 'PrismlD 5.1'),         # Version unchanged.
    ('PrismID', 'PrismLD'),                 # Capital L is not lowercase l.
    ('PrismID', 'Prism_lD'),                # Identifier boundary.
])
def test_glyph_matching_does_not_become_general_fuzzy_matching(entity, source):
    assert not _is_entity_in_text(entity, source)


@pytest.mark.asyncio
async def test_retained_ocr_claim_covers_required_field_with_unchanged_source():
    source = 'Protocol: PrismlD Session. Credential: TinyToken.'
    p = planned(source, query='Which protocol and credential are required?')
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORDS, requested_fields=(
            RequestedField(key='protocol', description='Required protocol', required=True),
            RequestedField(key='credential', description='Required credential', required=True),
        ), allow_partial=False,
    )))
    claims = [
        {'text': 'The required protocol is PrismID Session.', 'evidence': [1],
         'entities': ['PrismID Session']},
        {'text': 'The credential is TinyToken.', 'evidence': [1], 'entities': ['TinyToken']},
    ]
    raw = json.dumps({'status': 'answered', 'evidence': [{'source': 1, 'span_id': 's1.b1'}],
                      'claims': claims, 'missing_fields': []})
    review = unit_review(True, True)
    review.return_value.field_support = {'protocol': [1], 'credential': [2]}
    result = await lean.finalize_lean_response(raw, p, review_fn=review)
    assert result.answer and 'PrismID Session' in result.answer and 'TinyToken' in result.answer
    review.assert_awaited_once()
    reviewed = review.await_args.args[1]
    assert len(reviewed.claims) == 2
    assert reviewed.evidence[0].quote == source


@pytest.mark.asyncio
@pytest.mark.parametrize('source,claim,reason', [
    ('Protocol: PrismlD 5.1.', 'Protocol: PrismID 5.2.', 'lean_unsupported_number'),
    ('Protocol: PrismOD.', 'Protocol: PrismID.', 'lean_unsupported_entity'),
])
async def test_numbers_and_unrelated_entities_still_reject_before_review(source, claim, reason):
    review = unit_review(True)
    result = await lean.finalize_lean_response(
        unit_draft(claim, ['PrismID']), planned(source), review_fn=review,
    )
    assert result.answer is None and result.rejection_reason == reason
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_ocr_match_does_not_override_semantic_relation_rejection():
    review = unit_review(False)
    result = await lean.finalize_lean_response(
        unit_draft('PrismID is the approver.', ['PrismID']),
        planned('Preparer: PrismlD. Approver: Nora.'), review_fn=review,
    )
    assert result.answer is None and result.rejection_reason == 'lean_claim_unsupported'
    review.assert_awaited_once()


@pytest.mark.asyncio
async def test_entity_from_other_source_cannot_support_claim():
    review = unit_review(True)
    result = await lean.finalize_lean_response(
        unit_draft('Protocol: PrismID.', ['PrismID']),
        planned('Protocol: PrismOD.', 'Protocol: PrismlD.'), review_fn=review,
    )
    assert result.answer is None and result.rejection_reason == 'lean_unsupported_entity'
    review.assert_not_awaited()
