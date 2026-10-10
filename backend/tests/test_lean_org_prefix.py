"""Organizational prefix asymmetry: synthetic security and platform units."""
import pytest

from app.services import lean_answer as lean
from app.services.lean_verification import _is_entity_in_text
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_draft, unit_review


PREFIXES = ['กลุ่มธุรกิจ', 'กลุ่มงาน', 'กลุ่ม', 'สายงาน', 'สำนัก', 'ส่วนงาน', 'หน่วยงาน']


@pytest.mark.parametrize('prefix', PREFIXES)
@pytest.mark.parametrize('core', ['Cyber Defense', 'นวัตกรรมดิจิทัล'])
def test_generic_unit_prefix_matches_bare_core_in_table(prefix, core):
    assert _is_entity_in_text(prefix + ' ' + core, '| Unit | ' + core + ' |')


@pytest.mark.parametrize('entity,source', [
    ('สายงาน Data Platform', 'Data Platform'),
    ('กลุ่มธุรกิจCyber Defense', 'Cyber Defense'),
    ('กลุ่มงานData Platform', 'Data Platform'),
    ('สำนักนวัตกรรมดิจิทัล', 'นวัตกรรมดิจิทัล'),
])
def test_prefix_recovery_also_handles_chunks_and_unspaced_queries(entity, source):
    assert _is_entity_in_text(entity, source)


@pytest.mark.parametrize('entity,source', [
    ('กลุ่มธุรกิจ Cyber Response', 'Cyber Defense'),
    ('สายงาน Data Fabric', 'Data Platform'),
    ('สำนัก นวัตกรรมชีวภาพ', 'นวัตกรรมดิจิทัล'),
    ('กลุ่มธุรกิจ Cyber Defense', 'Cyber Defenses'),
    ('สายงาน Data Platform', 'Metadata Platform'),
    ('หน่วยงาน Data Platform', 'Data Platformer'),
    ('กลุ่ม Cyber Defense', 'Cybernetic Defense'),
    ('สำนัก สม', 'สมบัติ'),
    ('หน่วยงาน กร', 'กรุงเทพมหานคร'),
    ('กลุ่มงาน', 'งาน'),
    ('กลุ่มธุรกิจ', 'ธุรกิจ'),
])
def test_prefix_stripping_preserves_core_name_and_token_guards(entity, source):
    assert not _is_entity_in_text(entity, source)


@pytest.mark.asyncio
@pytest.mark.parametrize('entity,core', [
    ('กลุ่มธุรกิจ Cyber Defense', 'Cyber Defense'),
    ('สายงาน Data Platform', 'Data Platform'),
])
async def test_prefixed_claim_survives_verification_with_bare_unit_evidence(entity, core):
    row = '| Responsible unit | ' + core + ' |'
    review = unit_review(True)
    result = await lean.finalize_lean_response(
        unit_draft('หน่วยรับผิดชอบคือ ' + entity, [entity]),
        planned(row), review_fn=review,
    )
    assert result.answer and entity in result.answer
    review.assert_awaited_once()
    assert review.await_args.args[1].evidence[0].quote == row


@pytest.mark.asyncio
async def test_invented_prefixed_core_rejects_before_review():
    review = unit_review(True)
    result = await lean.finalize_lean_response(
        unit_draft('หน่วยรับผิดชอบคือ สายงาน Data Fabric', ['สายงาน Data Fabric']),
        planned('| Responsible unit | Data Platform |'), review_fn=review,
    )
    assert result.answer is None and result.rejection_reason == 'lean_unsupported_entity'
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_prefix_recovery_does_not_override_semantic_relation_rejection():
    review = unit_review(False)
    result = await lean.finalize_lean_response(
        unit_draft('กลุ่มธุรกิจ Cyber Defense เป็นผู้อนุมัติ', ['กลุ่มธุรกิจ Cyber Defense']),
        planned('| Requester | Cyber Defense | Approver | Field Services |'), review_fn=review,
    )
    assert result.answer is None and result.rejection_reason == 'lean_claim_unsupported'
    review.assert_awaited_once()
