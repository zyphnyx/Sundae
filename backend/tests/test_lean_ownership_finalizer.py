"""Terminal ownership checks cannot rely on a permissive semantic reviewer."""

import json
from dataclasses import replace

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification
from tests.test_lean_answer import planned, draft, reviewer


@pytest.mark.asyncio
@pytest.mark.parametrize("requested,other,fact", [
    ("Cedar Harbor", "Maple Harbor", "Maple Harbor closes at 9."),
    ("Lumen Laboratory", "Lumenite Laboratory", "Lumenite Laboratory stores 7 samples."),
])
async def test_wrong_explicit_entity_is_rejected_even_when_reviewer_accepts(requested, other, fact):
    p = planned(fact)
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.SCALAR, scope={"entity": requested},
    )))
    review = reviewer(True)
    result = await lean.finalize_lean_response(draft(fact, fact), p, review_fn=review)
    assert result.rejection_reason == "lean_quote_not_in_source"
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("entity,fact", [
    ("North Warehouse", "Storage capacity is 17 crates."),
    ("Central Laboratory", "Sample retention is 23 days."),
])
async def test_leaf_finalization_preserves_verified_section_ownership(entity, fact):
    from app.services.lean_retrieval import _ownership_proofs_for_parents
    p = planned(entity, fact)
    parents = [replace(parent, document_id="d0", structural_scope_id="section-1")
               for parent in p.rag_result.parent_chunks]
    plan = replace(p.plan, answer_spec=AnswerSpecification(AnswerShape.SCALAR, scope={"entity": entity}))
    proofs = _ownership_proofs_for_parents(parents=parents, plan=plan, authorized_document_ids=("d0",))
    leaf = parents[1]
    assert proofs[leaf.id]["accepted"] and proofs[leaf.id]["proof_kind"] == "hierarchical_inheritance"
    p = replace(p, plan=plan, rag_result=replace(p.rag_result, parent_chunks=[leaf],
        surviving_texts=[fact], retrieval_trace={"ownership_proofs_by_parent_id": proofs}))
    assert (await lean.finalize_lean_response(draft(fact, fact), p, review_fn=reviewer(True))).answer
    # Proofs may not cross a published ingestion run or a changed explicit entity.
    stale = replace(p, rag_result=replace(p.rag_result, parent_chunks=[replace(leaf, ingestion_run_id="next-run")]))
    assert (await lean.finalize_lean_response(draft(fact, fact), stale, review_fn=reviewer(True))).answer is None
    changed = replace(p, plan=replace(plan, answer_spec=AnswerSpecification(AnswerShape.SCALAR, scope={"entity": entity + " Annex"})))
    assert (await lean.finalize_lean_response(draft(fact, fact), changed, review_fn=reviewer(True))).answer is None


@pytest.mark.asyncio
@pytest.mark.parametrize("source,wrong,correct", [
    ("Reviewer: Expedite delivery.\nApprover: Reject the purchase.", "Expedite delivery.", "Reject the purchase."),
    ("ผู้ตรวจสอบ: ตรวจอีกครั้ง\nผู้อนุมัติ: ปฏิเสธตัวอย่าง", "ตรวจอีกครั้ง", "ปฏิเสธตัวอย่าง"),
])
async def test_requested_role_cannot_inherit_other_role_note(source, wrong, correct):
    p = planned(source)
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.SCALAR, scope={"role": "approver"},
    )))
    assert (await lean.finalize_lean_response(draft(correct, correct), p, review_fn=reviewer(True))).answer
    result = await lean.finalize_lean_response(draft(wrong, wrong), p, review_fn=reviewer(True))
    assert result.rejection_reason == "lean_quote_not_in_source"


@pytest.mark.asyncio
@pytest.mark.parametrize("source,quote", [
    ("Warehouse permit\n\nIssued at Cedar Dock.", "Issued at Cedar Dock."),
    ("Laboratory record\n\nValidated by Ember Clinic.", "Validated by Ember Clinic."),
])
async def test_server_resolves_declared_span_but_requires_exact_quote(source, quote):
    p = planned(source)
    payload = json.loads(draft(quote, quote))
    payload["evidence"][0]["span_id"] = "s1.b1"
    review = reviewer(True)
    assert (await lean.finalize_lean_response(json.dumps(payload), p, review_fn=review)).answer
    assert review.call_args.args[1].evidence[0].span_id == "s1.b2"
    payload["evidence"][0]["span_id"] = "s1.b2"
    assert (await lean.finalize_lean_response(json.dumps(payload), p, review_fn=reviewer(True))).answer
    payload["evidence"][0]["quote"] = "An invented issuance location."
    assert (await lean.finalize_lean_response(json.dumps(payload), p, review_fn=reviewer(True))).answer is None


def test_decoding_schema_has_distinct_bounded_reference_types():
    schema = lean._generation_schema(("signer",), source_count=2)
    quote = schema["$defs"]["LeanQuote"]
    assert quote["properties"]["source"]["maximum"] == 2
    assert "span_id" not in quote["properties"]
    assert "span_id" not in quote["required"]
    reference = schema["$defs"]["LeanClaim"]["properties"]["evidence"]["items"]
    assert reference["minimum"] == 1 and reference["maximum"] == 64
