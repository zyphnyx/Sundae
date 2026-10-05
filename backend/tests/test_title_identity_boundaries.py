"""Thai identity collisions must not grant document ownership."""
import pytest
from app.services.evidence_ownership import assess_evidence_ownership
from app.services.title_identity import matching_document_ids
from tests.test_title_identity import _document


@pytest.mark.parametrize("title,larger", [
    ("บริษัทท่าเรือ", "บริษัทท่าเรือเหนือ"),
    ("ศูนย์สวนผลไม้", "ศูนย์สวนผลไม้นานา"),
])
@pytest.mark.parametrize("prefix", [False, True])
def test_thai_identity_is_not_a_prefix_or_suffix_of_a_larger_reference(title, larger, prefix):
    reference = larger if not prefix else "หน่วยงาน" + title
    document = _document("doc-a", "opaque-upload.pdf", title)
    question = "Summarize " + reference
    assert matching_document_ids(question, (document,)) == ()
    proof = assess_evidence_ownership(scope={}, document_id=document.id, document_name=document.name,
        verified_document_titles=(title,), query_text=question, resolved_document_ids=(document.id,), require_document=True)
    assert not proof.accepted and not proof.document_owned


@pytest.mark.parametrize("title", ["บริษัทท่าเรือ", "ศูนย์สวนผลไม้"])
def test_delimited_full_thai_identity_and_presentation_spacing_still_match(title):
    document = _document("doc-a", "opaque-upload.pdf", title)
    query = 'ช่วยสรุป "' + " ".join(title) + '"'
    assert matching_document_ids(query, (document,)) == (document.id,)
    proof = assess_evidence_ownership(scope={}, document_id=document.id, document_name=document.name,
        verified_document_titles=(title,), query_text=query, resolved_document_ids=(document.id,), require_document=True)
    assert proof.accepted and proof.document_owned


def test_unsegmented_thai_query_is_not_proof_of_a_complete_named_reference():
    document = _document("doc-a", "opaque-upload.pdf", "คู่มือ ระบบ คลังสินค้า")
    assert matching_document_ids("ช่วยสรุปคู่มือระบบคลังสินค้า", (document,)) == ()
