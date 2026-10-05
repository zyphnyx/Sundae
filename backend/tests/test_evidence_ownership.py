"""Scope proof is distinct from retrieval relevance and authorization."""

import pytest

from app.services.evidence_ownership import assess_evidence_ownership


@pytest.mark.parametrize("requested,filename,text", [
    ("Cedar Harbor", "Maple Harbor Policy.pdf", "Maple Harbor operating policy"),
    ("Lumen Laboratory", "Lumenite Laboratory Manual.pdf", "Lumenite Laboratory sample process"),
])
def test_similar_document_cannot_own_requested_entity(requested, filename, text):
    decision = assess_evidence_ownership(scope={"entity": requested}, document_id="d", document_name=filename,
        text_surfaces=(text,), resolved_document_ids=("d",))
    assert not decision.accepted and not decision.subject_owned


@pytest.mark.parametrize("subject,text", [
    ("warehouse throughput", "Maximum load is 18 pallets per dispatch window."),
    ("laboratory sample retention", "Specimens remain archived for 14 days."),
])
def test_descriptive_subject_is_relevance_not_hard_lexical_identity(subject, text):
    decision = assess_evidence_ownership(
        scope={"subject": subject},
        document_id="d",
        document_name="Operations.pdf",
        text_surfaces=(text,),
        resolved_document_ids=("d",),
    )
    assert decision.accepted
    assert decision.reason == "no_explicit_ownership_requirement"


@pytest.mark.parametrize("filename,query", [
    ("Cedar Harbor Policy.pdf", "Explain the harbor policy."),
    ("Lumen Laboratory Manual.pdf", "Explain the laboratory manual."),
])
def test_single_authorized_document_and_generic_word_are_not_document_proof(filename, query):
    decision = assess_evidence_ownership(scope={}, document_id="d", document_name=filename,
        query_text=query, resolved_document_ids=("d",), require_document=True)
    assert not decision.accepted and not decision.document_owned


@pytest.mark.parametrize("filename,subject", [
    ("Cedar Harbor Policy.pdf", "Cedar Harbor"),
    ("Lumen Laboratory Manual.pdf", "Lumen Laboratory"),
])
def test_exact_scope_proof_remains_separate_from_property_support(filename, subject):
    decision = assess_evidence_ownership(scope={"document": filename, "entity": subject},
        document_id="d", document_name=filename, resolved_document_ids=("d",))
    assert decision.accepted and decision.document_owned and decision.subject_owned
    assert not decision.property_relation_assessed


def test_unauthorized_document_is_rejected_even_with_exact_identity():
    decision = assess_evidence_ownership(scope={"document": "Cedar Harbor Policy"},
        document_id="other", document_name="Cedar Harbor Policy.pdf", resolved_document_ids=("authorized",))
    assert not decision.accepted and decision.reason == "document_not_authorized"


@pytest.mark.parametrize(
    ("title", "query"),
    (
        ("Aurora Transit Resilience Plan", "Show Aurora Transit Resilience Plan"),
        ("คู่มือ ระบบ คลังสินค้า", "เปิดคู่มือระบบคลังสินค้า"),
    ),
)
def test_verified_source_title_can_prove_document_ownership(title, query):
    decision = assess_evidence_ownership(
        scope={"document": title},
        document_id="d",
        document_name="opaque-upload.pdf",
        verified_document_titles=(title,),
        query_text=query,
        resolved_document_ids=("d",),
        require_document=True,
    )

    assert decision.accepted
    assert decision.document_owned


@pytest.mark.parametrize("requested,other,spaced", [
    ("โรงพยาบาลนคร", "โรงพยาบาลนครินทร์", "โรง พยาบาล นคร"),
    ("บริษัทแสง", "บริษัทแสงดาว", "บริษัท แสง"),
])
def test_thai_identity_does_not_require_whitespace_outer_boundaries(requested, other, spaced):
    def accepted(text):
        return assess_evidence_ownership(scope={"entity": requested}, document_id="d",
            document_name="Policy.pdf", text_surfaces=(text,)).accepted
    assert accepted(f"{other}รายงานประจำปี")
    assert accepted(f"ข้อมูล{requested}รายงานประจำปี")
    assert accepted(f"{spaced} รายงานประจำปี")
    assert accepted(requested)
