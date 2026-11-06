"""LOCATOR_DOCUMENT_CONTEXT_MARKER_CONFLATION: statutory locators are not document names."""
from dataclasses import replace
from types import SimpleNamespace
import pytest

from app.services.answer_spec import AnswerShape, AnswerSpecification
from app.services.lean_retrieval import _locator_document_context, _narrow_locator_by_ownership, _matches_context
from app.services.semantic_query_planner import AuthorizedDocument
from app.services.title_identity import SourceTitleIdentity
from app.services.vector_search import RetrievedParentChunk
from app.utils.document_structure import LocatorMention, LocatorResolution, LocatorResolutionStatus, StructuralAnchor


@pytest.mark.parametrize('title,context,expected', [
    ('ระเบียบนโยบายการจัดเก็บเครื่องมือของโรงซ่อม', 'ระเบียบการจัดเก็บเครื่องมือโรงซ่อม', True),
    ('ประกาศนโยบายการดูแลต้นกล้าของสวนเพาะชำ', 'ประกาศการดูแลต้นกล้าสวนเพาะชำ', True),
    ('ระเบียบนโยบายการจัดเก็บอุปกรณ์ของโรงซ่อม', 'ระเบียบการจัดเก็บเครื่องมือโรงซ่อม', False),
    ('ระเบียบนโยบายการจัดเก็บเครื่องมือของโรงซ่อม ปี 2032', 'ระเบียบการจัดเก็บเครื่องมือโรงซ่อม ปี 2031', False),
    ('ระเบียบนโยบายการจัดเก็บเครื่องมือของโรงซ่อม ฉบับที่ 3', 'ระเบียบการจัดเก็บเครื่องมือโรงซ่อม ฉบับที่ 4', False),
])
def test_compound_context_matching_preserves_qualifiers(title, context, expected):
    assert _matches_context(title, context) is expected


@pytest.mark.parametrize("query", [
    "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่กรณีใดบ้าง?",
    "ตามมาตรา ๑๗ กฎหมายนี้กำหนดไว้อย่างไร",
    "ตามข้อ ๒๐ กองทุนมีข้อกำหนดอย่างไร",
    "Under article 5, what is required?",
    "According to section 12, what are the restrictions?",
    "ตามหลักเกณฑ์ในข้อ ๕ ของคู่มือโรงกลึง กำหนดระยะปลอดภัยไว้อย่างไร",
    "ตามเงื่อนไขในข้อ ๓ ของแนวทางเรือนเพาะชำ ต้องรดน้ำวันละกี่ครั้ง",
    "ตามประกาศนี้ ข้อ ๔ กำหนดหน้าที่ของช่างซ่อมบำรุงไว้อย่างไร",
    "ตามระเบียบฉบับนี้ ข้อ ๒ กำหนดการคัดแยกเมล็ดพันธุ์ไว้อย่างไร",
    "ตามหัวข้อที่ ๓.๒ กำหนดอุณหภูมิเตาอบไม้อย่างไร",
])
def test_explicit_locator_preposition_does_not_conflate_marker_with_document_name(query):
    assert _locator_document_context(query) == ""


@pytest.mark.parametrize("query,expected_doc", [
    ("Under Cedar Laboratory Regulation, what does article 5 require?", "Cedar Laboratory Regulation"),
    ("ตามระเบียบศูนย์ดาราศาสตร์ตะวันตก ข้อ ๕ กำหนดอะไรบ้าง", "ระเบียบศูนย์ดาราศาสตร์ตะวันตก"),
    ("According to Harbor Dispatch Manual, what are the hours?", "Harbor Dispatch Manual"),
    ("Under article 5 of the Equipment Manual, what is required?", "Equipment Manual"),
    ("ตามข้อ ๑๕ ของ ระเบียบความปลอดภัย กำหนดหน้าที่อะไรบ้าง", "ระเบียบความปลอดภัย"),
    ("Does Article 100 of the GDPR state that all personal data processed within the European Union must be stored physically inside the Eiffel Tower?", "GDPR"),
    ("ตามหัวข้อที่ ๓.๒ ของ คู่มือโรงกลึงไม้สน กำหนดแรงดันลมเท่าใด", "คู่มือโรงกลึงไม้สน"),
    ("ตามข้อกำหนดที่ ๔ ของ ระเบียบเรือนเพาะชำกล้วยไม้ กำหนดความชื้นเท่าใด", "ระเบียบเรือนเพาะชำกล้วยไม้"),
    ("ตามระเบียบความปลอดภัยโรงกลึงในข้อ ๕ กำหนดอะไรบ้าง", "ระเบียบความปลอดภัยโรงกลึง"),
])
def test_legitimate_document_preposition_is_preserved(query, expected_doc):
    assert _locator_document_context(query) == expected_doc


@pytest.mark.asyncio
async def test_unambiguous_statutory_locator_resolves_without_conflated_document_veto():
    mention = LocatorMention(raw_text="มาตรา ๔", span=(3, 10), kind="article", ordinal="4")
    anchor = StructuralAnchor(
        document_id="doc-statute-1", document_name="T_0052.pdf", ingestion_run_id="run-1",
        parent_id="parent-1", chunk_index=1, raw_heading="มาตรา ๔", kind="article",
        ordinal="4", anchor_id="anchor-statute-1",
    )
    resolution = LocatorResolution(
        mention=mention, status=LocatorResolutionStatus.RESOLVED,
        candidates=(anchor,), selected=(anchor,),
    )
    locator = SimpleNamespace(
        mentions=(mention,), resolutions=(resolution,),
        with_resolutions=lambda r: SimpleNamespace(mentions=(mention,), resolutions=r),
    )
    doc = AuthorizedDocument(
        id="doc-statute-1", name="T_0052.pdf", status="ready", active_ingestion_run_id="run-1",
        title_identities=(SourceTitleIdentity("้หนา ๕๒", "first_page_heading", 1, ingestion_run_id="run-1"),),
    )
    plan = SimpleNamespace(
        standalone_query="ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่กรณีใดบ้าง?",
        resolved_documents=(doc,),
        answer_spec=AnswerSpecification(AnswerShape.RECORDS, scope={"subject": "พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒"}),
    )
    parent = RetrievedParentChunk(
        id="parent-1", document_id="doc-statute-1", document_name="T_0052.pdf",
        ingestion_run_id="run-1", chunk_index=1,
        text="มาตรา ๔\n\nพระราชบัญญัตินี้ไม่ใช้บังคับแก่\n\n(๑) การเก็บรวบรวม...",
    )
    trace = {"candidate_decisions": []}
    proofs = {}
    result = await _narrow_locator_by_ownership(
        locator=locator, parents=(parent,), plan=plan,
        authorized_document_ids=("doc-statute-1",), trace=trace,
        proof_context=proofs, organization_id="org", bot_id="bot", supabase=None,
    )
    assert result is not None
    assert result.resolutions[0].selected[0].anchor_id == "anchor-statute-1"
    assert trace["candidate_decisions"][0]["accepted"] is True
    assert "document:query_full_name" not in trace["candidate_decisions"][0]["missing_requirements"]


@pytest.mark.asyncio
async def test_ambiguous_cross_document_statutory_locator_still_requires_document_proof():
    mention = LocatorMention(raw_text="มาตรา ๔", span=(3, 10), kind="article", ordinal="4")
    anchor_a = StructuralAnchor(
        document_id="doc-a", document_name="ActA.pdf", ingestion_run_id="run-a",
        parent_id="parent-a", chunk_index=1, raw_heading="มาตรา ๔", kind="article",
        ordinal="4", anchor_id="anchor-a",
    )
    anchor_b = StructuralAnchor(
        document_id="doc-b", document_name="ActB.pdf", ingestion_run_id="run-b",
        parent_id="parent-b", chunk_index=1, raw_heading="มาตรา ๔", kind="article",
        ordinal="4", anchor_id="anchor-b",
    )
    resolution = LocatorResolution(
        mention=mention, status=LocatorResolutionStatus.AMBIGUOUS,
        candidates=(anchor_a, anchor_b), selected=(anchor_a, anchor_b),
    )
    locator = SimpleNamespace(
        mentions=(mention,), resolutions=(resolution,),
        with_resolutions=lambda r: SimpleNamespace(mentions=(mention,), resolutions=r),
    )
    docs = (
        AuthorizedDocument(id="doc-a", name="ActA.pdf", status="ready", active_ingestion_run_id="run-a"),
        AuthorizedDocument(id="doc-b", name="ActB.pdf", status="ready", active_ingestion_run_id="run-b"),
    )
    plan = SimpleNamespace(
        standalone_query="ตามมาตรา ๔ กฎหมายนี้ไม่ใช้บังคับแก่กรณีใดบ้าง?",
        resolved_documents=docs,
        answer_spec=AnswerSpecification(AnswerShape.RECORDS, scope={"subject": "พระราชบัญญัติ"}),
    )
    parents = (
        RetrievedParentChunk(id="parent-a", document_id="doc-a", document_name="ActA.pdf", ingestion_run_id="run-a", chunk_index=1, text="มาตรา ๔\n..."),
        RetrievedParentChunk(id="parent-b", document_id="doc-b", document_name="ActB.pdf", ingestion_run_id="run-b", chunk_index=1, text="มาตรา ๔\n..."),
    )
    trace = {"candidate_decisions": []}
    proofs = {}
    result = await _narrow_locator_by_ownership(
        locator=locator, parents=parents, plan=plan,
        authorized_document_ids=("doc-a", "doc-b"), trace=trace,
        proof_context=proofs, organization_id="org", bot_id="bot", supabase=None,
    )
    # Ambiguous locator without proven document identity must return None
    assert result is None
