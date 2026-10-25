"""Synthetic regressions for LOCATOR_OVERFILTERING_EMPTY_FALLBACK.

Failure class: LOCATOR_OVERFILTERING_EMPTY_FALLBACK
When a query contains a locator mention (such as a section/article number),
but structural locator ownership or navigation fails to establish an active boundary,
the retrieval engine should gracefully fall back to evaluating candidate parent chunks
using standard semantic/document ownership rather than discarding all hybrid candidates.
"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest

from app.services.answer_spec import AnswerShape, AnswerSpecification
from app.services.locator_navigation import StructuralNavigationResult, StructuralNavigationStatus
from app.services.query_orchestrator import build_query_plan, plan_and_retrieve
from app.services.semantic_query_planner import AuthorizedDocument
from app.services.title_identity import SourceTitleIdentity
from app.services.vector_search import RetrievedParentChunk
from app.utils.document_structure import LocatorResolution, LocatorResolutionStatus, StructuralAnchor


def _make_plan_and_locator(query: str, doc_id: str, doc_name: str, doc_title: str):
    doc = AuthorizedDocument(
        id=doc_id,
        name=doc_name,
        status="ready",
        active_ingestion_run_id="run-1",
        title_identities=(
            SourceTitleIdentity(doc_title, "first_page_heading", 1, ingestion_run_id="run-1"),
        ),
    )
    plan = build_query_plan(query)
    plan = replace(
        plan,
        resolved_documents=(doc,),
        answer_spec=AnswerSpecification(AnswerShape.SCALAR),
    )
    return plan


@pytest.mark.asyncio
async def test_locator_soft_fallback_recovers_hybrid_candidates_english(monkeypatch):
    """Synthetic Example 1: Section locator navigation fails boundary, but hybrid search has owned chunks."""
    query = "Under Delta Research Manual, what does Section 4.2 require for equipment calibration?"
    plan = _make_plan_and_locator(query, "doc-delta", "delta_manual.pdf", "Delta Research Manual")

    # Anchor exists in index, but navigation reports BOUNDARY_NOT_FOUND
    anchor = StructuralAnchor(
        document_id="doc-delta",
        document_name="delta_manual.pdf",
        ingestion_run_id="run-1",
        parent_id="p-1",
        chunk_index=3,
        raw_heading="Section 4.2",
        kind="article",
        ordinal="4",
        anchor_id="anchor-delta-42",
    )
    locator = plan.locator_plan.with_resolutions((
        LocatorResolution(
            plan.locator_plan.mentions[0],
            LocatorResolutionStatus.AMBIGUOUS,
            candidates=(anchor,),
        ),
    ))

    owned_chunk = RetrievedParentChunk(
        id="p-delta-content",
        document_id="doc-delta",
        document_name="delta_manual.pdf",
        ingestion_run_id="run-1",
        chunk_index=3,
        page_start=4,
        text="Delta Research Manual\nSection 4.2 Equipment Calibration\nCalibration must be performed bi-weekly by certified engineers.",
    )

    monkeypatch.setattr(
        "app.services.lean_retrieval.search_parent_chunks_hybrid",
        AsyncMock(return_value=[owned_chunk]),
    )
    monkeypatch.setattr(
        "app.services.lean_retrieval.fetch_active_parent_page",
        AsyncMock(side_effect=RuntimeError("Boundary fetch offline")),
    )
    navigation = AsyncMock(return_value=StructuralNavigationResult(StructuralNavigationStatus.BOUNDARY_NOT_FOUND))

    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="test-org",
        bot_id="test-bot",
        answer_path="lean",
        locator_resolver_fn=AsyncMock(return_value=locator),
        locator_navigation_fn=navigation,
        embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1] * 128)),
    )

    # Must NOT fail closed with empty parent chunks; soft fallback engages
    assert len(result.rag_result.parent_chunks) > 0
    assert result.rag_result.parent_chunks[0].id == "p-delta-content"
    assert result.rag_result.retrieval_trace.get("locator_fallback") == "semantic_candidates"


@pytest.mark.asyncio
async def test_locator_soft_fallback_recovers_hybrid_candidates_thai(monkeypatch):
    """Synthetic Example 2: Thai clause locator navigation unproven, but hybrid search has owned chunks."""
    query = "ตามระเบียบศูนย์วิจัยธารา ข้อ ๑๒ กำหนดขั้นตอนการจัดเก็บตัวอย่างน้ำอย่างไร"
    plan = _make_plan_and_locator(query, "doc-thara", "thara_rule.pdf", "ระเบียบศูนย์วิจัยธารา")

    # Anchor exists, but ownership narrowing is unproven (e.g. title spacing mismatch)
    anchor = StructuralAnchor(
        document_id="doc-thara",
        document_name="thara_rule.pdf",
        ingestion_run_id="run-1",
        parent_id="p-thara-anchor",
        chunk_index=2,
        raw_heading="ข้อ ๑๒",
        kind="article",
        ordinal="12",
        anchor_id="anchor-thara-12",
    )
    locator = plan.locator_plan.with_resolutions((
        LocatorResolution(
            plan.locator_plan.mentions[0],
            LocatorResolutionStatus.AMBIGUOUS,
            candidates=(anchor,),
        ),
    ))

    owned_chunk = RetrievedParentChunk(
        id="p-thara-content",
        document_id="doc-thara",
        document_name="thara_rule.pdf",
        ingestion_run_id="run-1",
        chunk_index=2,
        page_start=3,
        text="ระเบียบศูนย์วิจัยธารา\nข้อ ๑๒ การจัดเก็บตัวอย่างน้ำต้องดำเนินการในขวดแก้วปลอดเชื้อและแช่เย็นทันที",
    )

    monkeypatch.setattr(
        "app.services.lean_retrieval.search_parent_chunks_hybrid",
        AsyncMock(return_value=[owned_chunk]),
    )
    monkeypatch.setattr(
        "app.services.lean_retrieval.fetch_active_parent_page",
        AsyncMock(side_effect=RuntimeError("Boundary fetch offline")),
    )
    navigation = AsyncMock(return_value=StructuralNavigationResult(StructuralNavigationStatus.NOT_FOUND))

    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="test-org",
        bot_id="test-bot",
        answer_path="lean",
        locator_resolver_fn=AsyncMock(return_value=locator),
        locator_navigation_fn=navigation,
        embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1] * 128)),
    )

    # Must deliver the owned chunk via semantic locator fallback
    assert len(result.rag_result.parent_chunks) > 0
    assert result.rag_result.parent_chunks[0].id == "p-thara-content"
    assert result.rag_result.retrieval_trace.get("locator_fallback") == "semantic_candidates"


def test_page_furniture_standalone_counter_not_treated_as_title():
    from app.services.title_identity import is_page_furniture_title
    assert is_page_furniture_title("หน้า ๑") is True
    assert is_page_furniture_title("Page 1") is True
    assert is_page_furniture_title("หน้า ๒ ของ ๑๒") is True
    assert is_page_furniture_title("ระเบียบกระทรวงการคลัง") is False


def test_matches_context_thai_administrative_regulation_abbreviations():
    from app.services.lean_retrieval import _matches_context
    full_title = "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ"
    assert _matches_context(full_title, "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างฯ") is True
    assert _matches_context(full_title, "ระเบียบจัดซื้อจัดจ้างฯ") is True
    assert _matches_context(full_title, "ระเบียบการเงินการคลังสวนผลไม้") is False


def test_negative_proposition_across_adjacent_quotes():
    """Negative proposition split across adjacent span quotes must be supported."""
    from app.services.lean_verification import negative_proposition_fragments, quote_key, _is_entity_in_text
    q1 = "ในการซื้อหรือจ้างครั้งเดียวกัน ห้ามแต่งตั้งผู้ที่เป็นกรรมการพิจารณาผลการประกวดราคา"
    q2 = "อิเล็กทรอนิกส์ กรรมการพิจารณาผลการสอบราคา หรือกรรมการซื้อหรือจ้างโดยวิธีคัดเลือก เป็นกรรมการตรวจรับพัสดุ"
    claim = "ห้ามแต่งตั้งผู้ที่เป็นกรรมการพิจารณาผลการประกวดราคาอิเล็กทรอนิกส์ กรรมการพิจารณาผลการสอบราคา หรือกรรมการซื้อหรือจ้างโดยวิธีคัดเลือก เป็นกรรมการตรวจรับพัสดุ"
    prop = negative_proposition_fragments(quote_key(claim))[0]
    joined = q1 + " " + q2
    joined_frags = negative_proposition_fragments(quote_key(joined))
    assert any(_is_entity_in_text(prop, s) for s in joined_frags)


@pytest.mark.asyncio
async def test_retained_open_collection_delivered_when_locator_fallback():
    """When a query mentions a locator that falls back to semantic candidates,
    verified open-collection facts must be delivered rather than rejected."""
    from app.services.lean_answer import finalize_lean_response
    from tests.test_field_scope_completeness import setup, review
    source = "Under Clause 1.4, required items are Alpha, Beta, and Gamma."
    p, raw = setup(source, [source], allow_partial=False)
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=replace(p.plan.answer_spec, cardinality="many"),
        ),
        rag_result=replace(
            p.rag_result,
            retrieval_trace={"locator_fallback": "semantic_candidates"},
        ),
    )
    verdict = review([True], [1])
    verdict.return_value.collection_complete = False
    result = await finalize_lean_response(raw, p, review_fn=verdict)
    assert result.answer is not None
    assert result.rejection_reason is None
    assert "Alpha, Beta, and Gamma" in result.answer


def test_entity_supported_across_adjacent_quotes():
    """Synthetic: Entity split across adjacent OCR span quotes must be supported."""
    from app.services.lean_verification import is_entity_supported_by_quotes
    q1 = "ห้ามมิให้เก็บรวบรวมข้อมูลส่วนบุคคลเกี่ยวกับเชื้อชาติ เผ่าพันธุ์ ความคิดเห็น"
    q2 = "ทางการเมือง ความเชื่อในลัทธิ ศาสนาหรือปรัชญา พฤติกรรมทางเพศ"
    assert not is_entity_supported_by_quotes("ความคิดเห็นทางการเมือง", [q1])
    assert not is_entity_supported_by_quotes("ความคิดเห็นทางการเมือง", [q2])
    assert is_entity_supported_by_quotes("ความคิดเห็นทางการเมือง", [q1, q2])


def test_heading_negation_polarity_propagation_thai_exceptions():
    """Synthetic: Parent heading ending in 'เว้นแต่' propagates negative polarity to list items."""
    from app.services.lean_verification import _local_negative_header_for_item
    parent_text = (
        "มาตรา ๒๖ ห้ามมิให้เก็บรวบรวมข้อมูลส่วนบุคคล เว้นแต่\n"
        "(๑) เพื่อป้องกันอันตราย\n"
        "(๒) เป็นการดำเนินกิจกรรมชอบด้วยกฎหมาย"
    )
    s0_end = len("มาตรา ๒๖ ห้ามมิให้เก็บรวบรวมข้อมูลส่วนบุคคล เว้นแต่")
    s1_start = s0_end + 1
    s1_end = s1_start + len("(๑) เพื่อป้องกันอันตราย")
    spans = [
        {"span_id": "s1.b1", "source": 1, "start": 0, "end": s0_end, "role": None},
        {"span_id": "s1.b2", "source": 1, "start": s1_start, "end": s1_end, "role": None},
    ]
    res = _local_negative_header_for_item(spans[1], spans, parent_text)
    assert res is not None
    candidate, text, body = res
    assert candidate["span_id"] == "s1.b1"
    assert "ห้ามมิให้" in text


@pytest.mark.asyncio
async def test_retained_open_collection_delivered_with_structural_locator():
    """Synthetic: Open collection under a structural locator delivers verified partial facts."""
    from app.services.lean_answer import finalize_lean_response
    from tests.test_field_scope_completeness import setup, review
    from app.utils.document_structure import LocatorMention, LocatorPlan
    source = "Under Clause 166, approved collateral includes Cash, Thai Govt Bonds, and Bank Guarantees."
    p, raw = setup(source, [source], allow_partial=False)
    mention = LocatorMention(raw_text="Clause 166", span=(6, 16), kind="article", ordinal="166")
    locator_plan = LocatorPlan(mentions=(mention,), resolutions=())
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=replace(p.plan.answer_spec, cardinality="many"),
        ),
        locator_plan=locator_plan,
    )
    verdict = review([True], [1])
    verdict.return_value.collection_complete = False
    result = await finalize_lean_response(raw, p, review_fn=verdict)
    assert result.answer is not None
    assert result.rejection_reason is None
    assert "approved collateral" in result.answer.lower() or "cash" in result.answer.lower()


def test_dotted_hierarchical_ordinal_extraction_and_resolution():
    """Synthetic: Dotted hierarchical ordinals (e.g. Section 4.2, ข้อ 2.1.3) resolve without collapsing to root."""
    from app.utils.document_structure import extract_explicit_locator_mentions, extract_structural_anchors
    from app.services.locator_resolver import _resolve_one
    mentions_en = extract_explicit_locator_mentions("In Section 4.2 of the Harbor Manual, what is specified?")
    assert len(mentions_en) == 1 and mentions_en[0].ordinal == "4.2"
    mentions_th = extract_explicit_locator_mentions("ตามข้อ 2.1.3 ของคู่มือท่าเรือ ต้องดำเนินการอย่างไร?")
    assert len(mentions_th) == 1 and mentions_th[0].ordinal == "2.1.3"

    anchors = extract_structural_anchors(
        "4.2 Harbor Valve Calibration\nAll valves must be calibrated weekly.\n2.1.3. การจัดเก็บอุปกรณ์สำรอง\nให้จัดเก็บในคลังสินค้า",
        document_id="doc-harbor",
        ingestion_run_id="run-1",
        parent_id="p-1",
        chunk_index=0,
    )
    res_en = _resolve_one(mentions_en[0], anchors, scopes_by_anchor_id={})
    assert res_en.status.value == "resolved" and res_en.selected[0].ordinal == "4.2"
    res_th = _resolve_one(mentions_th[0], anchors, scopes_by_anchor_id={})
    assert res_th.status.value == "resolved" and res_th.selected[0].ordinal == "2.1.3"


def test_wrapped_statutory_paragraph_citation_not_treated_as_heading():
    """Synthetic: A line-wrapped citation like 'มาตรา ๑๒ วรรคสอง' must not create a false structural heading."""
    from app.utils.document_structure import extract_structural_anchors
    text = (
        "มาตรา ๑๕ ผู้ดูแลคลังสินค้ามีหน้าที่ดังต่อไปนี้\n"
        "(๑) ตรวจสอบบัญชีพัสดุและให้นำความใน\n"
        "มาตรา ๑๒ วรรคสอง มาใช้บังคับโดยอนุโลม\n"
        "(๒) รายงานผลการตรวจสอบต่อผู้อำนวยการ"
    )
    anchors = extract_structural_anchors(
        text, document_id="doc-statute", ingestion_run_id="run-1", parent_id="p-1", chunk_index=0,
    )
    assert [a.ordinal for a in anchors] == ["15"]


def test_coordinated_subsection_locator_document_context():
    """Synthetic: Coordinated subsections like 'Article 9(1) and 9(2) of the Orbit Charter' preserve document context."""
    from app.services.lean_retrieval import _locator_document_context
    ctx = _locator_document_context("Under Article 9(1) and 9(2) of the Orbit Charter, how are roles separated?")
    assert ctx == "Orbit Charter"


def test_duplicate_thai_combining_marks_and_ocr_noise_normalized():
    """Synthetic: Duplicate Thai combining marks and adjacent Latin Extended OCR noise are normalized."""
    from app.utils.text_normalization import normalize_known_ocr_artifacts
    corrupted = "การตรววจสอบคุุณภาพที่ęอยู่่\ufffdในเกณฑ์์ปกติิโดยไม่มีีการคัดออก"
    cleaned = normalize_known_ocr_artifacts(corrupted)
    assert "อยู่ในเกณฑ์ปกติโดยไม่มีการคัดออก" in cleaned
    assert "ที่อยู่ใน" in cleaned


def test_planner_strips_internal_table_reference_and_preserves_thai_retrieval():
    """Synthetic: Bare table/figure references are not treated as document names, and Thai query language is kept."""
    from app.services.semantic_query_planner import parse_semantic_decision, AuthorizedDocument, authorized_document_handles
    docs = (AuthorizedDocument(id="doc-1", name="harbor-guide.pdf", status="ready", active_ingestion_run_id="run-1"),)
    handle = next(iter(authorized_document_handles(docs)))
    payload = {
        "intent": "fact_qa",
        "operation": "extract",
        "answer_shape": "scalar",
        "cardinality": "one",
        "evidence_domains": ["document_content"],
        "retrieval_query": "harbor pressure classification table 8",
        "standalone_query": "ตามตารางที่ 8 การจำแนกระดับแรงดันในท่อกำหนดไว้อย่างไร?",
        "subject": "การจำแนกระดับแรงดัน",
        "requested_fields": [{"key": "แรงดัน", "description": "ระดับแรงดัน", "required": True}],
        "scope": {"document": "ตารางที่ 8"},
        "qualifiers": [],
        "relations": [],
        "filters": [],
        "document_handles": [handle],
        "clarification_reason": None,
        "comparison_terms": [],
        "allow_partial": False,
        "confidence": 0.95,
        "document_reference": {"kind": "named", "text": "ตารางที่ 8"},
    }
    decision = parse_semantic_decision(
        payload,
        user_query="ตามตารางที่ 8 การจำแนกระดับแรงดันในท่อกำหนดไว้อย่างไร?",
        authorized_documents=docs,
        require_handles=True,
    )
    assert decision.document_reference_kind == "none"
    assert decision.document_reference_text is None
    assert "document" not in decision.scope
    assert "ตารางที่ 8" in decision.retrieval_query



