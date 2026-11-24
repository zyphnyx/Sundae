"""Synthetic tests for Commit 32: same-script Thai natural-title recovery & multi-year periods.

Failure classes covered (no evaluation data):
1. MONOLINGUAL_NATURAL_TITLE_FALSE_CLARIFICATION (reordered/paraphrased/descriptor-augmented Thai natural titles recover uniquely when planner selects 1 doc with >=0.7 confidence and zero contradictions).
2. MULTI_YEAR_SURFACE_PERIOD_MISMATCH (anchored_named_document_ids and planner recovery match any observed canonical year on a multi-year doc while rejecting wrong years).
"""
from __future__ import annotations

import pytest

from app.services.query_orchestrator import build_semantic_query_plan
from app.services.semantic_query_planner import PlannedField, SemanticDecision
from app.services.title_identity import anchored_named_document_ids
from tests.test_title_identity import _document, _identity
from dataclasses import replace


async def _run_plan(
    query: str,
    ref_text: str,
    docs: tuple,
    *,
    doc_ids: tuple[str, ...] = (),
    confidence: float = 0.92,
):
    async def planner(**_kwargs):
        return SemanticDecision(
            intent="fact_qa",
            operation="extract",
            answer_shape="scalar",
            cardinality="one",
            evidence_domains=("document_content",),
            retrieval_query=query,
            standalone_query=query,
            requested_fields=(PlannedField("rule", "Requested rule"),),
            document_reference_kind="named",
            document_reference_text=ref_text,
            scope={"document": ref_text},
            document_ids=doc_ids,
            confidence=confidence,
        )

    return await build_semantic_query_plan(
        query,
        organization_id="org-test",
        bot_id="bot-test",
        authorized_documents=docs,
        semantic_plan_fn=planner,
    )


@pytest.mark.asyncio
async def test_same_script_thai_natural_title_paraphrases_resolve_uniquely():
    doc_solar = _document("doc-solar", "solar-policy-2567-2568.pdf", "นโยบายพลังงานแสงอาทิตย์ชุมชน พ.ศ. 2568")
    doc_solar = replace(
        doc_solar,
        title_identities=(
            *doc_solar.title_identities,
            _identity("นโยบายพลังงานแสงอาทิตย์ชุมชน พ.ศ. 2567–2568"),
        ),
    )
    doc_water = _document("doc-water", "water-grid-manual.pdf", "คู่มือปฏิบัติการระบบส่งน้ำอัจฉริยะ สทช.")
    doc_harbor = _document("doc-harbor", "harbor-safety-2566.pdf", "ระเบียบความปลอดภัยท่าเรือขนส่ง พ.ศ. 2566")
    docs = (doc_solar, doc_water, doc_harbor)

    # 1. Extra natural descriptor ("ฉบับปรับปรุง") outside generic-token list + multi-year doc surface
    p1 = await _run_plan(
        "ตามนโยบายพลังงานแสงอาทิตย์ชุมชนฉบับปรับปรุง พ.ศ. 2568 มีเป้าหมายอย่างไร",
        "นโยบายพลังงานแสงอาทิตย์ชุมชนฉบับปรับปรุง พ.ศ. 2568",
        docs,
        doc_ids=("doc-solar",),
    )
    assert tuple(d.id for d in p1.resolved_documents) == ("doc-solar",)
    assert p1.clarification_reason is None

    # 2. anchored_named_document_ids directly matches either observed year (2567 or 2568) on multi-year doc
    assert anchored_named_document_ids(
        "ตามนโยบายพลังงานแสงอาทิตย์ชุมชน พ.ศ. 2567",
        docs,
        reference_text="นโยบายพลังงานแสงอาทิตย์ชุมชน พ.ศ. 2567",
    ) == ("doc-solar",)
    # Wrong year 2560 must still return empty
    assert anchored_named_document_ids(
        "ตามนโยบายพลังงานแสงอาทิตย์ชุมชน พ.ศ. 2560",
        docs,
        reference_text="นโยบายพลังงานแสงอาทิตย์ชุมชน พ.ศ. 2560",
    ) == ()

    # 3. Paraphrased Thai phrase with acronym + partial terms (reordered wording)
    p2 = await _run_plan(
        "ในคู่มือระบบส่งน้ำ สทช. ระบุเกณฑ์ตรวจวัดไว้อย่างไร",
        "คู่มือระบบส่งน้ำของ สทช.",
        docs,
        doc_ids=("doc-water",),
    )
    assert tuple(d.id for d in p2.resolved_documents) == ("doc-water",)
    assert p2.clarification_reason is None

    # 4. Path A: Unique canonical year + doc-type class + 1 matching content term with extra descriptor
    p3 = await _run_plan(
        "ตามระเบียบการเดินเรือความปลอดภัยท่าเรือ พ.ศ. 2566 ต้องตรวจอะไรบ้าง",
        "ระเบียบการเดินเรือความปลอดภัยท่าเรือ พ.ศ. 2566",
        docs,
        doc_ids=("doc-harbor",),
    )
    assert tuple(d.id for d in p3.resolved_documents) == ("doc-harbor",)
    assert p3.clarification_reason is None


@pytest.mark.asyncio
async def test_same_script_natural_title_controls_remain_fail_closed():
    doc_a = _document("doc-a", "safety-a-2566.pdf", "คู่มือความปลอดภัยโรงงานน้ำแข็ง พ.ศ. 2566")
    doc_b = _document("doc-b", "safety-b-2566.pdf", "คู่มือความปลอดภัยโรงงานทอผ้า พ.ศ. 2566")
    doc_eng = _document("doc-eng", "solar-en-2025.pdf", "Solar Microgrid Standard 2025")
    docs = (doc_a, doc_b, doc_eng)

    # 1. Wrong BE year stays CLARIFICATION (document_not_found)
    wrong_yr = await _run_plan(
        "ตามคู่มือความปลอดภัยโรงงานน้ำแข็ง พ.ศ. 2561 ต้องทำอะไร",
        "คู่มือความปลอดภัยโรงงานน้ำแข็ง พ.ศ. 2561",
        docs,
        doc_ids=("doc-a",),
    )
    assert wrong_yr.clarification_reason == "document_not_found" and wrong_yr.resolved_documents == ()

    # 2. Competing docs matching another doc's distinguishing qualifier ("ทอผ้า" vs planner guess doc-a) stays CLARIFICATION
    cross_qualifier = await _run_plan(
        "ตามคู่มือความปลอดภัยโรงงานทอผ้าสำหรับชุมชน พ.ศ. 2566",
        "คู่มือความปลอดภัยโรงงานทอผ้าสำหรับชุมชน พ.ศ. 2566",
        docs,
        doc_ids=("doc-a",),
    )
    assert cross_qualifier.clarification_reason == "document_not_found" and cross_qualifier.resolved_documents == ()

    # 3. Nonexistent Thai title sharing only 1 vague/generic word stays CLARIFICATION
    nonexistent = await _run_plan(
        "ตามกฎหมายคุ้มครองลิขสิทธิ์ดิจิทัล พ.ศ. 2566 มีข้อห้ามใด",
        "กฎหมายคุ้มครองลิขสิทธิ์ดิจิทัล พ.ศ. 2566",
        docs,
        doc_ids=("doc-a",),
    )
    assert nonexistent.clarification_reason == "document_not_found" and nonexistent.resolved_documents == ()

    # 4. Conflicting acronym / unknown code stays CLARIFICATION
    bad_acr = await _run_plan(
        "ตามมาตรฐาน ISO 99999 ของ Microgrid 2025",
        "Solar Microgrid ISO Standard 2025",
        docs,
        doc_ids=("doc-eng",),
    )
    assert bad_acr.clarification_reason == "document_not_found" and bad_acr.resolved_documents == ()

    # 5. Missing explicit filename stays CLARIFICATION even when planner guessed doc_ids
    missing_file = await _run_plan(
        "From Fake_Report_2025.pdf, summarize limits",
        "Fake_Report_2025.pdf",
        docs,
        doc_ids=("doc-eng",),
    )
    assert missing_file.clarification_reason == "document_not_found" and missing_file.resolved_documents == ()

    # 6. Fictional EN document marker stays CLARIFICATION
    fictional = await _run_plan(
        "Under the Fictional Solar Microgrid Standard 2025, what limits apply?",
        "Fictional Solar Microgrid Standard 2025",
        docs,
        doc_ids=("doc-eng",),
    )
    assert fictional.clarification_reason == "document_not_found" and fictional.resolved_documents == ()
