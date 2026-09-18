"""B1 generic abstention canonicalization and finalization safety contracts."""

from __future__ import annotations

from dataclasses import replace

import pytest

from app.services.citation_utils import GroundedAnswerStrategy
from app.services.grounded_answer import finalize_generated_answer
from app.services.llm_generator import (
    NO_EVIDENCE_MESSAGE,
    normalize_grounded_refusal,
)
from tests.test_grounded_answer import _planned


@pytest.mark.parametrize(
    "response",
    [
        NO_EVIDENCE_MESSAGE,
        f"- {NO_EVIDENCE_MESSAGE}",
        f"• {NO_EVIDENCE_MESSAGE}",
        f"\r\n\t-\t{NO_EVIDENCE_MESSAGE}\r\n",
        f"\u00a0•\u00a0{NO_EVIDENCE_MESSAGE}\u00a0",
        f"ขออภัย {NO_EVIDENCE_MESSAGE} [1]",
    ],
)
def test_normalize_grounded_refusal_accepts_only_bounded_presentation_variants(
    response: str,
) -> None:
    citation_count = 1 if "[1]" in response else None
    assert normalize_grounded_refusal(response, citation_count=citation_count) == (
        NO_EVIDENCE_MESSAGE
    )


@pytest.mark.parametrize(
    "response",
    [
        f"{NO_EVIDENCE_MESSAGE} แต่คำตอบคือ 500 บาท",
        f"- {NO_EVIDENCE_MESSAGE}\n- คาดว่าน่าจะเป็น 500 บาท",
        f"หมายเหตุ: {NO_EVIDENCE_MESSAGE}",
        f"{NO_EVIDENCE_MESSAGE} [99]",
        f"{NO_EVIDENCE_MESSAGE} [1] แต่พบข้อมูลในภาคผนวก",
        "ข้อมูลนี้ไม่ค่อยมีในเอกสาร",
        "น่าจะไม่มีข้อมูล",
        "ผมหาไม่เจอ",
        "ไม่พบข้อมูลในเอกสารบางส่วน",
        "no information found in the document",
    ],
)
def test_normalize_grounded_refusal_rejects_substantive_or_uncontracted_content(
    response: str,
) -> None:
    assert normalize_grounded_refusal(response, citation_count=1) == response


def test_normalize_grounded_refusal_rejects_citation_when_no_source_can_own_it() -> None:
    response = f"{NO_EVIDENCE_MESSAGE} [1]"
    assert normalize_grounded_refusal(response, citation_count=0) == response


@pytest.mark.parametrize(
    "response",
    [
        NO_EVIDENCE_MESSAGE,
        f"- {NO_EVIDENCE_MESSAGE}",
        f"• {NO_EVIDENCE_MESSAGE}",
        f"\r\n  - {NO_EVIDENCE_MESSAGE}  \r\n",
        f"{NO_EVIDENCE_MESSAGE} [1]",
    ],
)
def test_finalizer_converges_safe_abstention_variants_to_one_disposition(
    response: str,
) -> None:
    result = finalize_generated_answer(response, _planned())

    assert result.answer == NO_EVIDENCE_MESSAGE
    assert result.strategy is GroundedAnswerStrategy.NO_EVIDENCE
    assert result.parent_chunks == ()
    assert result.rejection_reason is None


@pytest.mark.parametrize(
    "response",
    [
        f"{NO_EVIDENCE_MESSAGE} แต่คำตอบคือ 500 บาท",
        f"- {NO_EVIDENCE_MESSAGE}\n- วงเงินคือ 500 บาท",
        f"หมายเหตุ: {NO_EVIDENCE_MESSAGE}",
        f"{NO_EVIDENCE_MESSAGE} [99]",
    ],
)
def test_finalizer_does_not_hide_extra_content_as_abstention(response: str) -> None:
    result = finalize_generated_answer(response, _planned())

    assert result.answer != NO_EVIDENCE_MESSAGE
    assert result.strategy is not GroundedAnswerStrategy.NO_EVIDENCE


def test_substantive_cited_answer_keeps_normal_grounding_and_citation_requirements() -> None:
    result = finalize_generated_answer(
        "- บริษัทมีทุนจดทะเบียน 100 บาท [1]",
        _planned(authoritative=True),
    )

    assert result.answer == "- บริษัทมีทุนจดทะเบียน 100 บาท [1]"
    assert result.strategy is GroundedAnswerStrategy.VALIDATED_MODEL
    assert result.parent_chunks
    assert result.rejection_reason is None


def test_source_quality_does_not_turn_canonical_abstention_into_substantive_fallback() -> None:
    degraded_source = "\n".join(
        [
            "หมวดที่ 8 บทเพิ่มเติม",
            "กับจดทะเบียนเมื่อ2 3 พ.A. 2566",
            "กับจดทะเบียนเมื่อ2 3 พ.A. 2566",
            "กับจดทะเบียนเมื่อ2 3 พ.A. 2566",
            "บริษัก โกรกบนาคมแห่อชาติ จำกัด Nationel Telecom",
            "Ref:11008664006188",
        ]
    )
    planned = _planned("สรุปหมวดที่ 8", source_text=degraded_source)
    structural_parent = replace(
        planned.rag_result.parent_chunks[0],
        structurally_required=True,
        structural_group_ids=("scope-8",),
        structural_scope_id="scope-8",
        structural_slice_id="slice-8",
    )
    planned = replace(
        planned,
        rag_result=replace(
            planned.rag_result,
            parent_chunks=[structural_parent],
        ),
    )
    result = finalize_generated_answer(f"- {NO_EVIDENCE_MESSAGE}", planned)

    assert result.answer == NO_EVIDENCE_MESSAGE
    assert result.strategy is GroundedAnswerStrategy.NO_EVIDENCE
    assert result.parent_chunks == ()
