from __future__ import annotations

from app.services.citation_utils import (
    GroundedAnswerStrategy,
    build_comparison_fallback_answer,
    finalize_grounded_answer_detailed,
    validate_comparison_grounded_claims,
)
from app.services.vector_search import RetrievedParentChunk
from app.services.answer_spec import build_answer_spec
from app.utils.query_intent import QueryIntent, classify_query


QUERY = "ขั้นตอนการเบิกค่าใช้จ่ายกับการเคลียร์เงินทดรองจ่ายต่างกันอย่างไร?"
OPERAND_A = "ขั้นตอนการเบิกค่าใช้จ่าย"
OPERAND_B = "การเคลียร์เงินทดรองจ่าย"


def _parent(parent_id: str, text: str, document_id: str = "doc-1") -> RetrievedParentChunk:
    return RetrievedParentChunk(
        id=parent_id,
        document_id=document_id,
        document_name=f"{document_id}.pdf",
        text=text,
        best_child_similarity=0.9,
        best_vector_similarity=0.9,
        best_hybrid_score=0.9,
    )


def _trace(
    parent_a: str,
    parent_b: str,
    *,
    relation: str = "difference",
) -> dict[str, object]:
    return {
        "resolution_status": "comparison_coverage_complete",
        "relation": relation,
        "operands": [OPERAND_A, OPERAND_B],
        "operand_evidence_ids": [[parent_a], [parent_b]],
        "operand_coverage": [True, True],
        "all_required_operands_covered": True,
    }


def _finance_source() -> str:
    return (
        "นโยบายการเงินและจัดซื้อ\n\n"
        "ข้อ6.ขั้นตอนคือกรอกแบบฟอร์มเบิกค่าใช้จ่าย แนบใบเสร็จส่งให้หัวหน้างานอนุมัติ "
        "แล้วส่งให้ฝ่ายการเงินดำเนินการ\n\n"
        "ข้อ8.ต้องเคลียร์เงินทดรองจ่ายภายใน 7 วันทำการหลังจบงานหรือจบทริป"
    )


def _finalize(
    answer: str,
    source_texts: list[str],
    parents: list[RetrievedParentChunk],
    trace: dict[str, object],
):
    return finalize_grounded_answer_detailed(
        answer,
        source_texts,
        source_metadata=parents,
        query_text=QUERY,
        query_intent=QueryIntent.COMPARISON,
        answer_spec=build_answer_spec(QUERY, classify_query(QUERY)),
        comparison_trace=trace,
    )


def test_same_parent_comparison_accepts_labeled_predicates_and_preserves_coverage():
    source = _finance_source()
    parent = _parent("parent-finance", source)
    answer = (
        f"- {OPERAND_A} คือกรอกแบบฟอร์มเบิกค่าใช้จ่าย แนบใบเสร็จส่งให้หัวหน้างานอนุมัติ "
        f"แล้วส่งให้ฝ่ายการเงินดำเนินการ [1]\n"
        f"- {OPERAND_B} ต้องเคลียร์เงินภายใน 7 วันทำการหลังจบงานหรือจบทริป [1]"
    )

    validation = validate_comparison_grounded_claims(
        answer,
        [source],
        comparison_trace=_trace(parent.id, parent.id),
        source_metadata=[parent],
    )
    finalized = _finalize(answer, [source], [parent], _trace(parent.id, parent.id))

    assert validation["accepted"] is True
    assert validation["operand_coverage"] == [True, True]
    assert validation["operand_source_ids"] == [[1], [1]]
    assert finalized.answer == answer
    assert finalized.strategy is GroundedAnswerStrategy.VALIDATED_MODEL
    assert finalized.comparison_validation["all_required_operands_covered"] is True


def test_descriptive_comparison_does_not_require_an_inferred_relation_sentence():
    source = _finance_source()
    parent = _parent("parent-finance", source)
    answer = (
        f"- {OPERAND_A}: คือกรอกแบบฟอร์มเบิกค่าใช้จ่าย แนบใบเสร็จส่งให้หัวหน้างานอนุมัติ "
        f"แล้วส่งให้ฝ่ายการเงินดำเนินการ [1]\n"
        f"- {OPERAND_B}: ต้องเคลียร์เงินภายใน 7 วันทำการหลังจบงานหรือจบทริป [1]"
    )

    finalized = _finalize(answer, [source], [parent], _trace(parent.id, parent.id))

    assert finalized.answer == answer
    assert finalized.acceptance is not None
    assert finalized.acceptance.query_satisfied is True


def test_comparison_rejects_changed_duration():
    source = _finance_source()
    parent = _parent("parent-finance", source)
    answer = (
        f"- {OPERAND_A}: คือกรอกแบบฟอร์มเบิกค่าใช้จ่าย แนบใบเสร็จส่งให้หัวหน้างานอนุมัติ "
        f"แล้วส่งให้ฝ่ายการเงินดำเนินการ [1]\n"
        f"- {OPERAND_B}: ต้องเคลียร์เงินภายใน 8 วันทำการหลังจบงานหรือจบทริป [1]"
    )

    validation = validate_comparison_grounded_claims(
        answer,
        [source],
        comparison_trace=_trace(parent.id, parent.id),
        source_metadata=[parent],
    )

    assert validation["accepted"] is False
    assert validation["first_failure"] in {
        "claim_not_exactly_grounded",
        "claim_numeric_value_mismatch",
    }


def test_comparison_rejects_condition_omission():
    source = _finance_source()
    parent = _parent("parent-finance", source)
    answer = (
        f"- {OPERAND_A}: คือกรอกแบบฟอร์มเบิกค่าใช้จ่าย แนบใบเสร็จส่งให้หัวหน้างานอนุมัติ "
        f"แล้วส่งให้ฝ่ายการเงินดำเนินการ [1]\n"
        f"- {OPERAND_B}: ต้องเคลียร์เงินภายใน 7 วันทำการ [1]"
    )

    validation = validate_comparison_grounded_claims(
        answer,
        [source],
        comparison_trace=_trace(parent.id, parent.id),
        source_metadata=[parent],
    )

    assert validation["accepted"] is False
    assert validation["first_failure"] == "claim_condition_or_qualifier_omitted"


def test_same_parent_comparison_rejects_cross_operand_swap():
    source = _finance_source()
    parent = _parent("parent-finance", source)
    answer = (
        f"- {OPERAND_A}: ต้องเคลียร์เงินภายใน 7 วันทำการหลังจบงานหรือจบทริป [1]\n"
        f"- {OPERAND_B}: คือกรอกแบบฟอร์มเบิกค่าใช้จ่าย แนบใบเสร็จส่งให้หัวหน้างานอนุมัติ "
        f"แล้วส่งให้ฝ่ายการเงินดำเนินการ [1]"
    )

    validation = validate_comparison_grounded_claims(
        answer,
        [source],
        comparison_trace=_trace(parent.id, parent.id),
        source_metadata=[parent],
    )

    assert validation["accepted"] is False
    assert validation["first_failure"] in {
        "claim_not_exactly_grounded",
        "claim_condition_or_qualifier_omitted",
    }


def test_different_documents_keep_physical_citation_ownership():
    source_a = "Expense claim process: complete the form and attach receipts."
    source_b = (
        "Advance clearing: clear the advance within 7 business days "
        "after the trip."
    )
    parent_a = _parent("parent-a", source_a, "doc-a")
    parent_b = _parent("parent-b", source_b, "doc-b")
    trace = {
        "relation": "difference",
        "operands": ["Expense claim", "Advance clearing"],
        "operand_evidence_ids": [[parent_a.id], [parent_b.id]],
        "operand_coverage": [True, True],
    }
    answer = (
        "- Expense  claim: complete the form and attach receipts. [1]\n"
        "- Advance clearing: clear the advance within 7 business days after the trip. [2]"
    )

    validation = validate_comparison_grounded_claims(
        answer,
        [source_a, source_b],
        comparison_trace=trace,
        source_metadata=[parent_a, parent_b],
    )

    assert validation["accepted"] is True
    assert validation["operand_source_ids"] == [[1], [2]]


def test_source_owned_explicit_relation_is_allowed():
    source = (
        "ข้อ6.ขั้นตอนคือกรอกแบบฟอร์มเบิกค่าใช้จ่าย\n\n"
        "ข้อ8.ต้องเคลียร์เงินทดรองจ่ายภายใน 7 วันทำการหลังจบงาน\n\n"
        "ข้อ9.ทั้งสองขั้นตอนแตกต่างกันตามเอกสาร"
    )
    parent = _parent("parent-finance", source)
    answer = (
        f"- {OPERAND_A}: คือกรอกแบบฟอร์มเบิกค่าใช้จ่าย [1]\n"
        f"- {OPERAND_B}: ต้องเคลียร์เงินภายใน 7 วันทำการหลังจบงาน [1]\n"
        "- ข้อ9.ทั้งสองขั้นตอนแตกต่างกันตามเอกสาร [1]"
    )

    validation = validate_comparison_grounded_claims(
        answer,
        [source],
        comparison_trace=_trace(parent.id, parent.id),
        source_metadata=[parent],
    )

    assert validation["accepted"] is True
    assert validation["relation_claims"][0]["relation_ownership"] == "source_explicit"


def test_missing_operand_evidence_fails_closed_even_when_parent_is_shared():
    source = _finance_source()
    parent = _parent("parent-finance", source)
    trace = _trace(parent.id, parent.id)
    trace["operand_evidence_ids"] = [[parent.id], []]

    validation = validate_comparison_grounded_claims(
        f"- {OPERAND_A}: คือกรอกแบบฟอร์มเบิกค่าใช้จ่าย [1]",
        [source],
        comparison_trace=trace,
        source_metadata=[parent],
    )

    assert validation["accepted"] is False
    assert validation["first_failure"] == "operand_evidence_not_in_final_context"


def test_negation_reversal_is_not_hidden_by_comparison_labels():
    source = "ข้อ 1. การทำรายการนี้ไม่อนุญาตให้เผยแพร่ข้อมูล"
    parent = _parent("parent-security", source)
    trace = {
        "relation": "difference",
        "operands": ["รายการนี้", "เผยแพร่ข้อมูล"],
        "operand_evidence_ids": [[parent.id], [parent.id]],
        "operand_coverage": [True, True],
    }
    answer = "- รายการนี้: อนุญาตให้เผยแพร่ข้อมูล [1]\n- เผยแพร่ข้อมูล: ไม่พบข้อมูล [1]"

    validation = validate_comparison_grounded_claims(
        answer,
        [source],
        comparison_trace=trace,
        source_metadata=[parent],
    )

    assert validation["accepted"] is False
    assert validation["first_failure"] in {
        "claim_polarity_or_condition_omitted",
        "claim_condition_or_qualifier_omitted",
        "claim_not_exactly_grounded",
    }


def test_overlapping_operand_labels_are_rejected_as_ambiguous():
    source_a = "Policy requires written approval."
    source_b = "Security policy requires MFA."
    parent_a = _parent("parent-a", source_a, "doc-a")
    parent_b = _parent("parent-b", source_b, "doc-b")
    trace = {
        "relation": "difference",
        "operands": ["Policy", "Security policy"],
        "operand_evidence_ids": [[parent_a.id], [parent_b.id]],
        "operand_coverage": [True, True],
    }

    validation = validate_comparison_grounded_claims(
        "- Security policy: requires MFA. [2]",
        [source_a, source_b],
        comparison_trace=trace,
        source_metadata=[parent_a, parent_b],
    )

    assert validation["accepted"] is False
    assert validation["first_failure"] == "claim_operand_ownership_ambiguous"


def test_comparison_rejects_wrong_physical_citation_without_remapping():
    source_a = "ข้อ 1 ขั้นตอน Alpha คือกรอกแบบฟอร์มและส่งให้หัวหน้าอนุมัติ"
    source_b = "ข้อ 2 ขั้นตอน Beta ต้องเคลียร์เงินภายใน 7 วันทำการหลังจบงาน"
    parent_a = _parent("parent-a", source_a, "doc-a")
    parent_b = _parent("parent-b", source_b, "doc-b")
    answer = "- Alpha: คือกรอกแบบฟอร์มและส่งให้หัวหน้าอนุมัติ [2]\n- Beta: ต้องเคลียร์เงินภายใน 7 วันทำการหลังจบงาน [2]"
    trace = {
        "relation": "difference",
        "operands": ["Alpha", "Beta"],
        "operand_evidence_ids": [[parent_a.id], [parent_b.id]],
        "operand_coverage": [True, True],
    }

    validation = validate_comparison_grounded_claims(
        answer,
        [source_a, source_b],
        comparison_trace=trace,
        source_metadata=[parent_a, parent_b],
    )

    assert validation["accepted"] is False
    assert validation["first_failure"] == "citation_wrong_operand_ownership"


def test_unsupported_comparison_relation_is_rejected():
    source = _finance_source()
    parent = _parent("parent-finance", source)
    answer = (
        f"- {OPERAND_A}: คือกรอกแบบฟอร์มเบิกค่าใช้จ่าย แนบใบเสร็จส่งให้หัวหน้างานอนุมัติ "
        f"แล้วส่งให้ฝ่ายการเงินดำเนินการ [1]\n"
        f"- {OPERAND_B}: ต้องเคลียร์เงินภายใน 7 วันทำการหลังจบงานหรือจบทริป [1]\n"
        "- ความแตกต่างคือขั้นตอน A เร็วกว่า B [1]"
    )

    validation = validate_comparison_grounded_claims(
        answer,
        [source],
        comparison_trace=_trace(parent.id, parent.id),
        source_metadata=[parent],
    )

    assert validation["accepted"] is False
    assert validation["first_failure"] == "relation_not_independently_grounded"


def test_unsupported_comparison_fails_closed_without_answer_replacement():
    source = _finance_source()
    parent = _parent("parent-finance", source)
    trace = _trace(parent.id, parent.id)
    finalized = _finalize(
        "- ขั้นตอนการเบิกค่าใช้จ่าย: unsupported claim [1]\n"
        "- การเคลียร์เงินทดรองจ่าย: unsupported claim [1]",
        [source],
        [parent],
        trace,
    )

    assert finalized.strategy is GroundedAnswerStrategy.NO_EVIDENCE
    assert finalized.answer is None
    assert finalized.repair_trace.attempted is False


def test_wrong_citation_does_not_trigger_comparison_fallback():
    source = _finance_source()
    parent = _parent("parent-finance", source)
    finalized = _finalize(
        f"- {OPERAND_A}: unsupported claim [2]\n"
        f"- {OPERAND_B}: unsupported claim [2]",
        [source],
        [parent],
        _trace(parent.id, parent.id),
    )

    assert finalized.answer is None
    assert finalized.strategy is GroundedAnswerStrategy.NO_EVIDENCE
    assert finalized.comparison_validation["first_failure"] == "citation_invalid"


def test_unique_logical_source_is_reowned_without_comparison_repair():
    source = _finance_source()
    parent = _parent("parent-finance", source)
    finalized = _finalize(
        f"- {OPERAND_A}: คือกรอกแบบฟอร์มเบิกค่าใช้จ่าย แนบใบเสร็จส่งให้หัวหน้างานอนุมัติ "
        f"แล้วส่งให้ฝ่ายการเงินดำเนินการ [1]\n"
        f"- {OPERAND_B}: ต้องเคลียร์เงินภายใน 7 วันทำการหลังจบงานหรือจบทริป [2]",
        [source],
        [parent],
        _trace(parent.id, parent.id),
    )

    assert finalized.strategy is GroundedAnswerStrategy.VALIDATED_MODEL
    assert finalized.answer is not None
    assert finalized.answer.count("[1]") == 2
    assert "[2]" not in finalized.answer
    assert finalized.comparison_validation["accepted"] is True
    assert finalized.comparison_validation["citation_recovery"]["mode"] == (
        "evidence_owned_logical_operand_reownership"
    )
    assert finalized.comparison_validation["citation_recovery"][
        "raw_citation_attempts"
    ][0]["raw_citation_ids"] == [2]
    assert finalized.repair_trace.attempted is False


def test_fallback_helper_is_source_owned_and_physically_numbered():
    source = _finance_source()
    parent = _parent("parent-finance", source)
    fallback = build_comparison_fallback_answer(
        QUERY,
        [source],
        comparison_trace=_trace(parent.id, parent.id),
        source_metadata=[parent],
    )

    assert fallback is not None
    assert fallback.count("[1]") == 2
