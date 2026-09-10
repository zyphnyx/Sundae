from __future__ import annotations

import pytest

import app.services.citation_utils as citation_utils
from app.services.citation_utils import (
    _claim_evidence_answer,
    _canonical_supporting_spans,
    finalize_grounded_answer_detailed,
)
from app.services.evidence_slots import (
    CanonicalAnswerDraft,
    CanonicalClaimDraft,
    EvidenceSlot,
    EvidenceSlotPlan,
    EvidenceEdge,
    ClaimSupportState,
    SlotRequirement,
)
from app.services.query_orchestrator import build_query_plan


def _finalize(
    raw_answer: str,
    sources: list[str],
    query: str,
    *,
    evidence_slot_plan: EvidenceSlotPlan | None = None,
    answer_spec=None,
):
    plan = build_query_plan(query)
    return finalize_grounded_answer_detailed(
        raw_answer,
        sources,
        query_text=query,
        query_intent=plan.effective_intent,
        answer_contract=plan.answer_contract,
        answer_spec=answer_spec if answer_spec is not None else plan.answer_spec,
        evidence_slot_plan=(
            evidence_slot_plan
            if evidence_slot_plan is not None
            else plan.evidence_slot_plan
        ),
    )


def _single_required_slot_plan(
    query: str,
    *,
    expected_result_count: int | None = None,
) -> EvidenceSlotPlan:
    return EvidenceSlotPlan(
        slots=(
            EvidenceSlot(
                slot_id="slot-single-required",
                subject=None,
                property="answer",
                request_text=query,
                retrieval_query=query,
                requirement=SlotRequirement.REQUIRED,
                ordinal=0,
            ),
        ),
        expected_result_count=expected_result_count,
    )


def test_supported_out_of_scope_scalar_is_scope_pruned() -> None:
    query = "How long are incident records retained?"
    raw_answer = (
        "- The retention period for incident records is 18 months [1].\n"
        "- Legal hold overrides the standard archival period [2]."
    )
    sources = [
        "The retention period for incident records is 18 months.",
        "Legal hold overrides the standard archival period.",
    ]

    finalized = _finalize(raw_answer, sources, query)

    assert finalized.answer == "- The retention period for incident records is 18 months [1]."
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.supported is True
    assert finalized.repair_trace.attempted is False


def test_high_relevance_unsupported_redundant_claim_is_pruned() -> None:
    query = "What is the retention period for incident records?"
    finalized = _finalize(
        "- The retention period for incident records is 18 months [1].\n"
        "- The incident-record retention policy requires an approved exception "
        "for any other period [1].",
        ["Incident records are retained for 18 months."],
        query,
    )

    assert finalized.answer == "- The retention period for incident records is 18 months [1]."
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is True
    assert len(finalized.claim_answer.claims) == 1
    assert finalized.claim_answer.missing_slot_ids == ()
    assert all(
        claim.support_state.value == "supported"
        for claim in finalized.claim_answer.claims
    )


def test_supported_unassigned_claim_is_not_silently_pruned(monkeypatch) -> None:
    query = "What is the requested fact?"
    source = "Alpha is the requested fact. Beta is an additional source-owned fact."
    slot_plan = EvidenceSlotPlan(
        slots=(
            EvidenceSlot(
                slot_id="slot-required",
                subject="Alpha",
                property="field",
                request_text=query,
                retrieval_query=query,
                requirement=SlotRequirement.REQUIRED,
                ordinal=0,
            ),
            EvidenceSlot(
                slot_id="slot-other",
                subject="Gamma",
                property="other",
                request_text="Gamma",
                retrieval_query="Gamma",
                requirement=SlotRequirement.OPTIONAL,
                ordinal=1,
            ),
        ),
    )

    def owned_spans(_claim_text, source_indices, source_texts, **_kwargs):
        return tuple(
            source_texts[index - 1]
            for index in source_indices
            if 1 <= index <= len(source_texts)
        )

    def assigned_only(slot, claim_text, **_kwargs):
        return slot.slot_id == "slot-required" and "Alpha" in claim_text

    monkeypatch.setattr(citation_utils, "_canonical_supporting_spans", owned_spans)
    monkeypatch.setattr(citation_utils, "_slot_claim_matches", assigned_only)
    claim_answer = _claim_evidence_answer(
        "- Alpha is the requested fact [1].\n"
        "- Beta is an additional source-owned fact [1].",
        [source],
        query_text=query,
        slot_plan=slot_plan,
        source_metadata=None,
        semantic=True,
        response_bounds_satisfied=True,
        allow_pruning=True,
    )

    assert claim_answer is not None
    assert claim_answer.accepted is True
    assert len(claim_answer.claims) == 2
    assert all(
        claim.support_state is ClaimSupportState.SUPPORTED
        for claim in claim_answer.claims
    )
    assert "unassigned" in claim_answer.claims[1].slot_ids


def test_bilingual_scalar_preserves_source_owned_value_and_anchor() -> None:
    query = "โควต้ารวมของ North ในทะเบียนบุคลากรคือเท่าไร?"
    finalized = _finalize(
        "- โควต้ารวมของ North ในทะเบียนบุคลากรคือ 127 ตามข้อมูลในเอกสารอ้างอิง [1]",
        [
            "Quarterly Staff Register\n"
            "Page 3\n"
            "สรุปโควตา\n"
            "North total quota: 127"
        ],
        query,
    )

    assert finalized.answer is not None
    assert "127" in finalized.answer
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is True
    assert finalized.claim_answer.claims[0].evidence_edges
    assert "North total quota: 127" in (
        finalized.claim_answer.claims[0].evidence_edges[0].source_text
    )


def test_comparison_rejected_extra_is_pruned_without_title_reapproval() -> None:
    query = "Compare the storage and retention rows in the service limit matrix."
    raw_answer = "\n".join(
        [
            "**Storage Row Evidence**",
            "The storage row in the Service Limit Matrix specifies a limit of 50 GB, with Platform listed as the owner [1].",
            "**Retention Row Evidence**",
            "The retention row in the Service Limit Matrix indicates a limit of 18 months, with Compliance listed as the owner [1].",
            "**Evidence Sufficiency**",
            "No additional information regarding storage or retention limits exists in the provided Incident Response Handbook context [2].",
        ]
    )
    plan = build_query_plan(query)
    finalized = finalize_grounded_answer_detailed(
        raw_answer,
        [
            "Service Limit Matrix\nMetric\nLimit\nOwner\nStorage\n50 GB\nPlatform\nRetention\n18 months\nCompliance",
            "Incident Response Handbook",
        ],
        source_metadata=[{"id": "matrix-parent"}, {"id": "handbook-parent"}],
        query_text=query,
        query_intent=plan.effective_intent,
        answer_contract=plan.answer_contract,
        answer_spec=plan.answer_spec,
        evidence_slot_plan=plan.evidence_slot_plan,
        comparison_trace={
            "operands": ["storage", "retention"],
            "operand_evidence_ids": [["matrix-parent"], ["matrix-parent"]],
            "relation": "general",
        },
    )

    assert finalized.answer is not None
    assert "50 GB" in finalized.answer
    assert "18 months" in finalized.answer
    assert "No additional information" not in finalized.answer
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is True


def test_structured_record_proof_preserves_row_identity_and_edge_ownership() -> None:
    query = "List every case record with its risk tier."
    finalized = _finalize(
        "\n".join(
            [
                "- รหัสหรือชื่อรายการต้นทาง: CI-101; ระดับความเสี่ยง: Low [1]",
                "- รหัสหรือชื่อรายการต้นทาง: CI-102; ระดับความเสี่ยง: Medium [1]",
            ]
        ),
        [
            "Case Intake Records\n\n"
            "Record ID: CI-101\n\nRisk tier: Low\n\n"
            "Record ID: CI-102\n\nRisk tier: Medium"
        ],
        query,
    )

    assert finalized.answer is not None
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is True
    assert [claim.result_identity for claim in finalized.claim_answer.claims] == [
        "CI-101",
        "CI-102",
    ]
    assert all(
        edge.record_id == claim.result_identity
        for claim in finalized.claim_answer.claims
        for edge in claim.evidence_edges
    )


@pytest.mark.parametrize("serialized", [False, True])
def test_server_owned_draft_rebuilds_supported_state_without_generator_flags(monkeypatch, serialized) -> None:
    query = "What is the status of record CI-102?"
    plan = build_query_plan(query)
    source = "CASE INTAKE RECORD B\nRecord ID: CI-102\nStatus: Pending\nEffective date: 2026-08-15"
    answer = "- Record ID CI-102 has a Status of Pending [1]."
    draft = CanonicalAnswerDraft(
        claims=(
            CanonicalClaimDraft(
                text="Record ID CI-102 has a Status of Pending .",
                slot_ids=plan.evidence_slot_plan.required_slot_ids,
                evidence_edges=(
                    EvidenceEdge(
                        evidence_id="parent-1",
                        source_index=1,
                        source_text="Record ID: CI-102\nStatus: Pending",
                        document_id="document-1",
                        parent_id="parent-1",
                        source_unit_id="record:CI-102:field:status",
                        record_id="CI-102",
                        support_reason="structured_field_validation",
                    ),
                ),
                source_surface_values=("Record ID: CI-102\nStatus: Pending",),
                result_identity="CI-102",
            ),
        ),
        required_slot_ids=plan.evidence_slot_plan.required_slot_ids,
        operation=plan.evidence_slot_plan.operation,
        completeness_policy=plan.evidence_slot_plan.completeness_policy,
        rendered_answer=answer,
        provenance_mode="structured_validation",
    )

    rebuilds = []
    decodes = []
    original_rebuild = citation_utils._claim_evidence_answer_from_canonical_draft
    original_coerce = citation_utils._coerce_canonical_draft

    def rebuild(*args, **kwargs):
        rebuilds.append(kwargs)
        return original_rebuild(*args, **kwargs)

    def coerce(value):
        if isinstance(value, dict):
            decodes.append(value)
        return original_coerce(value)

    monkeypatch.setattr(citation_utils, "_claim_evidence_answer_from_canonical_draft", rebuild)
    monkeypatch.setattr(citation_utils, "_coerce_canonical_draft", coerce)
    finalized = finalize_grounded_answer_detailed(
        answer,
        [source],
        source_metadata=[
            {
                "id": "parent-1",
                "parent_id": "parent-1",
                "document_id": "document-1",
            }
        ],
        query_text=query,
        query_intent=plan.effective_intent,
        answer_contract=plan.answer_contract,
        answer_spec=plan.answer_spec,
        evidence_slot_plan=plan.evidence_slot_plan,
        canonical_draft=draft.to_dict() if serialized else draft,
    )

    assert not hasattr(draft, "supported")
    assert finalized.answer == answer
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is True
    assert finalized.claim_answer.claims[0].support_state.value == "supported"
    assert finalized.claim_answer.claims[0].result_identity == "CI-102"
    assert finalized.canonical_draft == draft
    assert len(rebuilds) == 1
    assert callable(rebuilds[0]["response_bounds_validator"])
    assert callable(rebuilds[0]["query_coverage_validator"])
    assert len(decodes) == int(serialized)


@pytest.mark.parametrize(
    "edge_overrides",
    [
        {"source_text": "Status: Approved"},
        {"document_id": "wrong-document"},
        {"record_id": "CI-999"},
    ],
)
@pytest.mark.parametrize("serialized", [False, True])
def test_server_owned_draft_wrong_quote_or_ownership_fails_closed(edge_overrides, serialized) -> None:
    query = "What is the status of record CI-102?"
    plan = build_query_plan(query)
    source = "CASE INTAKE RECORD B\nRecord ID: CI-102\nStatus: Pending"
    edge_values = {
        "evidence_id": "parent-1",
        "source_index": 1,
        "source_text": "Record ID: CI-102\nStatus: Pending",
        "document_id": "document-1",
        "parent_id": "parent-1",
        "source_unit_id": "record:CI-102:field:status",
        "record_id": "CI-102",
    }
    edge_values.update(edge_overrides)
    edge = EvidenceEdge(**edge_values)
    draft = CanonicalAnswerDraft(
        claims=(
            CanonicalClaimDraft(
                text="Record ID CI-102 has a Status of Pending .",
                slot_ids=plan.evidence_slot_plan.required_slot_ids,
                evidence_edges=(edge,),
                result_identity="CI-102",
            ),
        ),
        rendered_answer="- Record ID CI-102 has a Status of Pending [1].",
        required_slot_ids=plan.evidence_slot_plan.required_slot_ids,
    )
    finalized = finalize_grounded_answer_detailed(
        draft.rendered_answer,
        [source],
        source_metadata=[
            {"id": "parent-1", "document_id": "document-1"}
        ],
        query_text=query,
        query_intent=plan.effective_intent,
        answer_contract=plan.answer_contract,
        answer_spec=plan.answer_spec,
        evidence_slot_plan=plan.evidence_slot_plan,
        canonical_draft=draft.to_dict() if serialized else draft,
    )

    assert finalized.answer is None
    assert finalized.claim_answer is None


def test_comparison_claims_retain_distinct_required_slot_identity() -> None:
    query = "Compare the storage and retention rows in the service limit matrix."
    plan = build_query_plan(query)
    finalized = finalize_grounded_answer_detailed(
        "\n".join(
            [
                "- Storage is limited to 50 GB [1]",
                "- Retention is limited to 18 months [1]",
            ]
        ),
        [
            "Service Limit Matrix\nStorage is limited to 50 GB.\n"
            "Retention is limited to 18 months.",
        ],
        source_metadata=[{"id": "matrix-parent"}],
        query_text=query,
        query_intent=plan.effective_intent,
        answer_contract=plan.answer_contract,
        answer_spec=plan.answer_spec,
        evidence_slot_plan=plan.evidence_slot_plan,
        comparison_trace={
            "operands": ["storage", "retention"],
            "operand_evidence_ids": [["matrix-parent"], ["matrix-parent"]],
            "relation": "general",
        },
    )

    assert finalized.answer is not None
    assert finalized.claim_answer is not None
    assert all(claim.slot_ids and "unassigned" not in claim.slot_ids for claim in finalized.claim_answer.claims)
    assert set(finalized.claim_answer.satisfied_slot_ids) == set(
        finalized.claim_answer.required_slot_ids
    )


def test_supported_table_claim_is_not_replaced_by_a_lossy_extract() -> None:
    query = "What is the status of record CI-102?"
    raw_answer = "- Record ID CI-102 has a Status of Pending [1]."
    sources = [
        "CASE INTAKE RECORD B\nRecord ID: CI-102\nStatus: Pending\nEffective date: 2026-08-15"
    ]

    finalized = _finalize(raw_answer, sources, query)

    assert finalized.answer == raw_answer
    assert finalized.repair_trace.attempted is False


@pytest.mark.parametrize(
    ("query", "answer", "source"),
    [
        (
            "How long are incident records retained?",
            "- Incident records are retained for 19 months [1].",
            "Incident records are retained for 18 months.",
        ),
        (
            "What is the status of record CI-102?",
            "- Record CI-103 has status Pending [1].",
            "Record ID: CI-102\nStatus: Pending",
        ),
        (
            "Are uploads permitted?",
            "- Uploads are permitted [1].",
            "Uploads are not permitted.",
        ),
        (
            "When is access allowed?",
            "- Access is always allowed [1].",
            "Access is allowed only when approval is recorded.",
        ),
        (
            "What is the filing requirement?",
            "- The operator must file the notice [1].",
            "The operator may file the notice.",
        ),
    ],
)
def test_high_risk_semantic_mutations_fail_closed(
    query: str,
    answer: str,
    source: str,
) -> None:
    finalized = _finalize(answer, [source], query)

    assert finalized.answer is None
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.supported is False
    assert finalized.repair_trace.attempted is False


def test_cross_row_value_attachment_is_unsupported() -> None:
    finalized = _finalize(
        "- Record CI-101 has status Pending [1].",
        [
            "Record ID: CI-101\nStatus: Approved\n\n"
            "Record ID: CI-102\nStatus: Pending"
        ],
        "What is the status of record CI-101?",
    )

    assert finalized.answer is None
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.supported is False


def test_multi_source_supported_conjunction_is_compositional() -> None:
    spans = _canonical_supporting_spans(
        "Alpha has quota 12 and Beta has quota 9",
        (1, 2),
        ["Alpha quota is 12.", "Beta quota is 9."],
        query_text="Compare the Alpha and Beta quotas",
    )

    assert set(spans) == {"Alpha quota is 12.", "Beta quota is 9."}


def test_faithful_paraphrase_and_soft_hyphen_normalization_are_supported() -> None:
    finalized = _finalize(
        "- The co-operating team keeps incident records for 18 months [1].",
        ["The co\u00ad-operating team retains incident records for 18 months."],
        "How long does the co-operating team retain incident records?",
    )

    assert finalized.answer is not None
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is True


def test_required_unsupported_claim_fails_without_replacing_supported_claim() -> None:
    raw_answer = (
        "- Incident records are retained for 18 months [1].\n"
        "- Record CI-102 has status Approved [2]."
    )
    finalized = _finalize(
        raw_answer,
        [
            "Incident records are retained for 18 months.",
            "Record CI-102 has status Pending.",
        ],
        "How long are incident records retained and what is the status of record CI-102?",
    )

    assert finalized.answer is None
    assert finalized.repair_trace.attempted is False
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.missing_slot_ids
    assert "Approved" not in (finalized.claim_answer.raw_answer if finalized.claim_answer else "") or finalized.claim_answer.supported is False


def test_independently_nonseparable_unsupported_claim_fails_closed() -> None:
    finalized = _finalize(
        "- Incident records are retained for 18 months [1].\n"
        "- and incident records require legal hold approval [1].",
        ["Incident records are retained for 18 months."],
        "How long are incident records retained?",
    )

    assert finalized.answer is None
    assert finalized.claim_answer is not None
    assert any(
        claim.support_state.value != "supported"
        and claim.independently_separable is False
        for claim in finalized.claim_answer.claims
    )


def test_answer_spec_qualifier_loss_blocks_redundant_claim_pruning() -> None:
    query = (
        "Can Friday production deployment occur, and what is the approved "
        "Critical Hotfix exception?"
    )
    finalized = _finalize(
        "- Production deployment is prohibited on Friday [1].\n"
        "- Approved Critical Hotfix deployments are exempt on Friday [1].",
        ["Production deployment is prohibited on Friday."],
        query,
        evidence_slot_plan=_single_required_slot_plan(query),
    )

    assert finalized.answer is None
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.missing_slot_ids == ()
    assert finalized.claim_answer.supported is False
    assert len(finalized.claim_answer.claims) == 2


def test_expected_cardinality_loss_blocks_redundant_claim_pruning() -> None:
    query = "What are the 2 incident retention rules?"
    finalized = _finalize(
        "- Incident records are retained for 18 months [1].\n"
        "- The incident retention policy requires approved exceptions for other "
        "periods [1].",
        ["Incident records are retained for 18 months."],
        query,
        evidence_slot_plan=_single_required_slot_plan(
            query,
            expected_result_count=2,
        ),
    )

    assert finalized.answer is None
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.expected_result_count == 2
    assert finalized.claim_answer.missing_slot_ids
    assert len(finalized.claim_answer.claims) == 2


def test_friday_exception_policy_prunes_unsupported_generalization() -> None:
    query = "สามารถ deploy วันศุกร์ได้หรือไม่ และมีข้อยกเว้นอะไร?"
    finalized = _finalize(
        "- ห้าม deploy ขึ้น production ในวันศุกร์ ยกเว้นกรณี Critical Hotfix "
        "ที่ได้รับอนุมัติ [1]\n"
        "- หากต้องการ deploy ในเวลาอื่นหรือวันที่ไม่ใช่ช่วงที่กำหนด "
        "ต้องมีข้อยกเว้นที่ได้รับอนุมัติ [1]",
        [
            "ข้อ 13. การ deploy ขึ้น production ทำได้วันอังคารถึงวันพฤหัสบดี "
            "เวลา 23:00\u00ad02:00 น.\n"
            "ข้อ 14. โดยปกติห้าม deploy วันศุกร์ ยกเว้นกรณี Critical Hotfix "
            "ที่ได้รับอนุมัติ"
        ],
        query,
    )

    assert finalized.answer == (
        "- ห้าม deploy ขึ้น production ในวันศุกร์ ยกเว้นกรณี Critical Hotfix "
        "ที่ได้รับอนุมัติ [1]"
    )
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is True
    assert finalized.claim_answer.scope_covered is True
    assert finalized.claim_answer.missing_slot_ids == ()
    assert all(
        claim.support_state.value == "supported"
        for claim in finalized.claim_answer.claims
    )


def test_final_disposition_is_a_projection_of_canonical_state() -> None:
    finalized = _finalize(
        "- Incident records are retained for 18 months [1].",
        ["Incident records are retained for 18 months."],
        "How long are incident records retained?",
    )

    assert finalized.claim_answer is not None
    assert finalized.acceptance is not None
    assert finalized.answer is not None
    assert finalized.claim_answer.accepted is finalized.acceptance.passed


def test_unique_source_support_reowns_only_the_citation() -> None:
    raw_answer = "- Incident records are retained for 18 months [1]."
    finalized = _finalize(
        raw_answer,
        [
            "The office closes at 6 PM.",
            "Incident records are retained for 18 months.",
        ],
        "How long are incident records retained?",
    )

    assert finalized.answer == "- Incident records are retained for 18 months [2]."
    assert finalized.answer.replace("[2]", "[1]") == raw_answer
    assert finalized.repair_trace.attempted is False


def test_reownership_does_not_cross_a_competing_versioned_source() -> None:
    finalized = _finalize(
        "- The effective archive policy for records created in 2026 is the 2026 "
        "revision [2].\n"
        "- Its retention period is 36 months, whereas the obsolete 2025 policy "
        "had a 24-month period [1][2].",
        [
            "Archive Policy Revision 2026\n"
            "The archival period is 36 months.",
            "Archive Policy Revision 2025\n"
            "The archival period is 24 months.\n"
            "This revision is superseded by the 2026 policy when dates conflict.",
        ],
        "For a record created in 2026, identify the effective archive policy "
        "revision and its retention period rather than the obsolete revision.",
    )

    assert finalized.answer is None
    assert finalized.claim_answer is not None
    assert any(
        claim.support_state.value == "unsupported"
        for claim in finalized.claim_answer.claims
    )


def test_ambiguous_source_support_does_not_reown_a_citation() -> None:
    finalized = _finalize(
        "- Incident records are retained for 18 months [1].",
        [
            "The office closes at 6 PM.",
            "Incident records are retained for 18 months.",
            "Incident records are retained for 18 months.",
        ],
        "How long are incident records retained?",
    )

    assert finalized.answer is None
    assert finalized.repair_trace.attempted is False


def test_source_condition_can_be_preserved_across_adjacent_owned_claims() -> None:
    raw_answer = (
        "- พนักงานมีสิทธิ์ลาพักร้อน 10 วันทำการต่อปี [1]\n"
        "- ต้องทำงานครบ 1 ปีจึงจะมีสิทธิ์ใช้สิทธิลาพักร้อน [1]"
    )
    finalized = _finalize(
        raw_answer,
        ["พนักงานมีสิทธิ์ลาพักร้อน 10 วันทำการต่อปี หลังทำงานครบ 1 ปี"],
        "พนักงานลาพักร้อนได้กี่วันต่อปี และต้องทำงานครบกี่เดือนก่อนใช้สิทธิ์?",
    )

    assert finalized.answer == raw_answer
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.supported is True


def test_capability_framing_is_not_misclassified_as_stronger_modality() -> None:
    raw_answer = (
        "- The system can support native PDFs and scanned PDFs through OCR [1].\n"
        "- Uploaded native or scanned PDFs have a maximum size of 50 MB [1]."
    )
    finalized = _finalize(
        raw_answer,
        [
            "The system supports native PDFs and scanned PDFs through OCR.\n"
            "Uploaded PDF files have a maximum size of 50 MB."
        ],
        "How does the system handle native and scanned PDFs?",
    )

    assert finalized.answer == raw_answer
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.supported is True


def test_exception_and_capability_fragments_keep_one_source_owned_policy() -> None:
    raw_answer = (
        "- มีข้อยกเว้นกรณี Critical Hotfix ที่ได้รับอนุมัติเท่านั้น "
        "จึงสามารถ deploy วันศุกร์ได้ [1]"
    )
    finalized = _finalize(
        raw_answer,
        [
            "ข้อ 13. การ deploy ขึ้น production ทำได้วันอังคารถึงวันพฤหัสบดี "
            "เวลา 23:00\u00ad02:00 น.\n"
            "ข้อ 14. โดยปกติห้าม deploy วันศุกร์ ยกเว้นกรณี Critical Hotfix "
            "ที่ได้รับอนุมัติ"
        ],
        "สามารถ deploy วันศุกร์ได้หรือไม่ และมีข้อยกเว้นอะไร?",
    )

    assert finalized.answer == raw_answer
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is True
    assert all(claim.evidence_edges for claim in finalized.claim_answer.claims)


def test_identifier_heading_and_description_are_bounded_multi_fragment_support() -> None:
    raw_answer = (
        "- รายวิชา EC200 Practical Economics for Daily Life มุ่งเน้นการประยุกต์ใช้ "
        "ทฤษฎีและแนวคิดทางเศรษฐศาสตร์ในชีวิตประจำวันและเรื่องธุรกิจ [1]"
    )
    finalized = _finalize(
        raw_answer,
        [
            "1. รหัสวิชาและชื่อวิชา:\n"
            "EC200 Practical Economics for Daily Life\n\n"
            "5. คำอธิบายรายวิชา:\n"
            "ศึกษาความรู้เบื้องต้นเกี่ยวกับแนวคิดพื้นฐานทางเศรษฐกิจสำหรับชีวิตประจำวัน "
            "เน้นการประยุกต์ใช้ทฤษฎีและแนวคิดทางเศรษฐศาสตร์ในชีวิตประจำวันและเรื่องธุรกิจ"
        ],
        "What is this course about?",
    )

    assert finalized.answer == raw_answer
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is True
    assert len(finalized.claim_answer.claims[0].evidence_edges) >= 2
