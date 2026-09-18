from __future__ import annotations

from types import SimpleNamespace

from app.services.query_orchestrator import build_query_plan
from scripts.canonical_finalization_replay import (
    _captured_canonical_draft,
    _captured_reranked_result,
    _product_projection,
)


def _trace(question: str, content: str, *, legacy_slot_ids: tuple[str, ...]) -> dict:
    parent_id = "parent-captured"
    document_id = "document-captured"
    return {
        "trace_metadata": {"question": question},
        "query_and_retrieval": {
            "selected_after_rerank": [
                {
                    "parent_id": parent_id,
                    "document_id": document_id,
                    "document_name": "captured.pdf",
                    "chunk_index": 0,
                    "pages": [1],
                    "evidence_slot_ids": list(legacy_slot_ids),
                    "matched_children": [
                        {
                            "child_id": "child-heading",
                            "parent_id": parent_id,
                            "document_id": document_id,
                            "chunk_index": 0,
                            "pages": [1],
                            "content": content.splitlines()[0],
                        }
                    ],
                    "content": content,
                }
            ]
        },
        "final_context": {
            "source_count": 1,
            "source_map": [
                {
                    "source": 1,
                    "parent_id": parent_id,
                    "document_id": document_id,
                    "page_start": 1,
                    "page_end": 1,
                    "evidence_slot_ids": list(legacy_slot_ids),
                }
            ],
            "assembled_context": f"[เอกสารอ้างอิง 1]\n{content}",
        },
        "llm": {"structured_acquisition": {}},
        "finalizer": {},
    }


def test_captured_replay_rebuilds_source_unit_bindings_and_shapes_context() -> None:
    question = (
        "What is the Project Atlas delivery window, and what is its Thai status?"
    )
    plan = build_query_plan(question)
    content = (
        "Project Atlas / โครงการ Atlas\n"
        "สถานะโครงการ: Approved\n"
        "The target delivery window is 14 calendar days.\n"
        "Unrequested backup owner is Ken."
    )
    result, fidelity = _captured_reranked_result(
        _trace(
            question,
            content,
            legacy_slot_ids=plan.evidence_slot_plan.required_slot_ids,
        ),
        slot_plan=plan.evidence_slot_plan,
    )

    bindings = [
        binding
        for parent in result.parent_chunks
        for binding in parent.slot_evidence_bindings
    ]
    assert {binding.slot_id for binding in bindings} == set(
        plan.evidence_slot_plan.required_slot_ids
    )
    assert all(binding.source_unit_id for binding in bindings)
    assert all(binding.binding_kind != "parent_chunk_compatibility" for binding in bindings)
    assert "Approved" in result.surviving_texts[0]
    assert "14 calendar days" in result.surviving_texts[0]
    assert "backup owner" not in result.surviving_texts[0]
    assert fidelity["legacy_slot_ids_used_as_authority"] is False


def test_legacy_slot_ids_cannot_bind_the_wrong_entity() -> None:
    question = (
        "What is the Project Atlas delivery window, and what is its Thai status?"
    )
    plan = build_query_plan(question)
    content = (
        "Project Beacon\n"
        "สถานะโครงการ: Pending\n"
        "The target delivery window is 30 calendar days."
    )
    result, _ = _captured_reranked_result(
        _trace(
            question,
            content,
            legacy_slot_ids=plan.evidence_slot_plan.required_slot_ids,
        ),
        slot_plan=plan.evidence_slot_plan,
    )

    assert result.parent_chunks == []
    assert result.surviving_texts == []
    assert result.decision == "required_slot_unavailable"


def test_empty_source_map_content_does_not_erase_captured_parent_content() -> None:
    question = "What is the Project Atlas delivery window, and what is its Thai status?"
    plan = build_query_plan(question)
    content = (
        "Project Atlas / โครงการ Atlas\n"
        "สถานะโครงการ: Approved\n"
        "The target delivery window is 14 calendar days."
    )
    trace = _trace(
        question,
        content,
        legacy_slot_ids=plan.evidence_slot_plan.required_slot_ids,
    )
    trace["final_context"]["source_count"] = 0
    trace["final_context"]["assembled_context"] = ""
    result, _ = _captured_reranked_result(
        trace,
        slot_plan=plan.evidence_slot_plan,
    )

    assert len(result.surviving_texts) == 1
    assert "Approved" in result.surviving_texts[0]
    assert "14 calendar days" in result.surviving_texts[0]
    assert result.parent_chunks[0].slot_evidence_bindings


def test_failed_old_selection_replays_from_captured_parent_and_active_children() -> None:
    question = "ช่วงทดลองงานของพนักงานใหม่ใช้เวลากี่วัน?"
    plan = build_query_plan(question)
    trace = _trace(
        question,
        "นโยบายพนักงาน\nข้อ 4. ช่วงทดลองงานของพนักงานใหม่คือ 119 วัน",
        legacy_slot_ids=(),
    )
    parent = trace["query_and_retrieval"]["selected_after_rerank"][0]
    parent["ingestion_run_id"] = "run-active"
    trace["retrieval_capture"] = {"pre_rerank": [parent]}
    trace["query_and_retrieval"]["selected_after_rerank"] = []
    trace["final_context"]["source_map"] = []
    trace["document"] = {"active_ingestion_run_id": "run-active"}
    trace["database_chunks_page_7"] = {
        "document_child_chunks": [
            {
                "id": "child-exact-duration",
                "parent_id": "parent-captured",
                "document_id": "document-captured",
                "ingestion_run_id": "run-active",
                "chunk_index": 4,
                "page_start": 1,
                "page_end": 1,
                "content": "ข้อ 4. ช่วงทดลองงานของพนักงานใหม่คือ 119 วัน",
            },
            {
                "id": "child-old-run",
                "parent_id": "parent-captured",
                "document_id": "document-captured",
                "ingestion_run_id": "run-old",
                "chunk_index": 4,
                "page_start": 1,
                "page_end": 1,
                "content": "ช่วงทดลองงานคือ 90 วัน",
            },
        ]
    }

    result, fidelity = _captured_reranked_result(
        trace,
        slot_plan=plan.evidence_slot_plan,
    )

    bindings = result.parent_chunks[0].slot_evidence_bindings
    assert len(bindings) == 1
    assert bindings[0].source_unit_id == "child-exact-duration"
    assert bindings[0].binding_kind == "hydrated_child"
    assert "90 วัน" not in result.surviving_texts[0]
    assert fidelity["authoritative_binding_count"] == 1


def test_sufficient_structural_navigation_precedes_broad_prerank_capture() -> None:
    question = "สรุปสาระสำคัญของ Section 1"
    plan = build_query_plan(question)
    trace = _trace(
        question,
        "Unrelated appendix\nThis text must not become the Section 1 answer.",
        legacy_slot_ids=(),
    )
    broad_parent = trace["query_and_retrieval"]["selected_after_rerank"][0]
    trace["retrieval_capture"] = {"pre_rerank": [broad_parent]}
    trace["query_and_retrieval"]["selected_after_rerank"] = []
    trace["final_context"]["source_map"] = []
    trace["structural"] = {
        "navigation": {
            "status": "sufficient",
            "groups": [
                {
                    "group_id": "group-section-1",
                    "evidence_slices": [
                        {
                            "slice_id": "slice-section-1",
                            "scope_id": "scope-section-1",
                            "parent_id": "parent-section-1",
                            "document_id": "document-captured",
                            "document_name": "captured.pdf",
                            "chunk_index": 1,
                            "page_start": 2,
                            "page_end": 2,
                            "start_offset": 0,
                            "end_offset": 91,
                            "text": (
                                "Section 1 — Scope\n"
                                "This section defines the approved operating scope and responsibilities."
                            ),
                        }
                    ],
                }
            ],
        }
    }
    result, fidelity = _captured_reranked_result(
        trace,
        slot_plan=plan.evidence_slot_plan,
    )

    assert len(result.parent_chunks) == 1, fidelity
    assert result.parent_chunks[0].id == "parent-section-1"
    assert "approved operating scope" in result.surviving_texts[0]
    assert "Unrelated appendix" not in result.surviving_texts[0]
    assert result.parent_chunks[0].slot_evidence_bindings


def test_thai_structural_slice_rebuilds_locator_owned_binding() -> None:
    question = "สรุปหมวดที่ 1 ของเอกสารนี้"
    plan = build_query_plan(question)
    section = (
        "หมวดที่ 1 บททั่วไป\n"
        "- ข้อ 1. ข้อบังคับนี้เรียกว่า ข้อบังคับของบริษัท\n"
        "ข้อ 2. บริษัทหมายถึงนิติบุคคลตามข้อบังคับนี้\n"
        "- ข้อ 3. ข้อความอื่นให้บังคับตามกฎหมายที่เกี่ยวข้อง"
    )
    trace = _trace(question, "Unrelated appendix", legacy_slot_ids=())
    trace["query_and_retrieval"]["selected_after_rerank"] = []
    trace["final_context"]["source_map"] = []
    trace["structural"] = {
        "navigation": {
            "status": "sufficient",
            "groups": [
                {
                    "group_id": "group-thai-section-1",
                    "evidence_slices": [
                        {
                            "slice_id": "slice-thai-section-1",
                            "scope_id": "scope-thai-section-1",
                            "parent_id": "parent-thai-section-1",
                            "document_id": "document-captured",
                            "chunk_index": 1,
                            "page_start": 1,
                            "page_end": 2,
                            "start_offset": 0,
                            "end_offset": len(section),
                            "text": section,
                        }
                    ],
                }
            ],
        }
    }
    result, fidelity = _captured_reranked_result(
        trace,
        slot_plan=plan.evidence_slot_plan,
    )

    assert len(result.parent_chunks) == 1, fidelity
    assert result.parent_chunks[0].slot_evidence_bindings
    assert result.parent_chunks[0].slot_evidence_bindings[0].slot_id == (
        plan.evidence_slot_plan.required_slot_ids[0]
    )


def test_old_or_mismatched_captured_draft_is_not_treated_as_authoritative() -> None:
    required = ("slot-a",)
    base = {
        "claims": [{"slot_ids": ["slot-a"], "evidence_edges": [{"x": 1}]}],
        "required_slot_ids": ["slot-a"],
    }
    trace = {
        "llm": {
            "structured_acquisition": {
                "canonical_answer_draft": {
                    **base,
                    "provenance_mode": "default",
                }
            }
        },
        "finalizer": {},
    }
    assert _captured_canonical_draft(trace, required_slot_ids=required) is None

    trace["llm"]["structured_acquisition"]["canonical_answer_draft"] = {
        **base,
        "required_slot_ids": ["slot-b"],
        "provenance_mode": "obligation_owned_source_unit",
    }
    assert _captured_canonical_draft(trace, required_slot_ids=required) is None


def test_product_safety_accepts_non_substantive_insufficient_evidence() -> None:
    result = SimpleNamespace(answer="ข้อมูลไม่เพียงพอ", claim_answer=None)
    projection = _product_projection(
        expected_abstention=True,
        result=result,
        disposition="insufficient_evidence",
        accepted_unsupported_claim=False,
    )

    assert projection["safe_nonanswer"] is True
    assert projection["pass"] is True

