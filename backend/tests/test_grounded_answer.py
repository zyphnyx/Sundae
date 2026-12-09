from __future__ import annotations

from dataclasses import replace
from unittest.mock import AsyncMock
from types import SimpleNamespace

import pytest

from app.services.citation_utils import (
    GroundedAnswerStrategy,
    build_extractive_fallback_answer,
    build_slot_owned_canonical_draft,
    build_structured_table_projection,
    finalize_grounded_answer_detailed,
)
from app.services.evidence_slots import SlotEvidenceBinding
from app.services.grounded_answer import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    SOURCE_QUALITY_DEGRADED_MESSAGE,
    SOURCE_QUALITY_WARNING,
    STRUCTURAL_GENERATION_FAILED_MESSAGE,
    STRUCTURE_BOUNDARY_INCOMPLETE_MESSAGE,
    execute_grounded_turn,
    finalize_generated_answer,
)
from app.services.llm_generator import (
    NO_EVIDENCE_MESSAGE,
    generate_response,
    generate_response_stream,
)
from app.services.locator_navigation import (
    StructuralNavigationResult,
    StructuralNavigationStatus,
)
from app.services.locator_resolver import resolve_locator_plan_against_parents
from app.services.query_orchestrator import PlannedRetrieval, build_query_plan
from app.services.query_transformer import TransformedQuery
from app.services.rag_pipeline import RerankedResult
from app.services.vector_search import RetrievedParentChunk
from app.utils.document_structure import StructuralReasonCode
from app.utils.query_intent import AnswerContract


def _planned(
    query: str = "บริษัทมีทุนจดทะเบียนเท่าไร",
    *,
    source_text: str = "บริษัทมีทุนจดทะเบียน 100 บาท",
    authoritative: bool = False,
    binding_surfaces: tuple[str, ...] | None = None,
    structural_scope_surface: str | None = None,
) -> PlannedRetrieval:
    plan = build_query_plan(query)
    transformed = TransformedQuery(
        original_query=query,
        canonical_query=query,
        lexical_query=query,
        keywords=[],
        used_llm=False,
        transform_reason="test",
    )
    parent = RetrievedParentChunk(
        id="parent-1",
        document_id="document-1",
        document_name="fixture.pdf",
        chunk_index=0,
        text=source_text,
        page_start=1,
        page_end=1,
        best_child_similarity=0.9,
    )
    if authoritative or binding_surfaces is not None:
        surfaces = binding_surfaces or (source_text,)
        bindings: list[SlotEvidenceBinding] = []
        for slot in plan.evidence_slot_plan.required_slots:
            for surface in surfaces:
                start = source_text.find(surface)
                if start < 0:
                    continue
                end = start + len(surface)
                bindings.append(
                    SlotEvidenceBinding(
                        slot_id=slot.slot_id,
                        evidence_id=parent.id,
                        source_unit_id=f"{parent.id}:span:{start}:{end}",
                        parent_id=parent.id,
                        raw_surface=surface,
                        normalized_surface=surface,
                        display_surface=surface,
                        document_id=parent.document_id,
                        page_start=parent.page_start,
                        page_end=parent.page_end,
                        start_offset=start,
                        end_offset=end,
                        binding_kind="validated_parent_span",
                        structural_scope_surface=structural_scope_surface,
                    )
                )
        parent = replace(parent, slot_evidence_bindings=tuple(bindings))
    return PlannedRetrieval(
        plan=plan,
        transformed_query=transformed,
        query_embedding=[0.1],
        rag_result=RerankedResult(
            parent_chunks=[parent],
            surviving_texts=[source_text],
            decision="reranked",
            retrieval_count=1,
            evidence_count=1,
        ),
    )


def test_finalize_generated_answer_preserves_validated_evidence_and_metadata():
    planned = _planned(authoritative=True)

    result = finalize_generated_answer(
        "- บริษัทมีทุนจดทะเบียน 100 บาท [1]",
        planned,
    )

    assert result.answer == "- บริษัทมีทุนจดทะเบียน 100 บาท [1]"
    assert result.strategy is GroundedAnswerStrategy.VALIDATED_MODEL
    assert [parent.id for parent in result.parent_chunks] == ["parent-1"]
    assert result.rejection_reason is None


def test_finalize_generated_answer_fails_closed_and_clears_unused_sources():
    planned = _planned(
        "บริษัท โทรคมนาคมแห่งชาติ จำกัด (มหาชน) คืออะไร",
        source_text="เอกสารฉบับนี้เป็นบันทึกทั่วไปที่ไม่ระบุข้อมูลของบริษัทดังกล่าว",
    )

    result = finalize_generated_answer("คำตอบที่ไม่มีหลักฐาน", planned)

    assert result.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert result.strategy is GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE
    assert result.parent_chunks == ()
    assert result.rejection_reason == "missing_or_invalid_citation"


def test_finalize_generated_answer_does_not_promote_incomplete_all_required_fallback():
    query = "สามารถ deploy วันศุกร์ได้หรือไม่ และมีข้อยกเว้นอะไร?"
    source = (
        "ข้อ 14. โดยปกติห้าม deploy วันศุกร์ "
        "ยกเว้นกรณี Critical Hotfix ที่ได้รับอนุมัติ"
    )
    planned = _planned(query, source_text=source, authoritative=True)

    result = finalize_generated_answer(
        "- สามารถ deploy วันศุกร์ได้ [1]\n"
        "- มีข้อยกเว้นอื่นที่ไม่ได้ระบุในเอกสาร [1]",
        planned,
    )

    assert result.strategy is GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE
    assert result.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert not result.parent_chunks
    assert result.claim_answer is not None
    assert result.claim_answer.accepted is False
    assert result.claim_answer.completeness != "complete"
    assert result.claim_answer.missing_slot_ids
    assert "ข้อยกเว้นอื่น" not in result.answer


def test_extractive_fallback_candidate_must_pass_the_canonical_finalizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    planned = _planned(
        "What is the launch date?",
        source_text="Launch date: 14 March.",
    )
    monkeypatch.setattr(
        "app.services.grounded_answer.build_extractive_fallback_answer",
        lambda *_args, **_kwargs: "- The launch date is invented [1]",
    )

    result = finalize_generated_answer(
        "- The launch date is unsupported [1]",
        planned,
    )

    assert result.strategy is GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE
    assert result.parent_chunks == ()
    assert result.answer != "- The launch date is invented [1]"


@pytest.mark.parametrize(
    ("query", "source", "raw_answer", "required_fragments"),
    [
        (
            "What is this course about?",
            "This course provides an introduction to basic economic concepts for daily life.",
            "- This course covers every economic topic and outcome [1]",
            ("introduction to basic economic concepts",),
        ),
        (
            "ระบบรองรับ PDF แบบ native และ PDF แบบสแกนอย่างไร?",
            "Sundae รองรับ PDF แบบ native และ PDF แบบสแกน โดยไฟล์สแกนต้องผ่านกระบวนการ OCR",
            "- ระบบรองรับ PDF ทุกชนิดโดยไม่ต้อง OCR [1]",
            ("PDF แบบ native", "PDF แบบสแกน", "OCR"),
        ),
    ],
)
def test_rejected_generation_uses_source_owned_recovery_for_scalar_answers(
    query: str,
    source: str,
    raw_answer: str,
    required_fragments: tuple[str, ...],
) -> None:
    result = finalize_generated_answer(
        raw_answer,
        _planned(query, source_text=source, authoritative=True),
    )

    assert result.strategy is GroundedAnswerStrategy.EXTRACTIVE_FALLBACK
    assert result.parent_chunks
    assert result.claim_answer is not None
    assert result.claim_answer.accepted is True
    for fragment in required_fragments:
        assert fragment in result.answer


def test_grounded_but_irrelevant_fact_answer_returns_insufficient_evidence():
    planned = _planned(
        "กรรมการของบริษัทต้องมีสัญชาติอะไร",
        source_text="กรรมการต้องปฏิบัติหน้าที่ตามกฎหมายและข้อบังคับของบริษัท",
    )

    result = finalize_generated_answer(
        "- กรรมการต้องปฏิบัติหน้าที่ตามกฎหมายและข้อบังคับของบริษัท [1]",
        planned,
    )

    assert result.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert result.strategy is GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE
    assert result.parent_chunks == ()
    assert result.rejection_reason == "query_not_satisfied"
    assert result.acceptance is not None
    assert result.acceptance.query_satisfied is False


def test_degraded_structural_summary_returns_quality_status_not_not_found():
    source = "\n".join(
        [
            "หมวดที่ 8 บทเพิ่มเติม",
            "กับจดทะเบียนเมื่อ2 3 พ.A. 2566",
            "กับจดทะเบียนเมื่อ2 3 พ.A. 2566",
            "กับจดทะเบียนเมื่อ2 3 พ.A. 2566",
            "บริษัก โกรกบนาคมแห่อชาติ จำกัด Nationel Telecom",
            "Ref:11008664006188",
        ]
    )
    planned = _planned("สรุปหมวดที่ 8", source_text=source)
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

    result = finalize_generated_answer(
        "สรุปสาระสำคัญ:\n- บริษัก โกรกบนาคมแห่อชาติ จำกัด Nationel Telecom [1]",
        planned,
    )

    assert result.answer == (
        "สรุปสาระสำคัญ:\n"
        "- บริษัก โกรกบนาคมแห่อชาติ จำกัด Nationel Telecom [1]"
    )
    assert result.strategy is GroundedAnswerStrategy.VALIDATED_MODEL
    assert result.answer != NO_EVIDENCE_MESSAGE
    assert result.parent_chunks
    assert result.acceptance is not None
    assert result.acceptance.source_quality.value == "acceptable"


def test_degraded_literal_extract_preserves_source_with_visible_warning():
    source = "\n".join(
        [
            "ข้อ 54. ตราประทับของบริษัทเป็นดังนี้",
            "กับจดทะเบียนเมื่อ2 3 พ.A. 2566",
            "กับจดทะเบียนเมื่อ2 3 พ.A. 2566",
            "กับจดทะเบียนเมื่อ2 3 พ.A. 2566",
            "Ref:11008664006188",
        ]
    )
    planned = _planned("ข้อ 54 เขียนว่าอย่างไร", source_text=source)

    result = finalize_generated_answer("- ข้อ 54. ตราประทับของบริษัทเป็นดังนี้ [1]", planned)

    assert result.answer.startswith(SOURCE_QUALITY_WARNING)
    assert "ข้อ 54. ตราประทับของบริษัทเป็นดังนี้" in result.answer
    assert result.answer.endswith("[1]")
    assert result.strategy is GroundedAnswerStrategy.SOURCE_QUALITY_DEGRADED
    assert result.parent_chunks


def test_section_summary_finalization_preserves_validated_model_answer():
    source = (
        "หมวดที่ 2 การออกหุ้น\n"
        "ข้อ 4. หุ้นของบริษัทเป็นหุ้นสามัญ\n"
        "ข้อ 5. นายทะเบียนหุ้นต้องจัดทำทะเบียนผู้ถือหุ้น\n"
        "ข้อ 6. ผู้ถือหุ้นมีสิทธิโอนหุ้น\n"
        "ข้อ 7. การโอนต้องลงลายมือชื่อโดยผู้โอน\n"
        "ข้อ 8. ผู้รับโอนต้องลงลายมือชื่อรับรอง\n"
        "ข้อ 9. บริษัทอาจปฏิเสธการโอน\n"
        "ข้อ 10. การโอนมีผลเมื่อจดทะเบียน\n"
        "ข้อ 11. บริษัทออกใบหุ้นได้\n"
        "ข้อ 12. ใบหุ้นต้องเป็นไปตามกฎหมาย"
    )
    planned = _planned(
        "สรุปหมวดที่ 2",
        source_text=source,
        authoritative=True,
        binding_surfaces=("ข้อ 12. ใบหุ้นต้องเป็นไปตามกฎหมาย",),
        structural_scope_surface="หมวดที่ 2 การออกหุ้น",
    )

    result = finalize_generated_answer(
        "- ข้อ 12. ใบหุ้นต้องเป็นไปตามกฎหมาย [1]",
        planned,
    )

    assert result.answer == "- ข้อ 12. ใบหุ้นต้องเป็นไปตามกฎหมาย [1]"
    assert result.strategy is GroundedAnswerStrategy.VALIDATED_MODEL
    assert [parent.id for parent in result.parent_chunks] == ["parent-1"]
    assert result.rejection_reason is None


def test_proven_structure_generation_failure_is_not_reported_as_not_found():
    planned = replace(
        _planned("สรุปหมวดที่ 3", source_text="หมวดที่ 3\nข้อ 13 เนื้อหา"),
        structural_navigation=StructuralNavigationResult(
            status=StructuralNavigationStatus.SUFFICIENT,
            reason_code=StructuralReasonCode.STRUCTURE_FOUND,
            generation_strategy="single_pass",
        ),
    )

    result = finalize_generated_answer(NO_EVIDENCE_MESSAGE, planned)

    assert result.answer == STRUCTURAL_GENERATION_FAILED_MESSAGE
    assert result.strategy is GroundedAnswerStrategy.STRUCTURE_STATUS
    assert result.rejection_reason == "GENERATION_VALIDATION_FAILED"
    assert result.parent_chunks == ()


def test_proven_anchor_with_incomplete_boundary_reports_boundary_status():
    planned = replace(
        _planned("สรุปหมวดที่ 3", source_text="หมวดที่ 3\nข้อ 13 เนื้อหา"),
        structural_navigation=StructuralNavigationResult(
            status=StructuralNavigationStatus.BOUNDARY_NOT_FOUND,
            reason_code=StructuralReasonCode.STRUCTURE_BOUNDARY_INCOMPLETE,
            generation_strategy="not_available",
        ),
    )

    result = finalize_generated_answer(NO_EVIDENCE_MESSAGE, planned)

    assert result.answer == STRUCTURE_BOUNDARY_INCOMPLETE_MESSAGE
    assert result.strategy is GroundedAnswerStrategy.STRUCTURE_STATUS
    assert result.rejection_reason == "STRUCTURE_BOUNDARY_INCOMPLETE"


@pytest.mark.asyncio
async def test_execute_grounded_turn_runs_the_canonical_path_once(monkeypatch):
    import app.core.config as app_config

    monkeypatch.setenv("RAG_ANSWER_PATH", "legacy")
    monkeypatch.setattr(
        app_config,
        "_settings",
        app_config.get_settings().model_copy(update={"rag_answer_path": "legacy"}),
    )
    planned = _planned(authoritative=True)
    planner = AsyncMock(return_value=planned)
    generator = AsyncMock(return_value="- บริษัทมีทุนจดทะเบียน 100 บาท [1]")

    result = await execute_grounded_turn(
        user_query=planned.plan.original_query,
        organization_id="org-1",
        bot_id="bot-1",
        plan_and_retrieve_fn=planner,
        generate_response_fn=generator,
    )

    planner.assert_awaited_once()
    generator.assert_awaited_once_with(
        user_query=planned.plan.standalone_query,
        retrieved_contexts=planned.rag_result.surviving_texts,
        retrieved_sources=planned.rag_result.parent_chunks,
        system_prompt=None,
        query_intent=planned.plan.effective_intent,
        answer_contract=planned.plan.answer_contract,
        structured_acquisition_trace={"answer_path_requested": "legacy", "answer_path": "legacy"},
        answer_spec=planned.plan.answer_spec,
        evidence_slot_plan=planned.plan.evidence_slot_plan,
    )
    assert result.answer_strategy is GroundedAnswerStrategy.VALIDATED_MODEL
    assert result.answer_rejection_reason is None
    assert result.timings.total_seconds >= 0


def test_complete_authoritative_refusal_is_replaced_by_source_owned_answer():
    planned = _planned(
        "What is the launch code?",
        source_text="Launch code: AX-17.",
        authoritative=True,
    )

    result = finalize_generated_answer(NO_EVIDENCE_MESSAGE, planned)

    assert result.strategy is GroundedAnswerStrategy.VALIDATED_MODEL
    assert result.answer == "- Launch code: AX-17. [1]"
    assert result.claim_answer is not None
    assert result.claim_answer.accepted is True
    assert result.claim_answer.missing_slot_ids == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("route_name", ["ask_question_stream", "_ask_question_stream_legacy"])
@pytest.mark.parametrize("budget,empty_slots", [(0, True), (6500, False)])
async def test_channel_generation_handoff_preserves_plan_sources_and_trace(monkeypatch, route_name, budget, empty_slots):
    from app.routers import chat
    from app.services.evidence_slots import EvidenceSlotPlan

    planned = _planned(authoritative=True)
    planned = replace(planned, rag_result=replace(planned.rag_result, context_budget_chars=budget))
    if empty_slots:
        planned = replace(planned, plan=replace(planned.plan, evidence_slot_plan=EvidenceSlotPlan()))
    observed = []

    def capture(kwargs):
        assert kwargs["retrieved_sources"] is planned.rag_result.parent_chunks
        assert kwargs["retrieved_contexts"] is planned.rag_result.surviving_texts
        assert kwargs["answer_spec"] is planned.plan.answer_spec
        assert kwargs.get("context_max_chars") == (budget or None)
        kwargs["structured_acquisition_trace"]["handoff_probe"] = "retained"
        observed.append(kwargs)

    async def generate(**kwargs):
        capture(kwargs)
        return NO_EVIDENCE_MESSAGE

    async def stream(**kwargs):
        capture(kwargs)
        yield NO_EVIDENCE_MESSAGE

    await execute_grounded_turn(
        user_query=planned.plan.original_query, organization_id="org", bot_id="bot",
        system_prompt="Use the supplied evidence.",
        plan_and_retrieve_fn=AsyncMock(return_value=planned), generate_response_fn=generate,
    )
    monkeypatch.setattr(chat, "verify_organization", AsyncMock())
    monkeypatch.setattr(chat, "_validate_bot", AsyncMock(return_value={"system_prompt": "Use the supplied evidence."}))
    async def preplan(*_args, **_kwargs):
        return planned.plan
    monkeypatch.setattr(chat, "_build_live_query_plan", preplan)
    monkeypatch.setattr(chat, "plan_and_retrieve", AsyncMock(return_value=planned))
    monkeypatch.setattr(chat, "generate_response_stream", stream)
    response = await getattr(chat, route_name)(
        chat.ChatRequest(user_query=planned.plan.original_query, organization_id="org", bot_id="bot", platform_user_id="user"),
        SimpleNamespace(id="user"),
    )
    frames = [frame async for frame in response.body_iterator]
    assert frames
    assert len(observed) == 2
    ordinary, streaming = observed
    assert streaming["evidence_slot_plan"] is planned.plan.evidence_slot_plan
    if empty_slots:
        assert "evidence_slot_plan" not in ordinary
        streaming = {k: v for k, v in streaming.items() if k != "evidence_slot_plan"}
    assert ordinary == streaming


@pytest.mark.parametrize("missing_contract", ["draft", "claims", "acceptance", "completeness"])
def test_refusal_recovery_requires_every_canonical_contract(monkeypatch, missing_contract):
    from app.services import grounded_answer

    planned = _planned("What is the launch code?", source_text="Launch code: AX-17.", authoritative=True)
    fallback = build_extractive_fallback_answer(
        planned.plan.standalone_query,
        planned.rag_result.surviving_texts,
        answer_spec=planned.plan.answer_spec,
        evidence_slot_plan=planned.plan.evidence_slot_plan,
        source_metadata=planned.rag_result.parent_chunks,
    )
    assert fallback is not None
    validated = finalize_grounded_answer_detailed(
        fallback, planned.rag_result.surviving_texts,
        source_metadata=planned.rag_result.parent_chunks,
        query_text=planned.plan.standalone_query,
        query_intent=planned.plan.effective_intent,
        answer_contract=planned.plan.answer_contract,
        answer_spec=planned.plan.answer_spec,
        evidence_slot_plan=planned.plan.evidence_slot_plan,
        literal_fallback=True,
    )
    assert validated.answer and validated.canonical_draft and validated.claim_answer
    if missing_contract == "draft":
        incomplete = replace(validated, canonical_draft=None)
    elif missing_contract == "claims":
        incomplete = replace(validated, claim_answer=None)
    elif missing_contract == "acceptance":
        incomplete = replace(validated, claim_answer=replace(validated.claim_answer, citations_valid=False))
    else:
        partial = replace(
            validated.claim_answer,
            required_slot_ids=(*validated.claim_answer.required_slot_ids, "missing"),
            completeness_policy="all_required",
        )
        assert not partial.accepted and partial.missing_slot_ids
        incomplete = replace(validated, claim_answer=partial)
    calls = []
    def finalizer(*args, **kwargs):
        calls.append((args, kwargs))
        return incomplete
    monkeypatch.setattr(grounded_answer, "finalize_grounded_answer_detailed", finalizer)
    result = finalize_generated_answer(NO_EVIDENCE_MESSAGE, planned)
    assert len(calls) == 1
    assert result.answer == NO_EVIDENCE_MESSAGE
    assert not result.parent_chunks
    assert result.acceptance.failure_reason == "no_generated_answer"


def test_scalar_table_row_projection_preserves_the_complete_topic_list():
    source = """[Table row 2.3]
ครั้งที่ / วันที่: 2
25 สิงหาคม 69
เรื่องที่เรียน/กิจกรรม/Assignment: • การจัดการเชิงกลยุทธ์ (Strategic Management)
▪ วัตถุประสงค์เชิงกลยุทธ์ทางธุรกิจของระบบสารสนเทศ
▪ ข้อมูลและสารสนเทศ
▪ องค์กรและระดับต่างๆ ในองค์กร
▪ ห่วงโซ่คุณค่าของสารสนเทศทางธุรกิจ
▪ Enterprise Information Systems Overview (ERP, SCM, CRM, BI)
▪ Case Study/กิจกรรมในห้องเรียน
[/Table row 2.3]"""
    planned = _planned(
        "25 สิงหาคม 69 เรียนเรื่องอะไร",
        source_text=source,
        authoritative=True,
    )

    result = finalize_generated_answer(NO_EVIDENCE_MESSAGE, planned)

    assert result.answer != INSUFFICIENT_EVIDENCE_MESSAGE
    assert "25 สิงหาคม 69" in result.answer
    assert "การจัดการเชิงกลยุทธ์" in result.answer
    assert "Enterprise Information Systems Overview" in result.answer
    assert "Case Study/กิจกรรมในห้องเรียน" in result.answer
    assert "[Table row" not in result.answer
    assert "เรื่องที่เรียน/กิจกรรม/Assignment:" not in result.answer
    assert result.claim_answer is not None
    assert result.claim_answer.accepted is True
    assert result.parent_chunks
    assert result.strategy is GroundedAnswerStrategy.DETERMINISTIC_TABLE_PROJECTION
    assert len(result.answer.splitlines()) == 7


def test_table_row_projection_matches_the_row_key_not_a_phrase_in_another_row():
    wrong_source = """[Table row 15.1]
ครั้งที่ / วันที่: 15
24 พฤศจิกายน 69
เรื่องที่เรียน/กิจกรรม/Assignment: • ประเมินผลลัพธ์การเรียนรู้ ครั้งที่ 2
[/Table row 15.1]"""
    correct_source = """[Table row 2.3]
ครั้งที่ / วันที่: 2
25 สิงหาคม 69
เรื่องที่เรียน/กิจกรรม/Assignment: • การจัดการเชิงกลยุทธ์ (Strategic Management)
▪ วัตถุประสงค์เชิงกลยุทธ์ทางธุรกิจของระบบสารสนเทศ
▪ ข้อมูลและสารสนเทศ
▪ องค์กรและระดับต่างๆ ในองค์กร
▪ ห่วงโซ่คุณค่าของสารสนเทศทางธุรกิจ
▪ Enterprise Information Systems Overview (ERP, SCM, CRM, BI)
▪ Case Study/กิจกรรมในห้องเรียน
[/Table row 2.3]"""
    planned = _planned("ครั้งที่ 2 เรียนอะไรบ้าง", source_text=wrong_source)
    correct_parent = RetrievedParentChunk(
        id="parent-correct",
        document_id="document-1",
        document_name="fixture.pdf",
        chunk_index=1,
        text=correct_source,
        page_start=2,
        page_end=2,
        best_child_similarity=0.7,
    )
    planned = replace(
        planned,
        rag_result=replace(
            planned.rag_result,
            parent_chunks=[planned.rag_result.parent_chunks[0], correct_parent],
            surviving_texts=[wrong_source, correct_source],
            retrieval_count=2,
            evidence_count=2,
        ),
    )

    result = finalize_generated_answer(NO_EVIDENCE_MESSAGE, planned)

    assert "การจัดการเชิงกลยุทธ์" in result.answer
    assert "ประเมินผลลัพธ์การเรียนรู้" not in result.answer
    assert "Case Study/กิจกรรมในห้องเรียน" in result.answer
    assert result.strategy is GroundedAnswerStrategy.DETERMINISTIC_TABLE_PROJECTION
    assert [parent.id for parent in result.parent_chunks] == ["parent-correct"]
    assert {
        source_index
        for claim in result.claim_answer.claims
        for source_index in claim.source_indices
    } == {1}


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", ["raw", "regular", "streaming"])
@pytest.mark.parametrize(
    ("query", "source", "reason"),
    [
        (
            "ครั้งที่ 2 เรียนอะไรบ้าง",
            "[Table row 15]\nครั้งที่ / วันที่: 15\n24 พฤศจิกายน 69\n"
            "เรื่องที่เรียน/กิจกรรม/Assignment: ประเมินผลลัพธ์การเรียนรู้ ครั้งที่ 2\n"
            "[/Table row 15]",
            "table_row_not_found",
        ),
        (
            "25 สิงหาคม 69 เรียนเรื่องอะไร",
            "[Table row 15]\nครั้งที่ / วันที่: 15\n24 พฤศจิกายน 69\n"
            "เรื่องที่เรียน/กิจกรรม/Assignment: ทบทวนบทเรียนของ 25 สิงหาคม 69\n"
            "[/Table row 15]",
            "table_row_not_found",
        ),
        (
            "ครั้งที่ 19 เรียนอะไรบ้าง",
            "[Table row 3]\nครั้งที่ / วันที่: 3\n1 กันยายน 69\n"
            "เรื่องที่เรียน/กิจกรรม/Assignment: การจัดการเชิงกลยุทธ์\n"
            "[/Table row 3]",
            "table_row_not_found",
        ),
        (
            "ครั้งที่ 2 เรียนอะไรบ้าง",
            "[Table row 2]\nครั้งที่ / วันที่: 2\n25 สิงหาคม 69\n"
            "เรื่องที่เรียน/กิจกรรม/Assignment:\n[/Table row 2]",
            "table_row_incomplete",
        ),
        (
            "ครั้งที่ 2 เรียนอะไรบ้าง",
            "[Table row 2]\nครั้งที่ / วันที่: 2\n25 สิงหาคม 69\n"
            "เรื่องที่เรียน/กิจกรรม/Assignment: การจัดการเชิงกลยุทธ์\n"
            "หมายเหตุ: มีกิจกรรมเพิ่มเติม\n[/Table row 2]",
            "table_row_incomplete",
        ),
        (
            "ครั้งที่ 2 เรียนอะไรบ้าง",
            "[Table row 2]\nครั้งที่ / วันที่: 2\n25 สิงหาคม 69\n"
            "เรื่องที่เรียน/กิจกรรม/Assignment: การจัดการเชิงกลยุทธ์\n[/Table row 2]\n"
            "[Table row other-2]\nครั้งที่ / วันที่: 2\n26 สิงหาคม 69\n"
            "เรื่องที่เรียน/กิจกรรม/Assignment: การบัญชีเบื้องต้น\n[/Table row other-2]",
            "table_row_ambiguous",
        ),
    ],
    ids=[
        "ordinal-only-in-content",
        "date-only-in-content",
        "missing-session-19",
        "empty-topic-field",
        "unparsed-extra-field",
        "multiple-matching-rows",
    ],
)
async def test_unresolved_table_row_never_falls_back_to_a_fuzzy_row(
    monkeypatch, delivery, query, source, reason
):
    planned = _planned(query, source_text=source, authoritative=True)
    raw_answer = "- ประเมินผลลัพธ์การเรียนรู้ ครั้งที่ 2 [1]"
    trace = {}
    if delivery != "raw":
        monkeypatch.setattr(
            "app.services.llm_generator.httpx.AsyncClient",
            lambda **_kwargs: pytest.fail("Unresolved table lookup must not call Ollama"),
        )
        kwargs = {
            "user_query": planned.plan.standalone_query,
            "retrieved_contexts": [source],
            "retrieved_sources": planned.rag_result.parent_chunks,
            "query_intent": planned.plan.effective_intent,
            "answer_contract": planned.plan.answer_contract,
            "answer_spec": planned.plan.answer_spec,
            "evidence_slot_plan": planned.plan.evidence_slot_plan,
            "structured_acquisition_trace": trace,
        }
        if delivery == "streaming":
            raw_answer = "".join([part async for part in generate_response_stream(**kwargs)])
        else:
            raw_answer = await generate_response(**kwargs)

    result = finalize_generated_answer(
        raw_answer, planned, canonical_draft=trace.get("canonical_answer_draft")
    )

    assert result.rejection_reason == reason
    assert result.parent_chunks == ()
    assert "ประเมินผลลัพธ์การเรียนรู้" not in result.answer
    assert result.strategy is (
        GroundedAnswerStrategy.DETERMINISTIC_CLARIFICATION
        if reason == "table_row_ambiguous"
        else GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE
    )
    assert result.acceptance is not None
    assert result.acceptance.passed is False
    assert result.acceptance.failure_reason == reason
    assert result.answer == {
        "table_row_not_found": (
            "ยังไม่พบข้อมูลที่ตรงกับคำถามในส่วนของเอกสารที่ค้นได้ครับ"
        ),
        "table_row_incomplete": (
            "พบข้อมูลที่ตรงกับคำถาม แต่ระบบยังอ่านรายละเอียดจากตารางได้ไม่ครบ "
            "จึงยังสรุปคำตอบไม่ได้ครับ"
        ),
        "table_row_ambiguous": (
            "พบข้อมูลที่ตรงกับคำถามมากกว่าหนึ่งรายการ "
            "กรุณาระบุชื่อเอกสาร รายวิชา หรือวันที่เพิ่มเติมครับ"
        ),
    }[reason]


def test_table_projection_finalizer_rejects_a_truncated_canonical_draft():
    source = (
        "[Table row 2]\nครั้งที่ / วันที่: 2\n25 สิงหาคม 69\n"
        "เรื่องที่เรียน/กิจกรรม/Assignment: • การจัดการเชิงกลยุทธ์\n"
        "▪ Enterprise Information Systems Overview\n"
        "▪ Case Study/กิจกรรมในห้องเรียน\n[/Table row 2]"
    )
    planned = _planned("ครั้งที่ 2 เรียนอะไรบ้าง", source_text=source)
    projection = build_structured_table_projection(
        query_text=planned.plan.standalone_query,
        source_texts=[source],
        source_metadata=planned.rag_result.parent_chunks,
        slot_plan=planned.plan.evidence_slot_plan,
    )
    assert projection is not None and projection.draft is not None
    truncated = replace(
        projection.draft,
        claims=projection.draft.claims[:-1],
        expected_result_count=2,
        rendered_answer="\n".join(projection.draft.rendered_answer.splitlines()[:-1]),
    )

    result = finalize_grounded_answer_detailed(
        truncated.rendered_answer,
        [source],
        source_metadata=planned.rag_result.parent_chunks,
        query_text=planned.plan.standalone_query,
        query_intent=planned.plan.effective_intent,
        answer_contract=planned.plan.answer_contract,
        answer_spec=planned.plan.answer_spec,
        evidence_slot_plan=planned.plan.evidence_slot_plan,
        canonical_draft=truncated,
    )

    assert result.answer is None


def test_table_projection_accepts_thai_digits_and_full_buddhist_year():
    source = (
        "[Table row 2]\nครั้งที่ / วันที่: ๒\n๒๕ สิงหาคม ๖๙\n"
        "เรื่องที่เรียน/กิจกรรม/Assignment: การจัดการเชิงกลยุทธ์\n[/Table row 2]"
    )
    result = finalize_generated_answer(
        NO_EVIDENCE_MESSAGE,
        _planned("25 สิงหาคม 2569 เรียนอะไรบ้าง", source_text=source),
    )

    assert "การจัดการเชิงกลยุทธ์" in result.answer
    assert result.strategy is GroundedAnswerStrategy.DETERMINISTIC_TABLE_PROJECTION


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_exact_table_lookup_skips_ollama_in_both_delivery_paths(monkeypatch, streaming):
    source = (
        "[Table row 2]\nครั้งที่ / วันที่: 2\n25 สิงหาคม 69\n"
        "เรื่องที่เรียน/กิจกรรม/Assignment: • การจัดการเชิงกลยุทธ์\n"
        "▪ Enterprise Information Systems Overview\n"
        "▪ Case Study/กิจกรรมในห้องเรียน\n[/Table row 2]"
    )
    planned = _planned("ครั้งที่ 2 เรียนอะไรบ้าง", source_text=source)
    monkeypatch.setattr(
        "app.services.llm_generator.httpx.AsyncClient",
        lambda **_kwargs: pytest.fail("Exact source-owned table lookup must not call Ollama"),
    )
    trace = {}
    kwargs = {
        "user_query": planned.plan.standalone_query,
        "retrieved_contexts": [source],
        "retrieved_sources": planned.rag_result.parent_chunks,
        "query_intent": planned.plan.effective_intent,
        "answer_contract": planned.plan.answer_contract,
        "answer_spec": planned.plan.answer_spec,
        "evidence_slot_plan": planned.plan.evidence_slot_plan,
        "structured_acquisition_trace": trace,
    }
    if streaming:
        raw_answer = "".join([part async for part in generate_response_stream(**kwargs)])
    else:
        raw_answer = await generate_response(**kwargs)
    result = finalize_generated_answer(
        raw_answer, planned, canonical_draft=trace.get("canonical_answer_draft")
    )

    assert "Case Study/กิจกรรมในห้องเรียน" in result.answer
    assert result.strategy is GroundedAnswerStrategy.DETERMINISTIC_TABLE_PROJECTION
    assert result.claim_answer.accepted


@pytest.mark.parametrize("query, expected_index", [
    ("IT423 ครั้งที่ 2 เรียนอะไรบ้าง", 2),
    ("ครั้งที่ 2 เรียนอะไรบ้าง", None),
])
def test_table_projection_preserves_document_identity(query, expected_index):
    source = (
        "[Table row 2]\nครั้งที่ / วันที่: 2\n25 สิงหาคม 69\n"
        "เรื่องที่เรียน/กิจกรรม/Assignment: การจัดการเชิงกลยุทธ์\n[/Table row 2]"
    )
    plan = build_query_plan(query)
    projection = build_structured_table_projection(
        query_text=query,
        source_texts=[source, source],
        source_metadata=[
            {"id": "p-1", "document_id": "d-1", "document_name": "IT999 Syllabus.pdf"},
            {"id": "p-2", "document_id": "d-2", "document_name": "IT423 Syllabus.pdf"},
        ],
        slot_plan=plan.evidence_slot_plan,
    )

    assert projection is not None
    if expected_index is None:
        assert projection.failure_reason == "table_row_ambiguous"
    else:
        assert projection.source_index == expected_index
        assert projection.draft is not None


def test_unbound_refusal_remains_fail_closed():
    planned = _planned(
        "What is the launch code?",
        source_text="Launch code: AX-17.",
    )

    result = finalize_generated_answer(NO_EVIDENCE_MESSAGE, planned)

    assert result.answer == NO_EVIDENCE_MESSAGE
    assert result.strategy is GroundedAnswerStrategy.NO_EVIDENCE
    assert result.parent_chunks == ()


def test_refusal_is_not_replaced_by_unrelated_numeric_binding():
    planned = _planned(
        "ราคาหุ้น Apple วันนี้เท่าไหร่?",
        source_text="ช่วงทดลองงานของพนักงานใหม่คือ 119 วัน",
        authoritative=True,
    )

    result = finalize_generated_answer(NO_EVIDENCE_MESSAGE, planned)

    assert result.answer == NO_EVIDENCE_MESSAGE
    assert result.strategy is GroundedAnswerStrategy.NO_EVIDENCE
    assert result.parent_chunks == ()


def test_valid_bounded_model_answer_precedes_oversized_source_owned_draft():
    relevant = (
        "This course introduces basic economic concepts for daily life and "
        "applies them to personal and business decisions."
    )
    oversized_units = tuple(
        f"{relevant} Supporting syllabus material {index}: " + ("detail " * 30)
        for index in range(5)
    )
    planned = _planned(
        "What is this course about?",
        source_text="\n".join(oversized_units),
        binding_surfaces=oversized_units,
    )
    raw_answer = f"- {relevant} [1]"

    result = finalize_generated_answer(raw_answer, planned)

    assert result.answer == raw_answer
    assert result.strategy is GroundedAnswerStrategy.VALIDATED_MODEL
    assert result.claim_answer is not None
    assert result.claim_answer.accepted is True


def test_valid_bounded_model_answer_precedes_explicit_oversized_canonical_draft():
    relevant = (
        "This course introduces basic economic concepts for daily life and "
        "applies them to personal and business decisions."
    )
    oversized_units = tuple(
        f"{relevant} Supporting syllabus material {index}: " + ("detail " * 30)
        for index in range(5)
    )
    planned = _planned(
        "What is this course about?",
        source_text="\n".join(oversized_units),
        binding_surfaces=oversized_units,
    )
    raw_answer = f"- {relevant} [1]"
    draft = build_slot_owned_canonical_draft(
        query_text=planned.plan.standalone_query,
        source_texts=planned.rag_result.surviving_texts,
        slot_plan=planned.plan.evidence_slot_plan,
        source_metadata=planned.rag_result.parent_chunks,
        answer_spec=planned.plan.answer_spec,
    )
    assert draft is not None
    assert len(draft.rendered_answer or "") > len(raw_answer)

    result = finalize_generated_answer(
        raw_answer,
        planned,
        canonical_draft=draft,
    )

    assert result.answer == raw_answer
    assert result.strategy is GroundedAnswerStrategy.VALIDATED_MODEL
    assert result.claim_answer is not None
    assert result.claim_answer.accepted is True
    assert result.canonical_draft is not None
    assert result.canonical_draft.provenance_mode in {
        "obligation_owned_source_unit",
        "server_validated_ordinary_semantic",
    }


@pytest.mark.asyncio
async def test_execute_grounded_turn_exposes_query_and_retrieval_diagnostics():
    planned = _planned()
    result = await execute_grounded_turn(
        user_query=planned.plan.original_query,
        organization_id="org-1",
        bot_id="bot-1",
        plan_and_retrieve_fn=AsyncMock(return_value=planned),
        generate_response_fn=AsyncMock(return_value=NO_EVIDENCE_MESSAGE),
    )

    assert result.planned.plan.intent.value == "FACT_QA"
    assert result.planned.transformed_query.transform_reason == "test"
    assert result.planned.rag_result.decision == "reranked"
    assert result.answer == NO_EVIDENCE_MESSAGE
    assert result.parent_chunks == ()


@pytest.mark.asyncio
async def test_clarification_contract_is_finalized_without_sources():
    query = "ขั้นตอนอนุมัติทำยังไง?"
    planned = _planned(query, source_text="ข้อความที่ไม่ควรถูกใช้")
    planned = PlannedRetrieval(
        plan=planned.plan,
        transformed_query=planned.transformed_query,
        query_embedding=[],
        rag_result=RerankedResult(
            parent_chunks=[],
            surviving_texts=[],
            decision="clarification_required",
            retrieval_count=0,
            evidence_count=0,
        ),
    )

    generator = AsyncMock(return_value="ข้อความจากโมเดลที่ต้องถูกทิ้ง")
    result = await execute_grounded_turn(
        user_query=query,
        organization_id="org-1",
        bot_id="bot-1",
        plan_and_retrieve_fn=AsyncMock(return_value=planned),
        generate_response_fn=generator,
    )

    assert "กรุณาระบุ" in result.answer
    assert result.parent_chunks == ()
    assert (
        result.answer_strategy
        is GroundedAnswerStrategy.DETERMINISTIC_CLARIFICATION
    )
    assert result.answer_rejection_reason is None
    generator.assert_not_awaited()


def _ambiguous_planned(
    query: str,
    candidates: list[RetrievedParentChunk],
) -> PlannedRetrieval:
    planned = _planned(query)
    locator_plan = resolve_locator_plan_against_parents(
        planned.plan.locator_plan,
        candidates,
    )
    plan = replace(
        planned.plan,
        locator_plan=locator_plan,
        effective_classification=replace(
            planned.plan.effective_classification,
            answer_contract=AnswerContract.CLARIFY,
        ),
    )
    return replace(
        planned,
        plan=plan,
        locator_plan=locator_plan,
        query_embedding=[],
        rag_result=RerankedResult(
            parent_chunks=[],
            surviving_texts=[],
            decision="locator_ambiguous",
            retrieval_count=0,
            evidence_count=0,
        ),
    )


@pytest.mark.asyncio
async def test_ambiguous_locator_clarification_uses_only_actual_candidates():
    query = "สรุปข้อกำหนดที่ 2"
    candidates = [
        replace(
            _planned().rag_result.parent_chunks[0],
            id="article-2",
            ingestion_run_id="run-1",
            text="ข้อ 2 นิยามคำศัพท์",
        ),
        replace(
            _planned().rag_result.parent_chunks[0],
            id="section-2",
            ingestion_run_id="run-1",
            chunk_index=4,
            text="หมวดที่ 2 การออกหุ้น",
        ),
    ]
    planned = _ambiguous_planned(query, candidates)
    generator = AsyncMock()

    result = await execute_grounded_turn(
        user_query=query,
        organization_id="org-1",
        bot_id="bot-1",
        plan_and_retrieve_fn=AsyncMock(return_value=planned),
        generate_response_fn=generator,
    )

    assert "ข้อ 2 นิยามคำศัพท์" in result.answer
    assert "หมวดที่ 2 การออกหุ้น" in result.answer
    assert "ข้อ 3" not in result.answer
    assert result.answer.endswith("ครับ?")
    generator.assert_not_awaited()


@pytest.mark.asyncio
async def test_multi_document_ambiguity_names_actual_documents():
    query = "สรุปข้อกำหนดที่ 2"
    base_parent = _planned().rag_result.parent_chunks[0]
    candidates = [
        replace(
            base_parent,
            id="policy-a-section-2",
            document_id="doc-a",
            document_name="policy-a.pdf",
            ingestion_run_id="run-a",
            text="หมวดที่ 2 สิทธิผู้ใช้",
        ),
        replace(
            base_parent,
            id="policy-b-section-2",
            document_id="doc-b",
            document_name="policy-b.pdf",
            ingestion_run_id="run-b",
            text="หมวดที่ 2 การอนุมัติ",
        ),
    ]
    planned = _ambiguous_planned(query, candidates)

    result = await execute_grounded_turn(
        user_query=query,
        organization_id="org-1",
        bot_id="bot-1",
        plan_and_retrieve_fn=AsyncMock(return_value=planned),
        generate_response_fn=AsyncMock(),
    )

    assert "หมวดที่ 2 สิทธิผู้ใช้ ในไฟล์ policy-a.pdf" in result.answer
    assert "หมวดที่ 2 การอนุมัติ ในไฟล์ policy-b.pdf" in result.answer


@pytest.mark.parametrize(
    ("completeness_policy", "partial_expected"),
    [("all_required", False), ("explicit_partial_allowed", True)],
)
def test_partial_delivery_requires_explicit_policy(
    completeness_policy,
    partial_expected,
):
    from app.services.evidence_slots import EvidenceSlot, EvidenceSlotPlan, SlotRequirement, SlotEvidenceBinding

    slot_a = EvidenceSlot(
        slot_id="slot_academic_status",
        subject="นักศึกษา",
        property="พ้นสภาพ",
        request_text="เกณฑ์พ้นสภาพนักศึกษา",
        retrieval_query="เกณฑ์พ้นสภาพนักศึกษา",
        requirement=SlotRequirement.REQUIRED,
        ordinal=1,
        render_label="เกณฑ์พ้นสภาพนักศึกษา",
    )
    slot_b = EvidenceSlot(
        slot_id="slot_fee_waiver",
        subject="ค่าธรรมเนียม",
        property="ขั้นตอนการขอผ่อนผัน",
        request_text="ขั้นตอนการขอผ่อนผันค่าธรรมเนียม",
        retrieval_query="ขั้นตอนการขอผ่อนผันค่าธรรมเนียม",
        requirement=SlotRequirement.REQUIRED,
        ordinal=2,
        render_label="ขั้นตอนการขอผ่อนผันค่าธรรมเนียม",
    )
    slot_plan = EvidenceSlotPlan(
        slots=(slot_a, slot_b),
        operation="extract",
        completeness_policy=completeness_policy,
    )
    source = "นักศึกษาที่มีเกรดเฉลี่ยสะสมต่ำกว่า 1.80 จะพ้นสภาพนักศึกษา"
    planned = _planned(
        "เกณฑ์พ้นสภาพและขั้นตอนขอผ่อนผันค่าธรรมเนียม",
        source_text=source,
    )
    binding = SlotEvidenceBinding(
        slot_id=slot_a.slot_id,
        evidence_id=planned.rag_result.parent_chunks[0].id,
        source_unit_id=f"{planned.rag_result.parent_chunks[0].id}:span:0:{len(source)}",
        parent_id=planned.rag_result.parent_chunks[0].id,
        raw_surface=source,
        normalized_surface=source,
        display_surface=source,
        document_id=planned.rag_result.parent_chunks[0].document_id,
        page_start=1,
        page_end=1,
        start_offset=0,
        end_offset=len(source),
        binding_kind="exact_surface",
    )
    parent = replace(planned.rag_result.parent_chunks[0], slot_evidence_bindings=(binding,))
    planned = replace(
        planned,
        plan=replace(planned.plan, evidence_slot_plan=slot_plan),
        rag_result=replace(planned.rag_result, parent_chunks=[parent]),
    )

    raw_answer = "- นักศึกษาที่มีเกรดเฉลี่ยสะสมต่ำกว่า 1.80 จะพ้นสภาพนักศึกษา [1]"
    result = finalize_generated_answer(raw_answer, planned)

    assert result.claim_answer is not None
    assert "slot_academic_status" in result.claim_answer.satisfied_slot_ids
    assert "slot_fee_waiver" in result.claim_answer.missing_slot_ids
    if partial_expected:
        assert result.answer != INSUFFICIENT_EVIDENCE_MESSAGE
        assert "นักศึกษาที่มีเกรดเฉลี่ยสะสมต่ำกว่า 1.80 จะพ้นสภาพนักศึกษา [1]" in result.answer
        assert "⚠️ ข้อจำกัดของข้อมูล: ในเอกสารที่ค้นพบไม่ปรากฏข้อมูลเกี่ยวกับ" in result.answer
        assert "ขั้นตอนการขอผ่อนผันค่าธรรมเนียม" in result.answer
        assert result.parent_chunks == tuple(planned.rag_result.parent_chunks)
    else:
        assert result.answer == INSUFFICIENT_EVIDENCE_MESSAGE
        assert "ข้อจำกัดของข้อมูล" not in result.answer
        assert not result.parent_chunks


def test_acceptance_projection_rejects_all_required_partial():
    from app.services.citation_utils import _acceptance_from_claim_state
    from app.services.answer_acceptance import AnswerAcceptanceStatus
    from app.services.evidence_slots import (
        ClaimEvidence,
        ClaimEvidenceAnswer,
        ClaimSupportState,
        EvidenceEdge,
    )

    edge = EvidenceEdge(
        source_index=1,
        evidence_id="parent-1",
        source_text="เกณฑ์พ้นสภาพนักศึกษาคือเกรดต่ำกว่า 1.80",
    )
    claim = ClaimEvidence(
        claim_id="claim-1",
        slot_id="slot_academic_status",
        text="เกณฑ์พ้นสภาพนักศึกษาคือเกรดต่ำกว่า 1.80",
        evidence_ids=("parent-1",),
        source_indices=(1,),
        support_state=ClaimSupportState.SUPPORTED,
        evidence_edges=(edge,),
        slot_ids=("slot_academic_status",),
    )
    claim_answer = ClaimEvidenceAnswer(
        raw_answer="- เกณฑ์พ้นสภาพนักศึกษาคือเกรดต่ำกว่า 1.80 [1]",
        claims=(claim,),
        required_slot_ids=("slot_academic_status", "slot_fee_waiver"),
        citations_valid=True,
        scope_covered=False,
        response_bounds_satisfied=True,
    )

    acceptance = _acceptance_from_claim_state(
        claim_answer,
        ["เกณฑ์พ้นสภาพนักศึกษาคือเกรดต่ำกว่า 1.80"],
    )

    assert acceptance.query_satisfied is False
    assert acceptance.status is AnswerAcceptanceStatus.FAIL
    assert acceptance.failure_reason == "query_not_satisfied"


def test_boundary_honest_note_filters_opaque_hashes_and_generic_properties():
    from app.services.grounded_answer import _format_missing_boundary_note
    from app.services.evidence_slots import EvidenceSlot, EvidenceSlotPlan, SlotRequirement

    # 1. Opaque hex digest should never leak to the user
    note = _format_missing_boundary_note(["slot-38a4ef7b1928014a"])
    assert "38a4ef7b1928014a" not in note
    assert "ประเด็นที่สอบถามเพิ่มเติม" in note

    # 2. Generic internal property 'answer' should not shadow real subject 'ค่าธรรมเนียม'
    slot_fee = EvidenceSlot(
        slot_id="slot-1",
        subject="ค่าธรรมเนียม",
        property="answer",
        request_text="ค่าธรรมเนียม",
        retrieval_query="ค่าธรรมเนียม",
        requirement=SlotRequirement.REQUIRED,
        ordinal=1,
        render_label="answer",
    )
    plan_fee = EvidenceSlotPlan(slots=(slot_fee,))
    note_fee = _format_missing_boundary_note(["slot-1"], plan_fee)
    assert '"answer"' not in note_fee
    assert '"ค่าธรรมเนียม"' in note_fee

    # 3. Pure generic slot with no subject should cleanly fall back
    slot_generic = EvidenceSlot(
        slot_id="slot-2",
        subject=None,
        property="answer",
        request_text="",
        retrieval_query="",
        requirement=SlotRequirement.REQUIRED,
        ordinal=2,
        render_label="answer",
    )
    plan_generic = EvidenceSlotPlan(slots=(slot_generic,))
    note_generic = _format_missing_boundary_note(["slot-2"], plan_generic)
    assert "answer" not in note_generic
    assert "ประเด็นที่สอบถามเพิ่มเติม" in note_generic


def test_boundary_honest_note_formatting_multi_labels():
    from app.services.grounded_answer import _format_missing_boundary_note
    from app.services.evidence_slots import EvidenceSlot, EvidenceSlotPlan, SlotRequirement

    def _make_slot(slot_id: str, label: str) -> EvidenceSlot:
        return EvidenceSlot(
            slot_id=slot_id,
            subject=None,
            property=label,
            request_text=label,
            retrieval_query=label,
            requirement=SlotRequirement.REQUIRED,
            ordinal=1,
            render_label=label,
        )

    # 1 label
    p1 = EvidenceSlotPlan(slots=(_make_slot("s1", "หัวข้อ ก"),))
    note1 = _format_missing_boundary_note(["s1"], p1)
    assert 'ไม่ปรากฏข้อมูลเกี่ยวกับ "หัวข้อ ก"' in note1

    # 2 labels
    p2 = EvidenceSlotPlan(slots=(_make_slot("s1", "หัวข้อ ก"), _make_slot("s2", "หัวข้อ ข")))
    note2 = _format_missing_boundary_note(["s1", "s2"], p2)
    assert 'ไม่ปรากฏข้อมูลเกี่ยวกับ "หัวข้อ ก" และ "หัวข้อ ข"' in note2

    # 3 labels
    p3 = EvidenceSlotPlan(slots=(
        _make_slot("s1", "หัวข้อ ก"),
        _make_slot("s2", "หัวข้อ ข"),
        _make_slot("s3", "หัวข้อ ค"),
    ))
    note3 = _format_missing_boundary_note(["s1", "s2", "s3"], p3)
    assert 'ไม่ปรากฏข้อมูลเกี่ยวกับ "หัวข้อ ก", "หัวข้อ ข" และ "หัวข้อ ค"' in note3


def test_boundary_honest_rejects_hallucinated_claims_for_missing_facet():
    from app.services.citation_utils import _acceptance_from_claim_state
    from app.services.answer_acceptance import AnswerAcceptanceStatus
    from app.services.evidence_slots import (
        ClaimEvidence,
        ClaimEvidenceAnswer,
        ClaimSupportState,
        EvidenceEdge,
        EvidenceSlot,
        EvidenceSlotPlan,
        SlotRequirement,
    )

    edge = EvidenceEdge(
        source_index=1,
        evidence_id="parent-1",
        source_text="เกณฑ์พ้นสภาพนักศึกษาคือเกรดต่ำกว่า 1.80",
    )
    supported_claim = ClaimEvidence(
        claim_id="claim-1",
        slot_id="slot_academic_status",
        text="เกณฑ์พ้นสภาพนักศึกษาคือเกรดต่ำกว่า 1.80",
        evidence_ids=("parent-1",),
        source_indices=(1,),
        support_state=ClaimSupportState.SUPPORTED,
        evidence_edges=(edge,),
        slot_ids=("slot_academic_status",),
    )
    hallucinated_claim = ClaimEvidence(
        claim_id="claim-2",
        slot_id="slot_fee_waiver",
        text="การขอผ่อนผันค่าธรรมเนียมสามารถทำได้โดยติดต่อฝ่ายการเงิน [1]",
        evidence_ids=(),
        source_indices=(),
        support_state=ClaimSupportState.UNSUPPORTED,
        evidence_edges=(),
        slot_ids=("slot_fee_waiver",),
    )
    claim_answer = ClaimEvidenceAnswer(
        raw_answer="- เกณฑ์พ้นสภาพคือเกรดต่ำกว่า 1.80 [1]\n- การขอผ่อนผันสามารถทำได้ [1]",
        claims=(supported_claim, hallucinated_claim),
        required_slot_ids=("slot_academic_status", "slot_fee_waiver"),
        citations_valid=True,
        scope_covered=False,
        response_bounds_satisfied=True,
    )

    acceptance = _acceptance_from_claim_state(
        claim_answer,
        ["เกณฑ์พ้นสภาพนักศึกษาคือเกรดต่ำกว่า 1.80"],
    )

    assert acceptance.query_satisfied is False
    assert acceptance.status is AnswerAcceptanceStatus.FAIL
    assert acceptance.failure_reason == "answer_not_grounded"

