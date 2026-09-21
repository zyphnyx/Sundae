"""Production-path ownership for whole-document outline and summary evidence."""

from dataclasses import replace
import json

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.answer_acceptance import AnswerAcceptanceStatus
from app.services.evidence_slots import RepairTrace, SlotEvidenceBinding
from app.services.grounded_answer import (
    finalize_generated_answer,
    grounded_trace_metadata,
)
from app.services.llm_generator import (
    NO_EVIDENCE_MESSAGE,
    generate_response,
    generate_response_stream,
)
from app.services.query_orchestrator import plan_and_retrieve
from app.services.rag_pipeline import RerankedResult
from app.services.retrieval_rollout import RetrievalRolloutMode
from app.services.vector_search import RetrievedParentChunk


def _coverage_parent(
    text: str,
    *,
    chunk_id: str = "parent-1",
    document_id: str = "document-1",
    chunk_index: int = 0,
    page_start: int = 1,
) -> RetrievedParentChunk:
    return RetrievedParentChunk(
        id=chunk_id,
        document_id=document_id,
        document_name="Lens care.pdf",
        chunk_index=chunk_index,
        text=text,
        page_start=page_start,
        page_end=page_start,
        retrieval_source="document_coverage",
    )


async def _retrieve_coverage(query: str, text: str):
    parent = _coverage_parent(text)
    retrieve = AsyncMock(
        return_value=RerankedResult(
            parent_chunks=[parent],
            surviving_texts=[parent.text],
            decision="document_coverage",
            retrieval_count=1,
            evidence_count=1,
        )
    )
    embedder = MagicMock()
    embedder.embed_query = AsyncMock()
    planned = await plan_and_retrieve(
        user_query=query,
        organization_id="org-1",
        bot_id="bot-1",
        retrieve_fn=retrieve,
        embedding_service_factory=lambda: embedder,
        rollout_mode=RetrievalRolloutMode.CANDIDATE,
        rollout_percent=100,
    )
    embedder.embed_query.assert_not_awaited()
    return planned


def _mock_ollama_client(content: str) -> MagicMock:
    response = MagicMock()
    response.json.return_value = {"message": {"content": content}}
    response.raise_for_status = MagicMock()
    client = AsyncMock()
    client.post.return_value = response
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    return client


class _FakeStreamResponse:
    def __init__(self, content: str):
        self._content = content

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False

    def raise_for_status(self):
        return None

    async def aiter_lines(self):
        yield json.dumps(
            {"message": {"content": self._content}, "done": True}
        )


class _FakeStreamingClient:
    def __init__(self, content: str):
        self._content = content
        self.stream_payload = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False

    def stream(self, _method, _url, *, json):
        self.stream_payload = json
        return _FakeStreamResponse(self._content)


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_summary_generation_uses_one_grounded_obligation_for_bounded_selection(streaming):
    planned = await _retrieve_coverage(
        "Summarize this document.",
        "# Storage\nKeep lenses dry; never immerse them.\n"
        "# Cleaning\nUse a soft cloth only.",
    )
    settings = MagicMock(llm_model="test-model", ollama_base_url="http://ollama")
    selected = "- Keep lenses dry; never immerse them. [1]\n- Use a soft cloth only. [1]"
    incomplete = "- Keep lenses dry; never immerse them. [1]"
    client = _FakeStreamingClient(incomplete) if streaming else _mock_ollama_client(incomplete)
    with patch("app.services.llm_generator.get_settings", return_value=settings), \
         patch("app.services.llm_generator.httpx.AsyncClient", return_value=client):
        if streaming:
            output = [token async for token in generate_response_stream(
                "Summarize this document.",
                [parent.text for parent in planned.rag_result.parent_chunks],
                retrieved_sources=planned.rag_result.parent_chunks,
                query_intent="DOCUMENT_SUMMARY",
                evidence_slot_plan=planned.plan.evidence_slot_plan,
            )]
            assert output and "Keep lenses dry" in "".join(output)
        else:
            output = await generate_response(
                "Summarize this document.",
                [parent.text for parent in planned.rag_result.parent_chunks],
                retrieved_sources=planned.rag_result.parent_chunks,
                query_intent="DOCUMENT_SUMMARY",
                evidence_slot_plan=planned.plan.evidence_slot_plan,
            )
            assert "Keep lenses dry" in output

    complete_client = _FakeStreamingClient(selected) if streaming else _mock_ollama_client(selected)
    with patch("app.services.llm_generator.get_settings", return_value=settings), \
         patch("app.services.llm_generator.httpx.AsyncClient", return_value=complete_client):
        if streaming:
            output = [token async for token in generate_response_stream(
                "Summarize this document.",
                [parent.text for parent in planned.rag_result.parent_chunks],
                retrieved_sources=planned.rag_result.parent_chunks,
                query_intent="DOCUMENT_SUMMARY",
                evidence_slot_plan=planned.plan.evidence_slot_plan,
            )]
            full_out = "".join(output)
            assert "Keep lenses dry" in full_out and "soft cloth" in full_out
        else:
            output = await generate_response(
                "Summarize this document.",
                [parent.text for parent in planned.rag_result.parent_chunks],
                retrieved_sources=planned.rag_result.parent_chunks,
                query_intent="DOCUMENT_SUMMARY",
                evidence_slot_plan=planned.plan.evidence_slot_plan,
            )
            assert "Keep lenses dry" in output and "soft cloth" in output


@pytest.mark.asyncio
async def test_outline_materializes_one_required_exact_heading_slot_per_topic():
    source = "# Storage\nKeep lenses dry.\n# Cleaning\nUse a soft cloth."

    planned = await _retrieve_coverage(
        "เอกสารนี้กล่าวถึงเรื่องใดบ้าง",
        source,
    )

    slots = planned.plan.evidence_slot_plan.required_slots
    assert [slot.render_label for slot in slots] == ["Storage", "Cleaning"]
    assert all(slot.obligation_kind == "structural_requirement" for slot in slots)
    assert all(slot.property == "heading" for slot in slots)
    assert planned.plan.answer_spec.planner_reason == "non_record_compatibility_route"
    assert planned.plan.original_query == "เอกสารนี้กล่าวถึงเรื่องใดบ้าง"

    assert planned.rag_result.decision == "document_coverage"
    assert len(planned.rag_result.parent_chunks) == 1
    bindings = planned.rag_result.parent_chunks[0].slot_evidence_bindings
    assert [binding.raw_surface for binding in bindings] == ["# Storage", "# Cleaning"]
    assert all(source[binding.start_offset : binding.end_offset] == binding.raw_surface for binding in bindings)
    assert {binding.slot_id for binding in bindings} == {slot.slot_id for slot in slots}
    assert planned.rag_result.slot_acquisition_trace.all_required_acquired is True

    finalized = finalize_generated_answer(
        "- Storage [1]\n- Cleaning [1]",
        planned,
    )
    assert finalized.parent_chunks
    assert "Storage" in finalized.answer
    assert "Cleaning" in finalized.answer


@pytest.mark.asyncio
async def test_summary_materializes_all_topics_under_one_summary_obligation():
    source = (
        "# Storage\nKeep lenses dry; never immerse them.\n"
        "# Cleaning\nUse a soft cloth only."
    )

    planned = await _retrieve_coverage("Summarize this document.", source)

    slots = planned.plan.evidence_slot_plan.required_slots
    assert len(slots) == 2
    assert [slot.render_label for slot in slots] == ["Storage", "Cleaning"]
    assert all(slot.obligation_kind == "bounded_summary" for slot in slots)
    bindings = planned.rag_result.parent_chunks[0].slot_evidence_bindings
    assert [binding.raw_surface for binding in bindings] == [
        "Keep lenses dry; never immerse them.",
        "Use a soft cloth only.",
    ]
    assert all(source[binding.start_offset : binding.end_offset] == binding.raw_surface for binding in bindings)
    assert {binding.slot_id for binding in bindings} == {slot.slot_id for slot in slots}
    assert planned.rag_result.slot_acquisition_trace.all_required_acquired is True

    finalized = finalize_generated_answer(
        "- Keep lenses dry; never immerse them. [1]\n- Use a soft cloth only. [1]",
        planned,
    )
    assert finalized.parent_chunks
    assert "never immerse" in finalized.answer
    assert "soft cloth only" in finalized.answer


@pytest.mark.asyncio
async def test_nonstream_summary_generation_accepts_a_grounded_bounded_selection():
    planned = await _retrieve_coverage(
        "Summarize this document.",
        "# Storage\nKeep lenses dry; never immerse them.\n"
        "# Cleaning\nUse a soft cloth only.",
    )
    client = _mock_ollama_client("- Keep lenses dry; never immerse them. [1]\n- Use a soft cloth only. [1]")
    settings = MagicMock(
        llm_model="test-model",
        ollama_base_url="http://localhost:11434",
    )
    trace = {}

    with patch(
        "app.services.llm_generator.get_settings",
        return_value=settings,
    ), patch(
        "app.services.llm_generator.httpx.AsyncClient",
        return_value=client,
    ):
        answer = await generate_response(
            user_query=planned.plan.standalone_query,
            retrieved_contexts=planned.rag_result.surviving_texts,
            retrieved_sources=planned.rag_result.parent_chunks,
            query_intent=planned.plan.effective_intent,
            answer_contract=planned.plan.answer_contract,
            answer_spec=planned.plan.answer_spec,
            evidence_slot_plan=planned.plan.evidence_slot_plan,
            structured_acquisition_trace=trace,
        )

    assert "Keep lenses dry" in answer
    assert "canonical_answer_draft" in trace
    user_prompt = client.post.call_args.kwargs["json"]["messages"][1]["content"]
    assert all(
        slot.slot_id in user_prompt
        for slot in planned.plan.evidence_slot_plan.required_slots
    )


@pytest.mark.asyncio
async def test_stream_summary_generation_requires_and_returns_every_topic():
    planned = await _retrieve_coverage(
        "Summarize this document.",
        "# Storage\nKeep lenses dry; never immerse them.\n"
        "# Cleaning\nUse a soft cloth only.",
    )
    client = _FakeStreamingClient("- Keep lenses dry; never immerse them. [1]\n- Use a soft cloth only. [1]")
    settings = MagicMock(
        llm_model="test-model",
        ollama_base_url="http://localhost:11434",
    )
    trace = {}

    with patch(
        "app.services.llm_generator.get_settings",
        return_value=settings,
    ), patch(
        "app.services.llm_generator.httpx.AsyncClient",
        return_value=client,
    ):
        answer = "".join(
            [
                token
                async for token in generate_response_stream(
                    user_query=planned.plan.standalone_query,
                    retrieved_contexts=planned.rag_result.surviving_texts,
                    retrieved_sources=planned.rag_result.parent_chunks,
                    query_intent=planned.plan.effective_intent,
                    answer_contract=planned.plan.answer_contract,
                    answer_spec=planned.plan.answer_spec,
                    evidence_slot_plan=planned.plan.evidence_slot_plan,
                    structured_acquisition_trace=trace,
                )
            ]
        )

    assert "never immerse" in answer
    assert "soft cloth only" in answer
    assert set(trace["canonical_answer_draft"]["required_slot_ids"]) == {
        slot.slot_id for slot in planned.plan.evidence_slot_plan.required_slots
    }
    assert all(
        slot.slot_id in client.stream_payload["messages"][1]["content"]
        for slot in planned.plan.evidence_slot_plan.required_slots
    )


@pytest.mark.asyncio
async def test_stream_summary_generation_accepts_a_grounded_bounded_selection():
    planned = await _retrieve_coverage(
        "Summarize this document.",
        "# Storage\nKeep lenses dry; never immerse them.\n"
        "# Cleaning\nUse a soft cloth only.",
    )
    client = _FakeStreamingClient("- Keep lenses dry; never immerse them. [1]\n- Use a soft cloth only. [1]")
    settings = MagicMock(
        llm_model="test-model",
        ollama_base_url="http://localhost:11434",
    )

    with patch(
        "app.services.llm_generator.get_settings",
        return_value=settings,
    ), patch(
        "app.services.llm_generator.httpx.AsyncClient",
        return_value=client,
    ):
        tokens = [
            token
            async for token in generate_response_stream(
                user_query=planned.plan.standalone_query,
                retrieved_contexts=planned.rag_result.surviving_texts,
                retrieved_sources=planned.rag_result.parent_chunks,
                query_intent=planned.plan.effective_intent,
                answer_contract=planned.plan.answer_contract,
                answer_spec=planned.plan.answer_spec,
                evidence_slot_plan=planned.plan.evidence_slot_plan,
            )
        ]

    full_output = "".join(tokens)
    assert full_output and "Keep lenses dry" in full_output


@pytest.mark.asyncio
async def test_trace_round_trip_preserves_dynamic_slots_and_exact_bindings():
    planned = await _retrieve_coverage(
        "Summarize this document.",
        "# Storage\nKeep lenses dry; never immerse them.\n"
        "# Cleaning\nUse a soft cloth only.",
    )
    trace = grounded_trace_metadata(
        planned,
        claim_answer=None,
        repair_trace=RepairTrace(),
    )
    payload = json.loads(
        json.dumps(
            {
                "plan": planned.plan.user_message_metadata,
                "trace": trace,
            },
            ensure_ascii=False,
        )
    )

    serialized_slots = payload["plan"]["evidence_slot_plan"]["slots"]
    serialized_bindings = payload["trace"]["slot_acquisition"][
        "canonical_evidence_slices"
    ]
    hydrated_bindings = tuple(
        SlotEvidenceBinding.from_dict(binding) for binding in serialized_bindings
    )
    assert {slot["slot_id"] for slot in serialized_slots} == {
        binding.slot_id for binding in hydrated_bindings
    }
    assert all(
        planned.rag_result.parent_chunks[0].text[
            binding.start_offset : binding.end_offset
        ]
        == binding.raw_surface
        for binding in hydrated_bindings
    )


@pytest.mark.asyncio
async def test_summary_keeps_separate_source_lines_owned_by_the_same_topic():
    source = (
        "# Storage guidance\nKeep dry.\nNever immerse.\n"
        "# Cleaning guidance\nUse soft cloth only."
    )

    planned = await _retrieve_coverage("Summarize this document.", source)

    bindings = planned.rag_result.parent_chunks[0].slot_evidence_bindings
    assert bindings[0].raw_surface == "Keep dry.\nNever immerse."
    assert source[bindings[0].start_offset : bindings[0].end_offset] == (
        "Keep dry.\nNever immerse."
    )


@pytest.mark.asyncio
async def test_summary_proceeds_with_surviving_structural_topics_when_presentation_diverges():
    planned = await _retrieve_coverage(
        "Summarize this document.",
        "# Storage\nKeep lenses dry.\n• Cleaning guidance\nUse soft cloth only.",
    )

    assert planned.rag_result.parent_chunks != []
    assert planned.rag_result.decision != "document_summary_topic_unavailable"
    assert [
        binding.raw_surface
        for parent in planned.rag_result.parent_chunks
        for binding in parent.slot_evidence_bindings
    ] == ["Keep lenses dry.", "Use soft cloth only."]


@pytest.mark.asyncio
async def test_real_coverage_selector_proof_is_materialized_after_fetch(monkeypatch):
    parent = _coverage_parent(
        "# Storage\nKeep lenses dry.\n# Cleaning\nUse a soft cloth."
    )
    fetch = AsyncMock(return_value=[parent])
    monkeypatch.setattr(
        "app.services.rag_pipeline.fetch_document_overview_chunks",
        fetch,
    )
    embedder = MagicMock()
    embedder.embed_query = AsyncMock()

    planned = await plan_and_retrieve(
        user_query="What topics does this document cover?",
        organization_id="org-1",
        bot_id="bot-1",
        embedding_service_factory=lambda: embedder,
        rollout_mode=RetrievalRolloutMode.CANDIDATE,
        rollout_percent=100,
    )

    fetch.assert_awaited_once()
    embedder.embed_query.assert_not_awaited()
    assert planned.rag_result.retrieval_count == 1
    assert planned.rag_result.evidence_count == 1
    assert [
        slot.render_label for slot in planned.plan.evidence_slot_plan.required_slots
    ] == ["Storage", "Cleaning"]
    assert planned.rag_result.slot_acquisition_trace.all_required_acquired is True


@pytest.mark.asyncio
async def test_real_summary_coverage_retains_required_topics_across_parents(monkeypatch):
    opening = _coverage_parent(
        "Lens care operating guide.",
        chunk_id="opening",
        chunk_index=0,
        page_start=1,
    )
    storage = _coverage_parent(
        "# Storage\nKeep lenses dry; never immerse them.",
        chunk_id="storage",
        chunk_index=1,
        page_start=2,
    )
    cleaning = _coverage_parent(
        "# Cleaning\nUse a soft cloth only.",
        chunk_id="cleaning",
        chunk_index=2,
        page_start=3,
    )
    fetch = AsyncMock(return_value=[opening, storage, cleaning])
    monkeypatch.setattr(
        "app.services.rag_pipeline.fetch_document_overview_chunks",
        fetch,
    )

    planned = await plan_and_retrieve(
        user_query="Summarize this document.",
        organization_id="org-1",
        bot_id="bot-1",
        rollout_mode=RetrievalRolloutMode.CANDIDATE,
        rollout_percent=100,
    )

    assert planned.rag_result.retrieval_count == 3
    assert [parent.id for parent in planned.rag_result.parent_chunks] == [
        "storage",
        "cleaning",
    ]
    slots = planned.plan.evidence_slot_plan.required_slots
    assert len(slots) == 2
    assert [slot.render_label for slot in slots] == ["Storage", "Cleaning"]
    assert {
        binding.slot_id
        for parent in planned.rag_result.parent_chunks
        for binding in parent.slot_evidence_bindings
    } == {slot.slot_id for slot in slots}

    accepted = finalize_generated_answer(
        "- Keep lenses dry; never immerse them. [1]\n"
        "- Use a soft cloth only. [2]",
        planned,
    )
    assert [parent.id for parent in accepted.parent_chunks] == [
        "storage",
        "cleaning",
    ]


@pytest.mark.asyncio
async def test_reconstructed_summary_claim_keeps_the_selected_grounded_point():
    planned = await _retrieve_coverage(
        "Summarize this document.",
        "# Storage\nKeep lenses dry; never immerse them.\n"
        "# Cleaning\nUse a soft cloth only.",
    )

    reconstructed = finalize_generated_answer(
        "- Keep lenses dry; never immerse them. [1]\n- Use a soft cloth only. [1]",
        planned,
    )

    assert reconstructed.parent_chunks
    assert "never immerse" in reconstructed.answer
    assert "soft cloth only" in reconstructed.answer
    assert reconstructed.claim_answer is not None
    assert reconstructed.claim_answer.missing_slot_ids == ()


@pytest.mark.asyncio
async def test_supplied_summary_draft_cannot_be_complete_with_arbitrary_truncation():
    planned = await _retrieve_coverage(
        "Summarize this document.",
        "# Storage\nKeep lenses dry; never immerse them.\n"
        "# Cleaning\nUse a soft cloth only.",
    )
    complete = finalize_generated_answer(
        "- Keep lenses dry; never immerse them. [1]\n"
        "- Use a soft cloth only. [1]",
        planned,
    )
    assert complete.canonical_draft is not None
    assert complete.parent_chunks
    truncated = replace(
        complete.canonical_draft,
        claims=complete.canonical_draft.claims[:1],
    )

    rejected = finalize_generated_answer(
        "Keep lenses dry; never immerse them. [1]",
        planned,
        canonical_draft=truncated,
    )

    assert not rejected.parent_chunks
    assert rejected.acceptance is not None
    assert rejected.acceptance.status == AnswerAcceptanceStatus.FAIL


@pytest.mark.asyncio
async def test_summary_keeps_supported_points_when_a_trailing_heading_has_no_body():
    planned = await _retrieve_coverage(
        "Summarize this document.",
        "# Storage\nKeep lenses dry.\n# Cleaning",
    )

    assert planned.rag_result.parent_chunks
    assert planned.rag_result.decision == "document_coverage"
    assert [
        binding.raw_surface
        for parent in planned.rag_result.parent_chunks
        for binding in parent.slot_evidence_bindings
    ] == ["Keep lenses dry."]


@pytest.mark.asyncio
async def test_summary_fails_closed_for_heading_only_coverage():
    planned = await _retrieve_coverage(
        "Summarize this document.",
        "# Storage\n# Cleaning",
    )

    assert planned.rag_result.parent_chunks == []
    assert planned.rag_result.decision == "document_summary_topic_unavailable"


@pytest.mark.asyncio
async def test_coverage_fails_closed_when_document_identity_is_missing():
    parent = _coverage_parent("# Storage guidance\nKeep lenses dry.")
    parent.document_id = ""
    retrieve = AsyncMock(
        return_value=RerankedResult(
            parent_chunks=[parent],
            surviving_texts=[parent.text],
            decision="document_coverage",
            retrieval_count=1,
            evidence_count=1,
        )
    )

    planned = await plan_and_retrieve(
        user_query="Summarize this document.",
        organization_id="org-1",
        bot_id="bot-1",
        retrieve_fn=retrieve,
        rollout_mode=RetrievalRolloutMode.CANDIDATE,
        rollout_percent=100,
    )

    assert planned.rag_result.parent_chunks == []
    assert planned.rag_result.decision == "document_coverage_topics_unavailable"


@pytest.mark.asyncio
async def test_document_summary_is_not_limited_by_query_obligation_slot_budget():
    source = "\n".join(
        f"# Topic {index}\nTopic {index} requires review."
        for index in range(1, 10)
    )

    planned = await _retrieve_coverage("Summarize this document.", source)

    assert planned.plan.evidence_slot_plan.overflowed is False
    assert planned.rag_result.parent_chunks
    assert planned.rag_result.decision == "document_coverage"
    assert len(planned.plan.evidence_slot_plan.required_slots) == 9
    assert {
        binding.structural_scope_surface
        for parent in planned.rag_result.parent_chunks
        for binding in parent.slot_evidence_bindings
    } == {f"# Topic {index}" for index in range(1, 10)}

    content = "\n".join(
        f"- Topic {index} requires review. [1]" for index in range(1, 10)
    )
    client = _mock_ollama_client(content)
    settings = MagicMock(
        llm_model="test-model",
        ollama_base_url="http://localhost:11434",
    )
    trace = {}
    with patch(
        "app.services.llm_generator.get_settings",
        return_value=settings,
    ), patch(
        "app.services.llm_generator.httpx.AsyncClient",
        return_value=client,
    ):
        answer = await generate_response(
            user_query=planned.plan.standalone_query,
            retrieved_contexts=planned.rag_result.surviving_texts,
            retrieved_sources=planned.rag_result.parent_chunks,
            query_intent=planned.plan.effective_intent,
            answer_contract=planned.plan.answer_contract,
            answer_spec=planned.plan.answer_spec,
            evidence_slot_plan=planned.plan.evidence_slot_plan,
            structured_acquisition_trace=trace,
        )

    assert answer != NO_EVIDENCE_MESSAGE
    assert all(f"Topic {index} requires review." in answer for index in range(1, 10))
    assert "canonical_answer_draft" in trace


@pytest.mark.asyncio
async def test_noncoverage_result_cannot_claim_document_coverage_ownership():
    parent = _coverage_parent("# Storage\nKeep lenses dry.")
    retrieve = AsyncMock(
        return_value=RerankedResult(
            parent_chunks=[parent],
            surviving_texts=[parent.text],
            decision="reranked",
        )
    )

    planned = await plan_and_retrieve(
        user_query="Summarize this document.",
        organization_id="org-1",
        bot_id="bot-1",
        retrieve_fn=retrieve,
        rollout_mode=RetrievalRolloutMode.CANDIDATE,
        rollout_percent=100,
    )

    assert planned.rag_result.parent_chunks == []
    assert planned.rag_result.decision == "required_slot_unavailable"
    assert len(planned.plan.evidence_slot_plan.required_slots) == 1


@pytest.mark.asyncio
async def test_full_summary_detects_completeness_intent_and_requires_all_topics():
    source = (
        "# Storage\nKeep lenses dry; never immerse them.\n"
        "# Cleaning\nUse a soft cloth only."
    )

    planned = await _retrieve_coverage("สรุปเนื้อหาทั้งหมดของเอกสารนี้", source)

    assert planned.plan.evidence_slot_plan.coverage_mode == "full_summary"
    slots = planned.plan.evidence_slot_plan.required_slots
    assert len(slots) == 2
    assert all(slot.obligation_kind == "full_summary" for slot in slots)
    assert planned.rag_result.decision == "document_coverage"

    # Fully covered answer
    finalized = finalize_generated_answer(
        "- Keep lenses dry; never immerse them. [1]\n- Use a soft cloth only. [1]",
        planned,
    )
    assert finalized.parent_chunks
    assert "never immerse" in finalized.answer
    assert "soft cloth only" in finalized.answer


@pytest.mark.asyncio
async def test_full_summary_fails_to_salient_subset_when_topics_missing_and_never_returns_no_evidence():
    source = (
        "# Storage\nKeep lenses dry; never immerse them.\n"
        "# Cleaning"
    )

    planned = await _retrieve_coverage("สรุปทุกหัวข้อในเอกสารนี้", source)

    assert planned.plan.evidence_slot_plan.coverage_mode == "full_summary"
    # Cleaning has no body, so omitted_topic_ids contains Cleaning
    assert "Cleaning" in planned.plan.evidence_slot_plan.omitted_topic_ids
    assert planned.rag_result.decision == "document_coverage_salient_subset"

    finalized = finalize_generated_answer(
        "- Keep lenses dry; never immerse them. [1]",
        planned,
    )
    assert not finalized.parent_chunks
    assert finalized.answer != NO_EVIDENCE_MESSAGE
    assert "หลักฐานที่มีไม่เพียงพอ" in finalized.answer
    assert finalized.rejection_reason == "query_not_satisfied"


@pytest.mark.asyncio
async def test_bounded_summary_boundary_note_exposed_when_topics_omitted():
    source = (
        "# Storage\nKeep lenses dry; never immerse them.\n"
        "# Cleaning"
    )

    planned = await _retrieve_coverage("Summarize this document.", source)

    assert planned.plan.evidence_slot_plan.coverage_mode == "bounded_summary"
    assert "Cleaning" in planned.plan.evidence_slot_plan.omitted_topic_ids
    assert planned.rag_result.decision == "document_coverage"

    finalized = finalize_generated_answer(
        "- Keep lenses dry; never immerse them. [1]",
        planned,
    )
    assert finalized.parent_chunks
    assert "Keep lenses dry" in finalized.answer
    assert "ข้อจำกัดของข้อมูล" in finalized.answer
    assert "Cleaning" in finalized.answer
