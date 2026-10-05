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
from app.services.rag_pipeline import RerankedResult, retrieve_and_rerank
from app.services.retrieval_rollout import RetrievalRolloutMode
from app.services.vector_search import RetrievedParentChunk
from app.utils.query_intent import QueryIntent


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
async def test_summary_generation_enforces_typed_topic_obligations_for_bounded_selection(streaming):
    planned = await _retrieve_coverage(
        "Summarize this document.",
        "# Storage\nKeep lenses dry; never immerse them.\n"
        "# Cleaning\nUse a soft cloth only.",
    )
    assert planned.plan.evidence_slot_plan.coverage_mode == "bounded_summary"
    slots = planned.plan.evidence_slot_plan.required_slots
    assert len(slots) == 2
    assert [slot.render_label for slot in slots] == ["Storage", "Cleaning"]
    assert all(slot.obligation_kind == "bounded_summary" for slot in slots)
    assert planned.plan.evidence_slot_plan.required_topic_ids == ("Storage", "Cleaning")

    settings = MagicMock(llm_model="test-model", ollama_base_url="http://ollama")
    selected = "- Keep lenses dry; never immerse them. [1]\n- Use a soft cloth only. [1]"
    incomplete = "- Keep lenses dry; never immerse them. [1]"

    # Incomplete generation fails finalization lifecycle identically for stream & nonstream
    incomplete_client = _FakeStreamingClient(incomplete) if streaming else _mock_ollama_client(incomplete)
    incomplete_trace = {}
    with patch("app.services.llm_generator.get_settings", return_value=settings), \
         patch("app.services.llm_generator.httpx.AsyncClient", return_value=incomplete_client):
        if streaming:
            tokens = [token async for token in generate_response_stream(
                planned.plan.standalone_query,
                planned.rag_result.surviving_texts,
                retrieved_sources=planned.rag_result.parent_chunks,
                query_intent=planned.plan.effective_intent,
                answer_contract=planned.plan.answer_contract,
                answer_spec=planned.plan.answer_spec,
                evidence_slot_plan=planned.plan.evidence_slot_plan,
                structured_acquisition_trace=incomplete_trace,
            )]
            incomplete_output = "".join(tokens)
        else:
            incomplete_output = await generate_response(
                planned.plan.standalone_query,
                planned.rag_result.surviving_texts,
                retrieved_sources=planned.rag_result.parent_chunks,
                query_intent=planned.plan.effective_intent,
                answer_contract=planned.plan.answer_contract,
                answer_spec=planned.plan.answer_spec,
                evidence_slot_plan=planned.plan.evidence_slot_plan,
                structured_acquisition_trace=incomplete_trace,
            )
        assert "Keep lenses dry" in incomplete_output

    incomplete_finalized = finalize_generated_answer(
        incomplete_output,
        planned,
        canonical_draft=incomplete_trace.get("canonical_answer_draft"),
    )
    assert not incomplete_finalized.parent_chunks
    assert incomplete_finalized.acceptance is not None
    assert incomplete_finalized.acceptance.status == AnswerAcceptanceStatus.FAIL

    # Complete generation passes finalization lifecycle identically for stream & nonstream
    complete_client = _FakeStreamingClient(selected) if streaming else _mock_ollama_client(selected)
    complete_trace = {}
    with patch("app.services.llm_generator.get_settings", return_value=settings), \
         patch("app.services.llm_generator.httpx.AsyncClient", return_value=complete_client):
        if streaming:
            tokens = [token async for token in generate_response_stream(
                planned.plan.standalone_query,
                planned.rag_result.surviving_texts,
                retrieved_sources=planned.rag_result.parent_chunks,
                query_intent=planned.plan.effective_intent,
                answer_contract=planned.plan.answer_contract,
                answer_spec=planned.plan.answer_spec,
                evidence_slot_plan=planned.plan.evidence_slot_plan,
                structured_acquisition_trace=complete_trace,
            )]
            complete_output = "".join(tokens)
        else:
            complete_output = await generate_response(
                planned.plan.standalone_query,
                planned.rag_result.surviving_texts,
                retrieved_sources=planned.rag_result.parent_chunks,
                query_intent=planned.plan.effective_intent,
                answer_contract=planned.plan.answer_contract,
                answer_spec=planned.plan.answer_spec,
                evidence_slot_plan=planned.plan.evidence_slot_plan,
                structured_acquisition_trace=complete_trace,
            )
        assert "Keep lenses dry" in complete_output and "soft cloth" in complete_output

    complete_finalized = finalize_generated_answer(
        complete_output,
        planned,
        canonical_draft=complete_trace.get("canonical_answer_draft"),
    )
    assert complete_finalized.parent_chunks
    assert "never immerse" in complete_finalized.answer or "Keep lenses dry" in complete_finalized.answer
    assert "soft cloth" in complete_finalized.answer
    assert complete_finalized.acceptance is not None
    assert complete_finalized.acceptance.status != AnswerAcceptanceStatus.FAIL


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
async def test_summary_materializes_typed_topic_obligations_for_selected_topics():
    source = (
        "# Storage\nKeep lenses dry; never immerse them.\n"
        "# Cleaning\nUse a soft cloth only."
    )

    planned = await _retrieve_coverage("Summarize this document.", source)

    assert planned.plan.evidence_slot_plan.coverage_mode == "bounded_summary"
    assert planned.plan.evidence_slot_plan.discovered_topic_ids == ("Storage", "Cleaning")
    assert planned.plan.evidence_slot_plan.selected_topic_ids == ("Storage", "Cleaning")
    assert planned.plan.evidence_slot_plan.required_topic_ids == ("Storage", "Cleaning")
    assert planned.plan.evidence_slot_plan.omitted_topic_ids == ()
    assert planned.plan.evidence_slot_plan.omitted_topic_count == 0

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
    assert finalized.acceptance is not None
    assert finalized.acceptance.status != AnswerAcceptanceStatus.FAIL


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

    finalized = finalize_generated_answer(
        answer,
        planned,
        canonical_draft=trace.get("canonical_answer_draft"),
    )
    assert finalized.parent_chunks
    assert "Keep lenses dry" in finalized.answer
    assert "soft cloth" in finalized.answer
    assert finalized.acceptance is not None
    assert finalized.acceptance.status != AnswerAcceptanceStatus.FAIL

    incomplete_finalized = finalize_generated_answer(
        "- Keep lenses dry; never immerse them. [1]",
        planned,
    )
    assert not incomplete_finalized.parent_chunks
    assert incomplete_finalized.acceptance is not None
    assert incomplete_finalized.acceptance.status == AnswerAcceptanceStatus.FAIL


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

    finalized = finalize_generated_answer(
        answer,
        planned,
        canonical_draft=trace.get("canonical_answer_draft"),
    )
    assert finalized.parent_chunks
    assert "never immerse" in finalized.answer
    assert "soft cloth only" in finalized.answer
    assert finalized.acceptance is not None
    assert finalized.acceptance.status != AnswerAcceptanceStatus.FAIL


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
    trace = {}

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
                structured_acquisition_trace=trace,
            )
        ]

    full_output = "".join(tokens)
    assert full_output and "Keep lenses dry" in full_output
    assert "soft cloth only" in full_output

    finalized = finalize_generated_answer(
        full_output,
        planned,
        canonical_draft=trace.get("canonical_answer_draft"),
    )
    assert finalized.parent_chunks
    assert finalized.acceptance is not None
    assert finalized.acceptance.status != AnswerAcceptanceStatus.FAIL

    incomplete_stream_finalized = finalize_generated_answer(
        "- Keep lenses dry; never immerse them. [1]",
        planned,
    )
    assert not incomplete_stream_finalized.parent_chunks
    assert incomplete_stream_finalized.acceptance is not None
    assert incomplete_stream_finalized.acceptance.status == AnswerAcceptanceStatus.FAIL


@pytest.mark.asyncio
async def test_trace_round_trip_preserves_dynamic_slots_and_exact_bindings():
    from app.services.grounded_answer import private_grounded_trace_metadata
    planned = await _retrieve_coverage(
        "Summarize this document.",
        "# Storage\nKeep lenses dry; never immerse them.\n"
        "# Cleaning\nUse a soft cloth only.",
    )
    trace = private_grounded_trace_metadata(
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
async def test_named_document_summary_excludes_other_files_before_topic_discovery(monkeypatch):
    slide = _coverage_parent(
        "# AI Strategy\nBuild a secure enterprise knowledge platform.",
        chunk_id="slide-parent",
        document_id="slide-document",
    )
    unrelated = _coverage_parent(
        "# Merger Meeting\nApprove the telecom company merger.",
        chunk_id="other-parent",
        document_id="other-document",
    )
    fetch = AsyncMock(return_value=[slide, unrelated])
    monkeypatch.setattr(
        "app.services.rag_pipeline.fetch_document_overview_chunks", fetch
    )

    result = await retrieve_and_rerank(
        query_text="Summarize the slide deck.",
        query_embedding=[],
        organization_id="org-1",
        bot_id="bot-1",
        query_intent=QueryIntent.DOCUMENT_SUMMARY,
        document_scope_ids=("slide-document",),
    )

    assert [parent.id for parent in result.parent_chunks] == ["slide-parent"]
    assert all("Merger Meeting" not in topic for topic in result.discovered_topic_ids)
    assert all("Merger Meeting" not in topic for topic in result.omitted_topic_ids)


@pytest.mark.asyncio
async def test_summary_subject_scopes_content_named_document_before_topic_discovery(monkeypatch):
    legal = _coverage_parent(
        "ข้อบังคับสถาบันปัญญาประดิษฐ์แห่งชาติ\n# มาตรการเยียวยา\nให้ทบทวนผลกระทบ",
        chunk_id="legal-parent",
        document_id="legal-document",
    )
    unrelated = _coverage_parent(
        "# Merger Meeting\nApprove a telecom merger.",
        chunk_id="other-parent",
        document_id="other-document",
    )
    monkeypatch.setattr(
        "app.services.rag_pipeline.fetch_document_overview_chunks",
        AsyncMock(return_value=[legal, unrelated]),
    )

    result = await retrieve_and_rerank(
        query_text="สรุปภาพรวมของเอกสารข้อบังคับสถาบันปัญญาประดิษฐ์แห่งชาติ",
        query_embedding=[],
        organization_id="org-1",
        bot_id="bot-1",
        query_intent=QueryIntent.DOCUMENT_SUMMARY,
        named_document_subject="ข้อบังคับสถาบันปัญญาประดิษฐ์แห่งชาติ",
    )

    assert [parent.document_id for parent in result.parent_chunks] == ["legal-document"]
    assert all("Merger Meeting" not in topic for topic in result.omitted_topic_ids)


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

    assert planned.rag_result.parent_chunks == [parent]
    assert planned.rag_result.decision == "partial_coverage"
    assert planned.rag_result.slot_acquisition_trace.all_required_acquired is False
    assert not planned.rag_result.slot_acquisition_trace.canonical_evidence_slices
    assert len(planned.plan.evidence_slot_plan.required_slots) == 1


@pytest.mark.asyncio
async def test_full_summary_detects_completeness_intent_and_requires_all_topics():
    source = (
        "# Storage\nKeep lenses dry; never immerse them.\n"
        "# Cleaning\nUse a soft cloth only."
    )

    planned = await _retrieve_coverage("สรุปเนื้อหาทั้งหมดของเอกสารนี้", source)

    assert planned.plan.evidence_slot_plan.coverage_mode == "full_summary"
    assert planned.plan.evidence_slot_plan.required_topic_ids == ("Storage", "Cleaning")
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
    assert planned.plan.evidence_slot_plan.discovered_topic_ids == ("Storage", "Cleaning")
    assert planned.plan.evidence_slot_plan.selected_topic_ids == ("Storage",)
    assert planned.plan.evidence_slot_plan.required_topic_ids == ("Storage", "Cleaning")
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
    assert planned.plan.evidence_slot_plan.discovered_topic_ids == ("Storage", "Cleaning")
    assert planned.plan.evidence_slot_plan.selected_topic_ids == ("Storage",)
    assert planned.plan.evidence_slot_plan.required_topic_ids == ("Storage",)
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


@pytest.mark.asyncio
async def test_summary_gracefully_falls_back_when_documents_lack_structural_headings():
    source = (
        "Strategic Analysis: Overview and Objectives\n"
        "Students will evaluate organizational resources and external environments.\n"
        "Grading policy: Midterm Exam 30%, Final Project 40%, Quizzes 30%."
    )

    planned = await _retrieve_coverage("สรุปเอกสาร", source)

    assert planned.rag_result.parent_chunks != []
    assert len(planned.rag_result.parent_chunks) == 1
    assert planned.rag_result.parent_chunks[0].text == source
    assert planned.rag_result.decision == "document_coverage"

    finalized = finalize_generated_answer(
        "รายวิชานี้ครอบคลุม Strategic Analysis โดยมีการประเมินคะแนนจาก Midterm Exam 30%, Final Project 40%, และ Quizzes 30% [1]",
        planned,
    )
    assert finalized.parent_chunks
    assert finalized.answer != NO_EVIDENCE_MESSAGE
    assert "หลักฐานที่มีไม่เพียงพอ" not in finalized.answer


@pytest.mark.asyncio
async def test_multi_document_summary_does_not_wipe_chunks_when_one_document_lacks_headings():
    parent1 = _coverage_parent(
        "# Course Syllabus\nIT423 System Administration.\nClass meets every Wednesday.",
        chunk_id="p-1",
        document_id="doc-syllabus",
    )
    parent2 = _coverage_parent(
        "Week 1: Strategic Analysis and Frameworks.\nPorter's Five Forces and SWOT Analysis.",
        chunk_id="p-2",
        document_id="doc-slides",
    )

    retrieve = AsyncMock(
        return_value=RerankedResult(
            parent_chunks=[parent1, parent2],
            surviving_texts=[parent1.text, parent2.text],
            decision="document_coverage",
            retrieval_count=2,
            evidence_count=2,
        )
    )
    embedder = MagicMock()
    embedder.embed_query = AsyncMock()
    planned = await plan_and_retrieve(
        user_query="สรุปเอกสาร",
        organization_id="org-1",
        bot_id="bot-1",
        retrieve_fn=retrieve,
        embedding_service_factory=lambda: embedder,
        rollout_mode=RetrievalRolloutMode.CANDIDATE,
        rollout_percent=100,
    )

    assert len(planned.rag_result.parent_chunks) == 2
    assert {p.document_id for p in planned.rag_result.parent_chunks} == {"doc-syllabus", "doc-slides"}
    assert planned.rag_result.decision == "document_coverage"

    finalized = finalize_generated_answer(
        "- Course Syllabus: IT423 System Administration meets every Wednesday. [1]\n"
        "- Strategic Analysis: Frameworks include Porter's Five Forces and SWOT Analysis. [2]",
        planned,
    )
    assert finalized.parent_chunks
    assert finalized.answer != NO_EVIDENCE_MESSAGE
    assert "หลักฐานที่มีไม่เพียงพอ" not in finalized.answer


@pytest.mark.asyncio
async def test_summary_falls_back_to_presentation_sections_when_structural_missing():
    source = (
        "• Introduction to System Architecture\nBasic concepts and network topology.\n"
        "• Course Policies and Expectations\nAttendance is mandatory for all lab sessions."
    )

    planned = await _retrieve_coverage("Summarize this document.", source)

    assert planned.rag_result.parent_chunks != []
    assert planned.plan.evidence_slot_plan.selected_topic_ids


@pytest.mark.asyncio
async def test_multi_document_summary_materializes_document_slots_when_all_documents_have_headings():
    parent1 = _coverage_parent(
        "# Course Syllabus\nIT423 System Administration.\nClass meets every Wednesday.",
        chunk_id="p-1",
        document_id="doc-syllabus",
    )
    parent2 = _coverage_parent(
        "# Strategic Analysis\nPorter's Five Forces and SWOT Analysis.\n# Market Positioning\nCompetitive positioning matrix.",
        chunk_id="p-2",
        document_id="doc-slides",
    )

    retrieve = AsyncMock(
        return_value=RerankedResult(
            parent_chunks=[parent1, parent2],
            surviving_texts=[parent1.text, parent2.text],
            decision="document_coverage",
            retrieval_count=2,
            evidence_count=2,
        )
    )
    embedder = MagicMock()
    embedder.embed_query = AsyncMock()
    planned = await plan_and_retrieve(
        user_query="สรุปเอกสาร",
        organization_id="org-1",
        bot_id="bot-1",
        retrieve_fn=retrieve,
        embedding_service_factory=lambda: embedder,
        rollout_mode=RetrievalRolloutMode.CANDIDATE,
        rollout_percent=100,
    )

    # Must materialize exactly 2 document-level summary slots, NOT 3+ granular heading topics
    assert len(planned.plan.evidence_slot_plan.required_slots) == 2
    assert all(
        slot.obligation_kind == "bounded_summary"
        for slot in planned.plan.evidence_slot_plan.required_slots
    )
    assert len(planned.rag_result.parent_chunks) == 2
    assert {p.document_id for p in planned.rag_result.parent_chunks} == {"doc-syllabus", "doc-slides"}
    assert planned.rag_result.decision == "document_coverage"

    # Conversational summary with 2 key points (one per document) succeeds completeness
    finalized = finalize_generated_answer(
        "- Course Syllabus: IT423 System Administration meets every Wednesday. [1]\n"
        "- Strategic Analysis: Frameworks include Porter's Five Forces and SWOT Analysis. [2]",
        planned,
    )
    assert finalized.parent_chunks
    assert finalized.answer != NO_EVIDENCE_MESSAGE
    assert "หลักฐานที่มีไม่เพียงพอ" not in finalized.answer


@pytest.mark.asyncio
async def test_validated_cited_draft_fallback_slot_preserves_authority_when_chunk_has_multiple_slots():
    from app.services.llm_generator import _build_validated_cited_draft
    from app.services.evidence_slots import EvidenceSlot, EvidenceSlotPlan, SlotRequirement

    slot1 = EvidenceSlot(
        slot_id="slot-1",
        subject=None,
        property="summary",
        request_text="สรุปเอกสาร",
        retrieval_query="query",
        requirement=SlotRequirement.REQUIRED,
        ordinal=1,
        obligation_kind="bounded_summary",
        render_label="Topic 1",
    )
    slot2 = EvidenceSlot(
        slot_id="slot-2",
        subject=None,
        property="summary",
        request_text="สรุปเอกสาร",
        retrieval_query="query",
        requirement=SlotRequirement.REQUIRED,
        ordinal=2,
        obligation_kind="bounded_summary",
        render_label="Topic 2",
    )
    slot_plan = EvidenceSlotPlan(
        slots=(slot1, slot2),
        operation="summarize",
        completeness_policy="all_required",
        max_subqueries=2,
    )

    parent = _coverage_parent(
        "Content with multiple topics.",
        chunk_id="p-multi",
        document_id="doc-1",
    )
    binding1 = SlotEvidenceBinding(
        slot_id="slot-1",
        evidence_id="p-multi",
        source_unit_id="p-multi:span:0:10",
        parent_id="p-multi",
        raw_surface="Content with",
        document_id="doc-1",
        binding_kind="validated_parent_span",
    )
    binding2 = SlotEvidenceBinding(
        slot_id="slot-2",
        evidence_id="p-multi",
        source_unit_id="p-multi:span:11:20",
        parent_id="p-multi",
        raw_surface="multiple topics",
        document_id="doc-1",
        binding_kind="validated_parent_span",
    )
    parent = replace(
        parent,
        evidence_slot_ids=("slot-1", "slot-2"),
        slot_evidence_bindings=(binding1, binding2),
    )

    draft = _build_validated_cited_draft(
        "- สรุปข้อมูลสำคัญจากเอกสาร [1]",
        slot_plan=slot_plan,
        retrieved_sources=[parent],
        source_texts=[parent.text],
        provenance_mode="server_validated_document_summary_synthesis",
    )
    assert draft is not None
    assert len(draft.claims) == 1
    assert len(draft.claims[0].slot_ids) == 1
    assert draft.claims[0].slot_ids[0] in {"slot-1", "slot-2"}


@pytest.mark.asyncio
async def test_multi_document_summary_disambiguates_duplicate_document_names():
    p1 = RetrievedParentChunk(
        id="c1",
        document_id="doc-1",
        document_name="Report.pdf",
        text="Financial summary: revenue increased by 15% in Q3.",
        retrieval_source="document_coverage",
    )
    p2 = RetrievedParentChunk(
        id="c2",
        document_id="doc-2",
        document_name="Report.pdf",
        text="Operational risk: supply chain bottlenecks mitigated.",
        retrieval_source="document_coverage",
    )
    retrieve = AsyncMock(
        return_value=RerankedResult(
            parent_chunks=[p1, p2],
            surviving_texts=[p1.text, p2.text],
            decision="document_coverage",
            retrieval_count=2,
            evidence_count=2,
        )
    )
    embedder = MagicMock()
    embedder.embed_query = AsyncMock()
    planned = await plan_and_retrieve(
        user_query="สรุปเอกสาร",
        organization_id="org-1",
        bot_id="bot-1",
        retrieve_fn=retrieve,
        embedding_service_factory=lambda: embedder,
        rollout_mode=RetrievalRolloutMode.CANDIDATE,
        rollout_percent=100,
    )

    slots = planned.plan.evidence_slot_plan.required_slots
    assert len(slots) == 2
    # Ensure render labels are unique and disambiguated
    assert slots[0].render_label != slots[1].render_label
    assert len(planned.plan.evidence_slot_plan.selected_topic_ids) == 2
    assert len(planned.plan.evidence_slot_plan.required_topic_ids) == 2

    # Verify finalization accepts claims citing each document without collision
    finalized = finalize_generated_answer(
        "- Financial report: revenue increased by 15% in Q3. [1]\n"
        "- Operational report: supply chain bottlenecks mitigated. [2]",
        planned,
    )
    assert finalized.parent_chunks
    assert finalized.answer != NO_EVIDENCE_MESSAGE
    assert "หลักฐานที่มีไม่เพียงพอ" not in finalized.answer


@pytest.mark.asyncio
async def test_cross_lingual_multi_document_summary_acceptance():
    from app.services.llm_generator import _build_validated_cited_draft

    p1 = RetrievedParentChunk(
        id="p-syllabus",
        document_id="doc-syllabus",
        document_name="IT423 Syllabus 1_2569.pdf",
        text="Course Grading: Midterm Exam 30%, Final Project 40%, Quizzes 30%.",
        retrieval_source="document_coverage",
    )
    p2 = RetrievedParentChunk(
        id="p-slides",
        document_id="doc-slides",
        document_name="Week1-Strategic Analysis.pdf",
        text="การวิเคราะห์เชิงกลยุทธ์: การประเมินสภาพแวดล้อมภายในและภายนอกองค์กรและกรอบการทำงาน",
        retrieval_source="document_coverage",
    )
    retrieve = AsyncMock(
        return_value=RerankedResult(
            parent_chunks=[p1, p2],
            surviving_texts=[p1.text, p2.text],
            decision="document_coverage",
            retrieval_count=2,
            evidence_count=2,
        )
    )
    embedder = MagicMock()
    embedder.embed_query = AsyncMock()
    planned = await plan_and_retrieve(
        user_query="สรุปเอกสาร",
        organization_id="org-1",
        bot_id="bot-1",
        retrieve_fn=retrieve,
        embedding_service_factory=lambda: embedder,
        rollout_mode=RetrievalRolloutMode.CANDIDATE,
        rollout_percent=100,
    )

    thai_summary = (
        "- IT423 Syllabus: การวัดผลประกอบด้วยการสอบกลางภาค 30% โครงงานปลายภาค 40% และควิซ 30% [1]\n"
        "- Strategic Analysis: สรุปกรอบการวิเคราะห์สภาพแวดล้อมทางธุรกิจและกลยุทธ์องค์กร [2]"
    )
    draft = _build_validated_cited_draft(
        thai_summary,
        planned.rag_result.surviving_texts,
        slot_plan=planned.plan.evidence_slot_plan,
        retrieved_sources=planned.rag_result.parent_chunks,
        provenance_mode="server_validated_document_summary_synthesis",
    )
    assert draft is not None
    assert len(draft.claims) == 2

    finalized = finalize_generated_answer(
        thai_summary,
        planned,
        canonical_draft=draft.to_dict(),
    )
    assert finalized.parent_chunks
    assert finalized.acceptance is not None
    assert finalized.acceptance.status == AnswerAcceptanceStatus.PASS
    assert finalized.answer != NO_EVIDENCE_MESSAGE
    assert "หลักฐานที่มีไม่เพียงพอ" not in finalized.answer


@pytest.mark.asyncio
async def test_validated_cited_draft_rejects_unbacked_slot_when_edge_binding_missing():
    from app.services.llm_generator import _build_validated_cited_draft
    from app.services.evidence_slots import EvidenceSlot, EvidenceSlotPlan, SlotRequirement

    s1 = EvidenceSlot(
        slot_id="slot-1",
        subject=None,
        property="summary",
        request_text="สรุปเอกสาร",
        retrieval_query="query",
        requirement=SlotRequirement.REQUIRED,
        ordinal=1,
        obligation_kind="bounded_summary",
        render_label="Topic 1",
    )
    slot_plan = EvidenceSlotPlan(
        slots=(s1,),
        operation="summarize",
        completeness_policy="all_required",
        max_subqueries=1,
    )

    # Source has slot_evidence_bindings populated, but NONE for slot-1
    b_other = SlotEvidenceBinding(
        slot_id="slot-other",
        evidence_id="p-other",
        source_unit_id="p-other:span:0:10",
        parent_id="p-other",
        raw_surface="Some surface",
        document_id="doc-1",
        binding_kind="validated_parent_span",
    )
    parent = _coverage_parent(
        "Content lacking binding for slot-1.",
        chunk_id="p-unbacked",
        document_id="doc-1",
    )
    parent = replace(
        parent,
        evidence_slot_ids=("slot-other",),
        slot_evidence_bindings=(b_other,),
    )

    # Claim cites [1], but source has no binding matching slot-1
    draft = _build_validated_cited_draft(
        "- สรุปข้อมูล [1]",
        slot_plan=slot_plan,
        retrieved_sources=[parent],
        source_texts=[parent.text],
        provenance_mode="server_validated_document_summary_synthesis",
    )
    # Must fail closed and return None rather than creating an unbacked claim edge
    assert draft is None


@pytest.mark.asyncio
async def test_multi_document_summary_prevents_cross_document_slot_binding_and_complete_parent_collapse():
    """Verify that when a chunk from document A mentions document B's title/keywords,

    it does not steal document B's summary slot or prune document B's chunks via complete_parent_ids.
    """
    p1 = RetrievedParentChunk(
        id="p-syllabus-1",
        document_id="doc-syllabus",
        document_name="IT423 Syllabus 1_2569.pdf",
        text="IT423 Syllabus: หัวข้อสัปดาห์ที่ 1 คือ การวิเคราะห์เชิงกลยุทธ์ (Strategic Analysis) และการวัดผล",
        retrieval_source="document_coverage",
    )
    p2 = RetrievedParentChunk(
        id="p-strategic-1",
        document_id="doc-strategic",
        document_name="Week1-Strategic Analysis.pdf",
        text="การวิเคราะห์เชิงกลยุทธ์: กรอบแนวคิด SWOT และ Porter's Five Forces สำหรับการประเมินสภาพแวดล้อม",
        retrieval_source="document_coverage",
    )
    retrieve = AsyncMock(
        return_value=RerankedResult(
            parent_chunks=[p1, p2],
            surviving_texts=[p1.text, p2.text],
            decision="document_coverage",
            retrieval_count=2,
            evidence_count=2,
        )
    )
    embedder = MagicMock()
    embedder.embed_query = AsyncMock()
    planned = await plan_and_retrieve(
        user_query="สรุปเอกสาร",
        organization_id="org-1",
        bot_id="bot-1",
        retrieve_fn=retrieve,
        embedding_service_factory=lambda: embedder,
        rollout_mode=RetrievalRolloutMode.CANDIDATE,
        rollout_percent=100,
    )

    # Both documents must survive in parent_chunks without collapsing to 1 chunk
    assert len(planned.rag_result.parent_chunks) == 2
    surviving_doc_ids = {p.document_id for p in planned.rag_result.parent_chunks}
    assert surviving_doc_ids == {"doc-syllabus", "doc-strategic"}

    # Verify slot bindings are strictly document-scoped
    slots = planned.plan.evidence_slot_plan.required_slots
    assert len(slots) == 2
    slot_by_doc = {slot.entity_key: slot.slot_id for slot in slots}

    syllabus_parent = next(p for p in planned.rag_result.parent_chunks if p.document_id == "doc-syllabus")
    strategic_parent = next(p for p in planned.rag_result.parent_chunks if p.document_id == "doc-strategic")

    syllabus_bindings = {b.slot_id for b in syllabus_parent.slot_evidence_bindings}
    strategic_bindings = {b.slot_id for b in strategic_parent.slot_evidence_bindings}

    # Syllabus parent must NOT bind to strategic slot despite mentioning "การวิเคราะห์เชิงกลยุทธ์"
    assert slot_by_doc["doc-syllabus"] in syllabus_bindings
    assert slot_by_doc["doc-strategic"] not in syllabus_bindings

    # Strategic parent must only bind to strategic slot
    assert slot_by_doc["doc-strategic"] in strategic_bindings
    assert slot_by_doc["doc-syllabus"] not in strategic_bindings


@pytest.mark.asyncio
async def test_bind_parent_slots_prevents_cross_document_binding_with_custom_non_uuid_doc_ids():
    """Verify that _bind_parent_slots isolates document-scoped slots even with arbitrary non-UUID doc IDs."""
    from app.services.rag_pipeline import _bind_parent_slots
    from app.services.evidence_slots import EvidenceSlot, SlotRequirement, SourceConstraint

    p1 = RetrievedParentChunk(
        id="p-1",
        document_id="doc-syllabus",
        document_name="Syllabus.pdf",
        text="Syllabus: Weekly topics include Strategic Analysis, SWOT, and Final Project.",
        retrieval_source="document_coverage",
    )
    slot_strategic = EvidenceSlot(
        slot_id="slot-summary-strategic",
        subject=None,
        property="summary",
        request_text="สรุปเอกสาร",
        retrieval_query="Strategic Analysis",
        requirement=SlotRequirement.REQUIRED,
        ordinal=1,
        entity_key="doc-strategic",
        obligation_kind="bounded_summary",
        render_label="Strategic Analysis",
        source_constraints=(
            SourceConstraint(
                kind="scope.topic",
                request_text="สรุปเอกสาร",
                value="Strategic Analysis",
            ),
        ),
    )
    # Direct call to _bind_parent_slots without passing known_document_ids
    bound = _bind_parent_slots(p1, [slot_strategic])
    # Must NOT bind slot_strategic to p1 because entity_key ('doc-strategic') != p1.document_id ('doc-syllabus')
    assert not any(b.slot_id == "slot-summary-strategic" for b in bound.slot_evidence_bindings)
