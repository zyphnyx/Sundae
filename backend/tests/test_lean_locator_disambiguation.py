"""Independent locator identity and missing-boundary regressions."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services.answer_spec import AnswerShape, AnswerSpecification
from app.services.locator_navigation import StructuralNavigationResult, StructuralNavigationStatus
from app.services.query_orchestrator import build_query_plan, plan_and_retrieve
from app.services.semantic_query_planner import AuthorizedDocument
from app.services.title_identity import SourceTitleIdentity
from app.services.vector_search import ActiveParentPage, RetrievedParentChunk
from app.utils.document_structure import LocatorResolution, LocatorResolutionStatus, StructuralAnchor


def _scenario(query, titles=("Cedar Laboratory Regulation", "Orchard Workshop Regulation"), persisted=False):
    documents = tuple(AuthorizedDocument(
        id=f"doc-{i}", name=f"upload-{i}.pdf", status="ready", active_ingestion_run_id="active",
        title_identities=(SourceTitleIdentity(title, "first_page_heading", 1, ingestion_run_id="active"),)
        if persisted else (),
    ) for i, title in enumerate(titles))
    plan = replace(build_query_plan(query), resolved_documents=documents,
                   answer_spec=AnswerSpecification(AnswerShape.SCALAR))
    anchors = tuple(StructuralAnchor(
        document_id=d.id, document_name=d.name, ingestion_run_id="active", parent_id=f"boundary-{i}",
        chunk_index=4, raw_heading="Article 5", kind="article", ordinal="5", anchor_id=f"anchor-{i}",
    ) for i, d in enumerate(documents))
    locator = plan.locator_plan.with_resolutions((LocatorResolution(
        plan.locator_plan.mentions[0], LocatorResolutionStatus.AMBIGUOUS, candidates=anchors,
    ),))
    boundaries = tuple(RetrievedParentChunk(
        id=a.parent_id, document_id=a.document_id, document_name=a.document_name,
        ingestion_run_id=a.ingestion_run_id, chunk_index=4,
        text="Article 5\nEquipment must be inspected before use.\nArticle 6",
    ) for a in anchors)
    openings = tuple(RetrievedParentChunk(
        id=f"opening-{i}", document_id=d.id, document_name=d.name,
        ingestion_run_id="active", chunk_index=0, page_start=1,
        text=f'This regulation is called "{title}".\nArticle 1',
    ) for i, (d, title) in enumerate(zip(documents, titles)))
    return plan, locator, boundaries, openings


async def _run(monkeypatch, query, *, titles=None, persisted=False, page_status="ok",
               wrong_boundary=False, stale_anchor=False, unrelated_mention=False,
               wrong_opening=False, missing_boundary=False, entity=None, unauthorized=False,
               boundary_error=False, wrong_boundary_run=False,
               navigation_status=StructuralNavigationStatus.SUFFICIENT):
    args = {} if titles is None else {"titles": titles}
    plan, locator, boundaries, openings = _scenario(query, persisted=persisted, **args)
    if stale_anchor:
        resolution = locator.resolutions[0]
        locator = locator.with_resolutions((replace(resolution, candidates=(
            replace(resolution.candidates[0], ingestion_run_id="retired"), resolution.candidates[1],
        )),))
    if unrelated_mention:
        openings = (replace(openings[0], text='The audit discusses "Cedar Laboratory Regulation".'), openings[1])
    if entity:
        plan = replace(plan, answer_spec=AnswerSpecification(AnswerShape.SCALAR, scope={"entity": entity}))
    if unauthorized:
        plan = replace(plan, resolved_documents=(plan.resolved_documents[1],))

    async def fetch(**kwargs):
        i = int(kwargs["document_id"].split("-")[-1])
        assert kwargs["organization_id"] == "org" and kwargs["bot_id"] == "bot"
        assert kwargs["limit"] == 1 and kwargs["ingestion_run_id"] == "active"
        if kwargs["start_chunk_index"] == 0:
            return ActiveParentPage(parents=(openings[1] if wrong_opening else openings[i],))
        parent = boundaries[1] if wrong_boundary else boundaries[i]
        if boundary_error:
            raise RuntimeError("Synthetic database read failure")
        if wrong_boundary_run:
            parent = replace(parent, ingestion_run_id="retired")
        return ActiveParentPage(parents=() if missing_boundary else (parent,), status=page_status)

    page_fetch = AsyncMock(side_effect=fetch)
    monkeypatch.setattr("app.services.lean_retrieval.fetch_active_parent_page", page_fetch, raising=False)
    # Hybrid top-k misses the requested article entirely, even though the resolver knows it.
    search = AsyncMock(return_value=[replace(boundaries[1], id="irrelevant", chunk_index=9)])
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", search)
    navigation = AsyncMock(side_effect=[
        StructuralNavigationResult(StructuralNavigationStatus.AMBIGUOUS),
        StructuralNavigationResult(navigation_status, parent_chunks=(boundaries[0],)),
    ])
    result = await plan_and_retrieve(
        user_query=query, query_plan=plan, organization_id="org", bot_id="bot", answer_path="lean",
        locator_resolver_fn=AsyncMock(return_value=locator), locator_navigation_fn=navigation,
        embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1])),
    )
    return result, page_fetch, navigation


@pytest.mark.asyncio
@pytest.mark.parametrize("query,titles", [
    ("Under Cedar Laboratory Regulation, what does article 5 require?",
     ("Cedar Laboratory Regulation", "Orchard Workshop Regulation")),
    ("ตามระเบียบศูนย์ดาราศาสตร์ตะวันตก ข้อ ๕ กำหนดอะไรบ้าง",
     ("ระเบียบศูนย์ดาราศาสตร์ตะวันตก ว่าด้วยเครื่องมือ", "ระเบียบศูนย์ภูมิศาสตร์ตะวันออก")),
])
async def test_first_page_document_context_recovers_missing_boundary(monkeypatch, query, titles):
    result, fetch, navigation = await _run(monkeypatch, query, titles=titles)
    assert result.rag_result.decision == "lean_hybrid_locator_recovery"
    assert [p.id for p in result.rag_result.parent_chunks] == ["boundary-0"]
    assert result.locator_plan.resolutions[0].selected[0].document_id == "doc-0"
    assert navigation.await_count == 2
    assert any(call.kwargs["start_chunk_index"] == 4 for call in fetch.await_args_list)
    proof = result.rag_result.retrieval_trace["ownership_proofs_by_parent_id"]["boundary-0"]
    assert proof["document_owned"] and proof["accepted"]


@pytest.mark.asyncio
async def test_verified_title_recovers_boundary_without_opening_fetch(monkeypatch):
    result, fetch, _ = await _run(
        monkeypatch, "Under Cedar Laboratory Regulation, what does article 5 require?", persisted=True,
    )
    assert result.rag_result.decision == "lean_hybrid_locator_recovery"
    assert not any(call.kwargs["document_id"] == "doc-0" and call.kwargs["start_chunk_index"] == 0
                   for call in fetch.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [
    {"titles": ("Cedar Laboratory Regulation", "Cedar Laboratory Regulation")},
    {"page_status": "active_run_mismatch"},
    {"page_status": "document_not_eligible"},
    {"wrong_boundary": True},
    {"stale_anchor": True},
    {"unrelated_mention": True},
    {"wrong_opening": True},
    {"missing_boundary": True},
    {"entity": "Unrelated Maritime Institute"},
    {"unauthorized": True},
    {"boundary_error": True},
    {"wrong_boundary_run": True},
])
async def test_context_recovery_fails_closed(monkeypatch, options):
    result, _, navigation = await _run(
        monkeypatch, "Under Cedar Laboratory Regulation, what does article 5 require?", **options,
    )
    assert result.rag_result.decision == "lean_locator_ownership_unproven"
    assert result.rag_result.parent_chunks == []
    assert navigation.await_count == 1


@pytest.mark.asyncio
async def test_recovery_still_requires_complete_locator_boundary(monkeypatch):
    result, _, _ = await _run(
        monkeypatch, "Under Cedar Laboratory Regulation, what does article 5 require?",
        navigation_status=StructuralNavigationStatus.BOUNDARY_NOT_FOUND,
    )
    assert result.rag_result.decision == "lean_locator_boundary_unproven"
    assert result.rag_result.parent_chunks == []


@pytest.mark.asyncio
async def test_shared_topic_does_not_select_a_document(monkeypatch):
    result, fetch, _ = await _run(monkeypatch, "What does article 5 say about inspections?")
    assert result.rag_result.decision == "lean_locator_ownership_unproven"
    fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_short_locator_word_cannot_be_a_document_context(monkeypatch):
    result, fetch, _ = await _run(
        monkeypatch, "ตามข้อ ๕ กำหนดอะไรบ้าง", titles=("ข้อ ๕", "บททั่วไป"),
    )
    assert result.rag_result.decision == "lean_locator_ownership_unproven"
    assert not any(call.kwargs["start_chunk_index"] == 4 for call in fetch.await_args_list)
