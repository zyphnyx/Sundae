from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.evidence_ownership import assess_evidence_ownership
from app.services.evidence_slots import EvidenceSlot, EvidenceSlotPlan, SlotRequirement
from app.services.lean_retrieval import _locator_document_context, _ownership_proofs_for_parents
from app.services.query_orchestrator import build_query_plan, plan_and_retrieve
from app.services.query_transformer import TransformedQuery
from app.services.rag_pipeline import RerankedResult, retrieve_and_rerank
from app.services.semantic_query_planner import AuthorizedDocument
from app.services.vector_search import RetrievedParentChunk
from app.utils.query_intent import QueryIntent


def _embedding():
    return SimpleNamespace(embed_query=AsyncMock(return_value=[0.1]))


def _empty_reranker(monkeypatch):
    monkeypatch.setattr(
        "app.services.lean_retrieval.get_reranker_service",
        lambda: SimpleNamespace(rerank=AsyncMock(return_value=[])),
    )


def _ready_document(document_id: str, name: str) -> AuthorizedDocument:
    return AuthorizedDocument(
        id=document_id,
        name=name,
        status="ready",
        active_ingestion_run_id="active",
    )


@pytest.mark.parametrize(("query", "expected"), [
    (
        "Under Article 6(1) of the Personal Data Protection Act, what safeguards apply?",
        "Personal Data Protection Act",
    ),
    (
        "According to Section 4 from the California Consumer Privacy Act; list the duties.",
        "California Consumer Privacy Act",
    ),
    (
        "ตามมาตรา ๔ แห่งพระราชบัญญัติการดูแลคลังสินค้า มีข้อยกเว้นใด",
        "พระราชบัญญัติการดูแลคลังสินค้า",
    ),
    (
        "ในกฎ 12 ของระเบียบการขนส่งสินค้า ข้อใดใช้บังคับ",
        "ระเบียบการขนส่งสินค้า",
    ),
])
def test_locator_document_context_keeps_post_locator_document_reference(query, expected):
    assert _locator_document_context(query) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize('route', ['hybrid', 'dense_fallback'])
@pytest.mark.parametrize('configured_depth,caller_depth,final_depth', [(20, 10, 5), (20, 28, 3)])
@pytest.mark.parametrize('query,target_text,target_rank', [
    ('How long are kiln inspection records retained?', 'Kiln inspection records remain for 11 years.', 12),
    ('Which orchard valves need replacement?', 'The eastern orchard valves require replacement.', 16),
])
async def test_candidate_pool_reaches_configured_depth_before_final_reranking(
    monkeypatch, route, configured_depth, caller_depth, final_depth, query, target_text, target_rank,
):
    pool = [RetrievedParentChunk(
        id=f'candidate-{index}', document_id='operations', ingestion_run_id='active',
        text=target_text if index == target_rank - 1 else f'General maintenance note {index}.',
    ) for index in range(32)]

    async def fetch_candidates(**kwargs):
        return pool[:kwargs['top_k']]

    hybrid = AsyncMock(side_effect=RuntimeError('synthetic hybrid outage')
                       if route == 'dense_fallback' else fetch_candidates)
    dense = AsyncMock(side_effect=fetch_candidates)

    async def rank_candidates(*, passages, top_k, **kwargs):
        indices = sorted(range(len(passages)), key=lambda index: passages[index] != target_text)
        return [SimpleNamespace(original_index=index,
                                score=0.95 if passages[index] == target_text else 0.25)
                for index in indices[:top_k]]

    rerank = AsyncMock(side_effect=rank_candidates)
    monkeypatch.setattr('app.services.lean_retrieval.search_parent_chunks_hybrid', hybrid)
    monkeypatch.setattr('app.services.lean_retrieval.search_parent_chunks', dense)
    monkeypatch.setattr('app.services.lean_retrieval.get_reranker_service',
                        lambda: SimpleNamespace(rerank=rerank))
    monkeypatch.setattr('app.services.lean_retrieval.get_settings', lambda: SimpleNamespace(
        vector_search_top_k=configured_depth, rag_lean_top_k=final_depth, rag_lean_min_rerank_score=0.4,
    ))
    plan = replace(build_query_plan(query), evidence_slot_plan=EvidenceSlotPlan(),
                   resolved_documents=(_ready_document('operations', 'Operations.pdf'),))
    transformed = TransformedQuery(
        original_query=query, canonical_query=query, lexical_query=query,
        keywords=[], used_llm=False, transform_reason='synthetic_candidate_depth',
    )
    result = await plan_and_retrieve(
        user_query=query, query_plan=plan, organization_id='org', bot_id='bot',
        answer_path='lean', embedding_service_factory=_embedding,
        retrieval_top_k=caller_depth, rerank_top_k=99,
        transform_fn=AsyncMock(return_value=transformed),
    )
    expected_depth = max(configured_depth, caller_depth)
    assert hybrid.await_args.kwargs['top_k'] == expected_depth
    assert hybrid.await_args.kwargs['organization_id'] == 'org'
    assert hybrid.await_args.kwargs['bot_id'] == 'bot'
    if route == 'dense_fallback':
        dense.assert_awaited_once()
        assert dense.await_args.kwargs['top_k'] == expected_depth
        assert dense.await_args.kwargs['organization_id'] == 'org'
        assert dense.await_args.kwargs['bot_id'] == 'bot'
    else:
        dense.assert_not_awaited()
    rerank.assert_awaited_once()
    assert rerank.await_args.kwargs['passages'] == [parent.text for parent in pool[:expected_depth]]
    assert rerank.await_args.kwargs['top_k'] == final_depth
    assert rerank.await_args.kwargs['score_threshold'] == 0.0
    assert result.rag_result.parent_chunks[0].id == pool[target_rank - 1].id
    assert result.rag_result.parent_chunks[0].reranker_score == 0.95
    assert len(result.rag_result.parent_chunks) == final_depth
    assert result.rag_result.retrieval_count == expected_depth


@pytest.mark.asyncio
async def test_lean_retrieval_keeps_authorized_candidates_without_slot_bindings(monkeypatch):
    parent = RetrievedParentChunk(id="p", document_id="allowed", ingestion_run_id="active", text="Pump capacity is 7 litres.")
    search = AsyncMock(return_value=[parent])
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", search)
    _empty_reranker(monkeypatch)
    query = "What is the pump capacity?"
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=replace(build_query_plan(query), resolved_documents=(_ready_document('allowed', 'Operations.pdf'),)),
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        embedding_service_factory=_embedding,
        retrieve_fn=retrieve_and_rerank,
    )
    assert result.answer_path == "lean"
    assert result.rag_result.parent_chunks == [parent]
    assert not parent.slot_evidence_bindings
    assert search.await_args.kwargs["organization_id"] == "org"
    assert search.await_args.kwargs["bot_id"] == "bot"


@pytest.mark.asyncio
@pytest.mark.parametrize(("subject", "text"), [
    ("warehouse throughput", "Maximum load is 18 pallets per dispatch window."),
    ("laboratory sample retention", "Specimens remain archived for 14 days."),
])
async def test_descriptive_subject_keeps_authorized_ranked_candidate(monkeypatch, subject, text):
    parent = RetrievedParentChunk(
        id="p",
        document_id="authorized",
        document_name="Operations.pdf",
        ingestion_run_id="active",
        text=text,
    )
    monkeypatch.setattr(
        "app.services.lean_retrieval.search_parent_chunks_hybrid",
        AsyncMock(return_value=[parent]),
    )
    _empty_reranker(monkeypatch)
    query = f"What does the {subject} guidance require?"
    plan = replace(
        build_query_plan(query),
        answer_spec=AnswerSpecification(AnswerShape.SCALAR, scope={"subject": subject}),
        resolved_documents=(_ready_document("authorized", "Operations.pdf"),),
    )
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        embedding_service_factory=_embedding,
    )
    assert result.rag_result.parent_chunks == [parent]
    proof = result.rag_result.retrieval_trace["ownership_proofs_by_parent_id"]["p"]
    assert proof["accepted"] is True
    assert proof["scope"] == {"subject": subject}


def test_structural_heading_ownership_inherits_to_leaf_but_not_unrelated_header():
    plan = replace(
        build_query_plan("What is the Cedar Warehouse capacity?"),
        answer_spec=AnswerSpecification(
            AnswerShape.SCALAR,
            scope={"entity": "Cedar Warehouse"},
        ),
    )
    anchor = RetrievedParentChunk(
        id="warehouse-heading",
        document_id="operations",
        document_name="Operations.pdf",
        ingestion_run_id="active",
        chunk_index=10,
        text="# Cedar Warehouse",
        structurally_required=True,
        structural_group_ids=("warehouse-group",),
        structural_scope_id="warehouse-scope",
        evidence_provenance=("structural_anchor",),
    )
    leaf = RetrievedParentChunk(
        id="warehouse-capacity",
        document_id="operations",
        document_name="Operations.pdf",
        ingestion_run_id="active",
        chunk_index=11,
        text="Maximum load is 18 pallets.",
        structurally_required=True,
        structural_group_ids=("warehouse-group",),
        structural_scope_id="warehouse-scope",
        evidence_provenance=("structural_expansion",),
    )
    collision = RetrievedParentChunk(
        id="laboratory-heading",
        document_id="operations",
        document_name="Operations.pdf",
        ingestion_run_id="active",
        chunk_index=12,
        text="# Lumenite Laboratory",
        structurally_required=True,
        structural_group_ids=("warehouse-group",),
        structural_scope_id="laboratory-scope",
        evidence_provenance=("structural_anchor",),
    )
    stale_leaf = replace(
        leaf,
        id="warehouse-capacity-stale",
        ingestion_run_id="stale",
    )
    proofs = _ownership_proofs_for_parents(
        parents=(anchor, leaf, collision, stale_leaf),
        plan=plan,
        authorized_document_ids=("operations",),
    )
    assert proofs["warehouse-heading"]["accepted"] is True
    assert proofs["warehouse-capacity"]["accepted"] is True
    assert proofs["warehouse-capacity"]["proof_kind"] == "hierarchical_inheritance"
    assert proofs["warehouse-capacity"]["inherited_from_parent_id"] == "warehouse-heading"
    assert proofs["laboratory-heading"]["accepted"] is False
    assert proofs["warehouse-capacity-stale"]["accepted"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "canonical", "lexical"),
    [
        ("How does kiln startup work?", "ceramic kiln ignition sequence", "kiln ignition"),
        ("How are orchard rows closed?", "orchard winter shutdown steps", "winter shutdown"),
    ],
)
async def test_lean_retrieval_executes_custom_transform_for_embedding_and_search(
    monkeypatch,
    query,
    canonical,
    lexical,
):
    transformed = TransformedQuery(
        original_query=query,
        canonical_query=canonical,
        lexical_query=lexical,
        keywords=lexical.split(),
        used_llm=True,
        transform_reason="synthetic_test",
    )
    transform = AsyncMock(return_value=transformed)
    embedding = AsyncMock(return_value=[0.25])
    search = AsyncMock(return_value=[RetrievedParentChunk(
        id="p",
        document_id="d",
        text=f"Source material for {lexical}.",
    )])
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", search)
    _empty_reranker(monkeypatch)
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=replace(build_query_plan(query), resolved_documents=(_ready_document('d', 'Operations.pdf'),)),
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        transform_fn=transform,
        embedding_service_factory=lambda: SimpleNamespace(embed_query=embedding),
    )
    transform.assert_awaited_once_with(query)
    embedding.assert_awaited_once_with(canonical)
    assert search.await_args.kwargs["query_text"] == lexical
    assert result.transformed_query is transformed


@pytest.mark.asyncio
async def test_named_document_authorization_survives_lean_ranking(monkeypatch):
    parents = [
        RetrievedParentChunk(id="p", document_id="allowed", text="Capacity 7 litres."),
        RetrievedParentChunk(id="q", document_id="other", text="Capacity 70 litres."),
    ]
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", AsyncMock(return_value=parents))
    _empty_reranker(monkeypatch)
    query = "What is the pump capacity?"
    plan = replace(build_query_plan(query), resolved_documents=(SimpleNamespace(id="allowed", name=""),))
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        embedding_service_factory=_embedding,
    )
    assert [parent.document_id for parent in result.rag_result.parent_chunks] == ["allowed"]


@pytest.mark.asyncio
async def test_unresolved_explicit_document_never_uses_other_documents(monkeypatch):
    search = AsyncMock(side_effect=AssertionError("must not search outside unresolved document scope"))
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", search)
    query = "What is the pump capacity?"
    plan = replace(
        build_query_plan(query),
        answer_spec=AnswerSpecification(AnswerShape.SCALAR, scope={"document": "Unlinked Manual"}),
        resolved_documents=(_ready_document('other', 'Other Manual.pdf'),),
        clarification_reason="document_not_found",
    )
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
    )
    assert result.rag_result.decision == "lean_document_scope_unresolved"
    search.assert_not_awaited()


@pytest.mark.asyncio
async def test_lean_hybrid_failure_uses_authorized_dense_fallback(monkeypatch):
    parent = RetrievedParentChunk(id="p", document_id="d", ingestion_run_id="active", text="Capacity 7 litres.")
    dense = AsyncMock(return_value=[parent])
    monkeypatch.setattr(
        "app.services.lean_retrieval.search_parent_chunks_hybrid",
        AsyncMock(side_effect=RuntimeError("offline")),
    )
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks", dense)
    _empty_reranker(monkeypatch)
    query = "What is the pump capacity?"
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=replace(build_query_plan(query), resolved_documents=(_ready_document('d', 'Operations.pdf'),)),
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        embedding_service_factory=_embedding,
    )
    assert result.rag_result.parent_chunks == [parent]
    assert dense.await_args.kwargs["organization_id"] == "org"
    assert dense.await_args.kwargs["bot_id"] == "bot"


@pytest.mark.asyncio
@pytest.mark.parametrize("matching", ["single_candidate", "ambiguous", "stale_run"])
async def test_locator_fallback_requires_one_owned_active_boundary(monkeypatch, matching):
    from app.services.locator_navigation import StructuralNavigationResult, StructuralNavigationStatus
    from app.utils.document_structure import LocatorResolution, LocatorResolutionStatus, StructuralAnchor

    query = "Explain section 5."
    plan = build_query_plan(query)
    mention = plan.locator_plan.mentions[0]
    anchor_count = 1 if matching in {"single_candidate", "stale_run"} else 2
    plan = replace(plan, resolved_documents=tuple(
        _ready_document(f'd{i}', f'Reference Volume {i}.pdf') for i in range(anchor_count)))
    anchors = tuple(
        StructuralAnchor(
            document_id=f"d{i}",
            document_name=f"Reference Volume {i}.pdf",
            ingestion_run_id="active",
            parent_id=f"p{i}",
            chunk_index=0,
            raw_heading="Section 5",
            kind="section",
            ordinal="5",
            anchor_id=f"a{i}",
        )
        for i in range(anchor_count)
    )
    locator = plan.locator_plan.with_resolutions((LocatorResolution(
        mention,
        LocatorResolutionStatus.AMBIGUOUS,
        candidates=anchors,
    ),))
    parent = RetrievedParentChunk(
        id="p0",
        document_id="d0",
        document_name="Reference Volume 0.pdf",
        text="Section 5: calibration sequence.",
        ingestion_run_id="old" if matching == "stale_run" else "active",
    )
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", AsyncMock(return_value=[parent]))
    navigation = AsyncMock(side_effect=[
        StructuralNavigationResult(StructuralNavigationStatus.AMBIGUOUS),
        StructuralNavigationResult(StructuralNavigationStatus.SUFFICIENT, parent_chunks=(parent,)),
    ])
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        locator_resolver_fn=AsyncMock(return_value=locator),
        locator_navigation_fn=navigation,
        embedding_service_factory=_embedding,
    )
    if matching == "single_candidate":
        assert result.rag_result.decision == "lean_hybrid_locator_recovery"
        assert result.rag_result.parent_chunks == [parent]
    else:
        assert result.rag_result.decision == "lean_locator_ownership_unproven"
        assert result.rag_result.parent_chunks == []
        assert navigation.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["direct", "hybrid"])
@pytest.mark.parametrize(("entity", "fact"), [
    ("Cedar Warehouse", "Maximum load is 18 pallets."),
    ("Lumen Laboratory", "Samples remain archived for 14 days."),
])
async def test_locator_anchor_entity_proof_survives_on_continuation_leaf(
    monkeypatch,
    route,
    entity,
    fact,
):
    from app.services.locator_navigation import StructuralNavigationResult, StructuralNavigationStatus
    from app.utils.document_structure import LocatorResolution, LocatorResolutionStatus, StructuralAnchor

    query = "What does section 5 require?"
    plan = replace(
        build_query_plan(query),
        answer_spec=AnswerSpecification(AnswerShape.SCALAR, scope={"entity": entity}),
        resolved_documents=(_ready_document('operations', 'Operations.pdf'),),
    )
    mention = plan.locator_plan.mentions[0]
    anchor = StructuralAnchor(
        document_id="operations",
        document_name="Operations.pdf",
        ingestion_run_id="active",
        parent_id="heading",
        chunk_index=5,
        raw_heading=f"Section 5 — {entity}",
        title=entity,
        kind="section",
        ordinal="5",
        anchor_id="section-5",
        continuation_parent_ids=("leaf",),
    )
    locator = plan.locator_plan.with_resolutions((LocatorResolution(
        mention,
        LocatorResolutionStatus.AMBIGUOUS,
        candidates=(anchor,),
    ),))
    leaf = RetrievedParentChunk(
        id="leaf",
        document_id="operations",
        document_name="Operations.pdf",
        ingestion_run_id="active",
        chunk_index=6,
        text=fact,
    )
    unselected = RetrievedParentChunk(
        id="other-boundary",
        document_id="operations",
        document_name="Operations.pdf",
        ingestion_run_id="active",
        chunk_index=7,
        text=f"Unselected material mentioning {entity}.",
    )
    sufficient = StructuralNavigationResult(
        StructuralNavigationStatus.SUFFICIENT,
        parent_chunks=(leaf, unselected),
    )
    if route == "direct":
        navigation = AsyncMock(return_value=sufficient)
        search = AsyncMock(side_effect=AssertionError("direct navigation must not search"))
    else:
        navigation = AsyncMock(side_effect=[
            StructuralNavigationResult(StructuralNavigationStatus.AMBIGUOUS),
            sufficient,
        ])
        search = AsyncMock(return_value=[leaf, unselected])
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", search)
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        locator_resolver_fn=AsyncMock(return_value=locator),
        locator_navigation_fn=navigation,
        embedding_service_factory=_embedding,
    )
    assert result.rag_result.parent_chunks == [leaf]
    assert result.rag_result.decision == (
        "lean_structural_candidates" if route == "direct" else "lean_hybrid_locator_recovery"
    )
    proof = result.rag_result.retrieval_trace["ownership_proofs_by_parent_id"]["leaf"]
    assert proof["accepted"] is True
    assert proof["proof_kind"] == "locator_boundary"
    assert proof["inherited_from_parent_id"] == "heading"
    assert proof["document_id"] == leaf.document_id
    assert proof["ingestion_run_id"] == leaf.ingestion_run_id
    assert proof["scope"] == {"entity": entity}
    assert "other-boundary" not in result.rag_result.retrieval_trace["ownership_proofs_by_parent_id"]
    from app.services.lean_answer import finalize_lean_response
    from tests.test_lean_answer import draft, reviewer

    answer = await finalize_lean_response(draft(fact, fact), result, review_fn=reviewer(True))
    assert answer.answer == f"- {fact} [1]"


@pytest.mark.asyncio
async def test_shared_anchor_title_word_does_not_prove_document_ownership(monkeypatch):
    from app.services.locator_navigation import StructuralNavigationResult, StructuralNavigationStatus
    from app.utils.document_structure import LocatorResolution, LocatorResolutionStatus, StructuralAnchor

    query = "What does section 4 say about safety?"
    plan = replace(build_query_plan(query), resolved_documents=(
        _ready_document('factory', 'Compressor Guide.pdf'), _ready_document('museum', 'Collections Guide.pdf')))
    mention = plan.locator_plan.mentions[0]
    anchors = (
        StructuralAnchor(
            document_id="factory",
            document_name="Compressor Guide.pdf",
            ingestion_run_id="active",
            parent_id="factory-p4",
            chunk_index=4,
            raw_heading="Section 4",
            title="Safety controls",
            kind="section",
            ordinal="4",
            anchor_id="factory-a4",
        ),
        StructuralAnchor(
            document_id="museum",
            document_name="Collections Guide.pdf",
            ingestion_run_id="active",
            parent_id="museum-p4",
            chunk_index=4,
            raw_heading="Section 4",
            title="Safety storage",
            kind="section",
            ordinal="4",
            anchor_id="museum-a4",
        ),
    )
    locator = plan.locator_plan.with_resolutions((LocatorResolution(
        mention,
        LocatorResolutionStatus.AMBIGUOUS,
        candidates=anchors,
    ),))
    parent = RetrievedParentChunk(
        id="factory-p4",
        document_id="factory",
        document_name="Compressor Guide.pdf",
        ingestion_run_id="active",
        text="Section 4 Safety controls",
    )
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", AsyncMock(return_value=[parent]))
    navigation = AsyncMock(side_effect=[
        StructuralNavigationResult(StructuralNavigationStatus.AMBIGUOUS),
        StructuralNavigationResult(StructuralNavigationStatus.SUFFICIENT, parent_chunks=(parent,)),
    ])
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        locator_resolver_fn=AsyncMock(return_value=locator),
        locator_navigation_fn=navigation,
        embedding_service_factory=_embedding,
    )
    assert result.rag_result.decision == "lean_locator_ownership_unproven"
    assert result.rag_result.parent_chunks == []
    assert result.rag_result.retrieval_trace["postselection_parent_ids"] == []


@pytest.mark.asyncio
async def test_full_document_name_proves_ambiguous_locator_ownership(monkeypatch):
    from app.services.locator_navigation import StructuralNavigationResult, StructuralNavigationStatus
    from app.utils.document_structure import LocatorResolution, LocatorResolutionStatus, StructuralAnchor

    query = "In the Compressor Guide, explain section 4."
    plan = replace(build_query_plan(query), resolved_documents=(
        _ready_document('factory', 'Compressor Guide.pdf'), _ready_document('museum', 'Collections Guide.pdf')))
    mention = plan.locator_plan.mentions[0]
    anchors = (
        StructuralAnchor(
            document_id="factory",
            document_name="Compressor Guide.pdf",
            ingestion_run_id="active",
            parent_id="factory-p4",
            chunk_index=4,
            raw_heading="Section 4",
            kind="section",
            ordinal="4",
            anchor_id="factory-a4",
        ),
        StructuralAnchor(
            document_id="museum",
            document_name="Collections Guide.pdf",
            ingestion_run_id="active",
            parent_id="museum-p4",
            chunk_index=4,
            raw_heading="Section 4",
            kind="section",
            ordinal="4",
            anchor_id="museum-a4",
        ),
    )
    locator = plan.locator_plan.with_resolutions((LocatorResolution(
        mention,
        LocatorResolutionStatus.AMBIGUOUS,
        candidates=anchors,
    ),))
    parent = RetrievedParentChunk(
        id="factory-p4",
        document_id="factory",
        document_name="Compressor Guide.pdf",
        ingestion_run_id="active",
        text="Section 4 Calibration controls",
    )
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", AsyncMock(return_value=[parent]))
    navigation = AsyncMock(side_effect=[
        StructuralNavigationResult(StructuralNavigationStatus.AMBIGUOUS),
        StructuralNavigationResult(StructuralNavigationStatus.SUFFICIENT, parent_chunks=(parent,)),
    ])
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        locator_resolver_fn=AsyncMock(return_value=locator),
        locator_navigation_fn=navigation,
        embedding_service_factory=_embedding,
    )
    assert result.rag_result.decision == "lean_hybrid_locator_recovery"
    assert result.rag_result.parent_chunks == [parent]
    assert result.locator_plan.resolutions[0].selected == (anchors[0],)


@pytest.mark.asyncio
async def test_direct_structural_success_still_requires_document_ownership(monkeypatch):
    from app.services.locator_navigation import StructuralNavigationResult, StructuralNavigationStatus
    from app.utils.document_structure import LocatorResolution, LocatorResolutionStatus, StructuralAnchor

    query = "Explain section 8."
    plan = replace(build_query_plan(query), resolved_documents=(
        _ready_document('orchard', 'Orchard Irrigation Manual.pdf'),
        _ready_document('theatre', 'Stage Lighting Manual.pdf')))
    mention = plan.locator_plan.mentions[0]
    anchors = tuple(
        StructuralAnchor(
            document_id=document_id,
            document_name=document_name,
            ingestion_run_id="active",
            parent_id=f"{document_id}-p8",
            chunk_index=8,
            raw_heading="Section 8",
            kind="section",
            ordinal="8",
            anchor_id=f"{document_id}-a8",
        )
        for document_id, document_name in (
            ("orchard", "Orchard Irrigation Manual.pdf"),
            ("theatre", "Stage Lighting Manual.pdf"),
        )
    )
    locator = plan.locator_plan.with_resolutions((LocatorResolution(
        mention,
        LocatorResolutionStatus.AMBIGUOUS,
        candidates=anchors,
    ),))
    parent = RetrievedParentChunk(
        id="orchard-p8",
        document_id="orchard",
        document_name="Orchard Irrigation Manual.pdf",
        ingestion_run_id="active",
        text="Section 8 Seasonal shutdown",
    )
    navigation = AsyncMock(return_value=StructuralNavigationResult(
        StructuralNavigationStatus.SUFFICIENT,
        parent_chunks=(parent,),
    ))
    search = AsyncMock(side_effect=AssertionError("direct structural result must decide first"))
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", search)
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        locator_resolver_fn=AsyncMock(return_value=locator),
        locator_navigation_fn=navigation,
    )
    assert result.rag_result.decision == "lean_locator_ownership_unproven"
    assert result.rag_result.parent_chunks == []
    search.assert_not_awaited()


@pytest.mark.parametrize(
    ("document_id", "run_id", "anchor_id", "continuation_id", "sibling_id"),
    [
        ("greenhouse", "run-a", "greenhouse-4", "greenhouse-5", "greenhouse-6"),
        ("observatory", "run-b", "observatory-11", "observatory-12", "observatory-13"),
    ],
)
def test_locator_owned_parents_keep_only_anchor_boundary(
    document_id,
    run_id,
    anchor_id,
    continuation_id,
    sibling_id,
):
    from app.services.lean_retrieval import _locator_owned_parents

    anchor = SimpleNamespace(
        document_id=document_id,
        ingestion_run_id=run_id,
        parent_id=anchor_id,
        continuation_parent_ids=(continuation_id,),
    )
    locator = SimpleNamespace(resolutions=(SimpleNamespace(selected=(anchor,)),))
    parents = [
        RetrievedParentChunk(id=anchor_id, document_id=document_id, ingestion_run_id=run_id),
        RetrievedParentChunk(id=continuation_id, document_id=document_id, ingestion_run_id=run_id),
        RetrievedParentChunk(id=sibling_id, document_id=document_id, ingestion_run_id=run_id),
        RetrievedParentChunk(id=anchor_id, document_id=document_id, ingestion_run_id="stale"),
    ]
    assert [parent.id for parent in _locator_owned_parents(locator, parents)] == [
        anchor_id,
        continuation_id,
    ]


def test_document_ownership_uses_full_phrase_and_latin_boundaries():
    wrong_document = assess_evidence_ownership(
        scope={"document": "Mango Field Manual"},
        document_id="horticulture",
        document_name="Mangosteen Field Manual.pdf",
        query_text="In the Mango Field Manual, explain section 2.",
        resolved_document_ids=("horticulture",),
    )
    short_subject = assess_evidence_ownership(
        scope={"entity": "ARC"},
        document_id="museum",
        document_name="Collections Handbook.pdf",
        text_surfaces=("ARCHIVE handling procedure",),
        resolved_document_ids=("museum",),
    )
    assert not wrong_document.accepted
    assert not short_subject.accepted


def test_subject_ownership_normalizes_thai_ocr_spacing_without_altering_latin_tokens():
    decision = assess_evidence_ownership(
        scope={"entity": "ศูนย์วิจัยระบบน้ำ X7"},
        document_id="water-lab",
        document_name="Laboratory Register.pdf",
        text_surfaces=("ศูนย์ วิจัย ระบบ น้ำ X7 รายงานประจำปี",),
        resolved_document_ids=("water-lab",),
    )
    assert decision.accepted
    assert decision.subject_owned
    assert not decision.property_relation_assessed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("document_id", "document_name", "query", "slot_rows"),
    [
        (
            "observatory",
            "Observatory Operations Guide.pdf",
            "From the Observatory Operations Guide, give the startup code and closing authorization.",
            (
                ("startup", "startup code", "Opening page: startup code is NOVA-17."),
                ("authorization", "closing authorization", "Final page: closing authorization is the duty astronomer."),
            ),
        ),
        (
            "bakery",
            "Artisan Bakery Handbook.pdf",
            "From the Artisan Bakery Handbook, give the intake record and final approval.",
            (
                ("intake", "intake record", "Opening page: intake record uses batch card B-42."),
                ("approval", "final approval", "Final page: approval is signed by the shift baker."),
            ),
        ),
    ],
)
async def test_owned_document_retrieves_each_missing_slot_at_beginning_and_end(
    monkeypatch,
    document_id,
    document_name,
    query,
    slot_rows,
):
    slots = tuple(
        EvidenceSlot(
            slot_id=slot_id,
            subject=document_name,
            property=property_name,
            request_text=query,
            retrieval_query=property_name,
            requirement=SlotRequirement.REQUIRED,
            ordinal=ordinal,
        )
        for ordinal, (slot_id, property_name, _text) in enumerate(slot_rows, start=1)
    )
    specification = AnswerSpecification(
        AnswerShape.RECORD,
        requested_fields=tuple(
            RequestedField(slot.property, slot.property, required=True) for slot in slots
        ),
        scope={"document": document_name.removesuffix(".pdf")},
    )
    plan = replace(
        build_query_plan(query),
        answer_spec=specification,
        evidence_slot_plan=EvidenceSlotPlan(slots=slots),
        resolved_documents=(_ready_document(document_id, document_name),),
    )
    middle = RetrievedParentChunk(
        id=f"{document_id}-middle",
        document_id=document_id,
        document_name=document_name,
        ingestion_run_id="active",
        page_start=10,
        text="Middle pages provide general operating context.",
    )
    owned_pool = []
    for index, (slot_id, _property_name, text) in enumerate(slot_rows):
        target = RetrievedParentChunk(
            id=f"{document_id}-{slot_id}",
            document_id=document_id,
            document_name=document_name,
            ingestion_run_id="active",
            page_start=1 if index == 0 else 24,
            text=text,
        )
        owned_pool.append(target)
    owned_pool.append(RetrievedParentChunk(
        id=f"outside-{document_id}",
        document_id="outside",
        document_name="Outside Notes.pdf",
        ingestion_run_id="active",
        text="A similarly worded fact from another document.",
    ))
    search = AsyncMock(return_value=[middle])
    fetch = AsyncMock(return_value=owned_pool)
    local_rankings = [
        [SimpleNamespace(original_index=index + 1, score=0.95)]
        for index in range(len(slot_rows))
    ]
    global_rankings = [SimpleNamespace(original_index=0, score=0.99)]
    rerank = AsyncMock(side_effect=[*local_rankings, global_rankings])
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", search)
    monkeypatch.setattr("app.services.lean_retrieval.fetch_document_overview_chunks", fetch)
    monkeypatch.setattr(
        "app.services.lean_retrieval.get_reranker_service",
        lambda: SimpleNamespace(rerank=rerank),
    )
    monkeypatch.setattr(
        "app.services.lean_retrieval.get_settings",
        lambda: SimpleNamespace(vector_search_top_k=20, rag_lean_top_k=3, rag_lean_min_rerank_score=0),
    )
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        embedding_service_factory=_embedding,
    )
    selected_ids = {parent.id for parent in result.rag_result.parent_chunks}
    assert selected_ids == {
        f"{document_id}-middle",
        *(f"{document_id}-{slot_id}" for slot_id, _property, _text in slot_rows),
    }
    trace = result.rag_result.retrieval_trace
    assert trace["missing_required_slot_ids"] == []
    assert set(trace["per_slot_selected_parent_ids"]) == {row[0] for row in slot_rows}
    assert all(trace["per_slot_selected_parent_ids"][row[0]] for row in slot_rows)
    assert set(trace["ownership_proofs_by_parent_id"]) == selected_ids
    assert all(
        proof["accepted"]
        for proof in trace["ownership_proofs_by_parent_id"].values()
    )
    assert fetch.await_args.kwargs["document_ids"] == [document_id]
    assert fetch.await_args.kwargs["max_chunks"] == 48
    assert all(call.kwargs["top_k"] <= 3 for call in rerank.await_args_list[:-1])


@pytest.mark.asyncio
async def test_missing_signature_slot_stays_explicitly_uncovered(monkeypatch):
    document_name = "Community Theatre Procedures.pdf"
    query = "From Community Theatre Procedures, who signed the final page?"
    slot = EvidenceSlot(
        slot_id="signature",
        subject="Community Theatre Procedures",
        property="signer",
        request_text=query,
        retrieval_query="final page signer signature",
        requirement=SlotRequirement.REQUIRED,
        ordinal=1,
    )
    plan = replace(
        build_query_plan(query),
        answer_spec=AnswerSpecification(
            AnswerShape.SCALAR,
            requested_fields=(RequestedField("signer", "final page signer", required=True),),
            scope={"document": "Community Theatre Procedures"},
        ),
        evidence_slot_plan=EvidenceSlotPlan(slots=(slot,)),
        resolved_documents=(_ready_document("theatre", document_name),),
    )
    context = RetrievedParentChunk(
        id="theatre-context",
        document_id="theatre",
        document_name=document_name,
        ingestion_run_id="active",
        text="General rehearsal procedure.",
    )
    search = AsyncMock(return_value=[context])
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", search)
    monkeypatch.setattr(
        "app.services.lean_retrieval.fetch_document_overview_chunks",
        AsyncMock(return_value=[]),
    )
    _empty_reranker(monkeypatch)
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        embedding_service_factory=_embedding,
    )
    assert result.rag_result.retrieval_trace["missing_required_slot_ids"] == ["signature"]
    assert result.rag_result.retrieval_trace["per_slot_selected_parent_ids"] == {"signature": []}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("document_id", "document_name", "global_rankings", "expected_decision", "expected_ids"),
    [
        (
            "materials-lab",
            "Materials Laboratory Guide.pdf",
            (
                SimpleNamespace(original_index=0, score=0.82),
                SimpleNamespace(original_index=1, score=0.76),
            ),
            "lean_ranked_candidates",
            {"materials-lab-target"},
        ),
        (
            "civic-stage",
            "Civic Stage Procedures.pdf",
            (SimpleNamespace(original_index=0, score=0.82),),
            "lean_relevance_score_missing",
            set(),
        ),
        (
            "harbor-garden",
            "Harbor Garden Procedures.pdf",
            (SimpleNamespace(original_index=0, score=0.82),),
            "lean_relevance_score_missing",
            set(),
        ),
    ],
)
async def test_required_slot_reservation_obeys_enabled_global_relevance_floor(
    monkeypatch,
    document_id,
    document_name,
    global_rankings,
    expected_decision,
    expected_ids,
):
    query = f"From the {document_name.removesuffix('.pdf')}, give the final authorization."
    slot = EvidenceSlot(
        slot_id="authorization",
        subject=document_name,
        property="final authorization",
        request_text=query,
        retrieval_query="final authorization",
        requirement=SlotRequirement.REQUIRED,
        ordinal=1,
    )
    plan = replace(
        build_query_plan(query),
        answer_spec=AnswerSpecification(
            AnswerShape.SCALAR,
            requested_fields=(RequestedField(
                "final authorization",
                "final authorization",
                required=True,
            ),),
            scope={"document": document_name.removesuffix(".pdf")},
        ),
        evidence_slot_plan=EvidenceSlotPlan(slots=(slot,)),
        resolved_documents=(_ready_document(document_id, document_name),),
    )
    context = RetrievedParentChunk(
        id=f"{document_id}-context",
        document_id=document_id,
        document_name=document_name,
        ingestion_run_id="active",
        text="General introductory context.",
    )
    target = RetrievedParentChunk(
        id=f"{document_id}-target",
        document_id=document_id,
        document_name=document_name,
        ingestion_run_id="active",
        text="Final authorization is recorded by the closing officer.",
    )
    rerank = AsyncMock(side_effect=[
        [SimpleNamespace(original_index=1, score=0.91)],
        list(global_rankings),
    ])
    monkeypatch.setattr(
        "app.services.lean_retrieval.search_parent_chunks_hybrid",
        AsyncMock(return_value=[context]),
    )
    monkeypatch.setattr(
        "app.services.lean_retrieval.fetch_document_overview_chunks",
        AsyncMock(return_value=[target]),
    )
    monkeypatch.setattr(
        "app.services.lean_retrieval.get_reranker_service",
        lambda: SimpleNamespace(rerank=rerank),
    )
    monkeypatch.setattr(
        "app.services.lean_retrieval.get_settings",
        lambda: SimpleNamespace(vector_search_top_k=20, rag_lean_top_k=1, rag_lean_min_rerank_score=0.4),
    )
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        embedding_service_factory=_embedding,
    )
    assert result.rag_result.decision == expected_decision
    assert {parent.id for parent in result.rag_result.parent_chunks} == expected_ids
    assert rerank.await_args_list[-1].kwargs["top_k"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("document_id", "document_name", "section_names"),
    [
        (
            "marine",
            "Marine Survey Manual.pdf",
            ("Mission", "Equipment", "Sampling", "Navigation", "Safety", "Reporting"),
        ),
        (
            "archive",
            "City Archive Guide.pdf",
            ("Purpose", "Accession", "Cataloguing", "Storage", "Access", "Preservation"),
        ),
    ],
)
async def test_overview_fetches_bounded_section_and_page_coverage_after_document_proof(
    monkeypatch,
    document_id,
    document_name,
    section_names,
):
    query = f"Summarize the {document_name.removesuffix('.pdf')}."
    base_plan = build_query_plan(query)
    summary_classification = replace(base_plan.effective_classification, intent=QueryIntent.DOCUMENT_SUMMARY)
    plan = replace(
        base_plan,
        effective_classification=summary_classification,
        answer_spec=AnswerSpecification(
            AnswerShape.SUMMARY,
            operation="summarize",
            scope={"document": document_name.removesuffix(".pdf")},
        ),
        evidence_slot_plan=EvidenceSlotPlan(),
        resolved_documents=(_ready_document(document_id, document_name),),
    )
    heading_formats = (
        "# {name}",
        "2. {name}",
        "{name}",
        "### {name}",
        "V. {name}",
        "{name}",
    )
    coverage = [
        RetrievedParentChunk(
            id=f"{document_id}-s{index}",
            document_id=document_id,
            document_name=document_name,
            ingestion_run_id="active",
            chunk_index=index,
            page_start=index,
            page_end=index,
            text=f"{heading_formats[index - 1].format(name=section_name)}\nDetails for {section_name}.",
        )
        for index, section_name in enumerate(section_names, start=1)
    ]
    continuations = [
        replace(
            parent,
            id=f"{parent.id}-continued",
            chunk_index=parent.chunk_index + 100,
            text=f"{parent.text.splitlines()[0]}\nAdditional details for this section.",
        )
        for parent in coverage
    ]
    unrelated = RetrievedParentChunk(
        id="other-section",
        document_id="other",
        document_name="Other Guide.pdf",
        ingestion_run_id="active",
        page_start=1,
        text="## 1. Other\nUnrelated material.",
    )
    search = AsyncMock(return_value=[coverage[2], unrelated])
    fetch = AsyncMock(return_value=[
        item
        for pair in zip(coverage, continuations)
        for item in pair
    ] + [unrelated])
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", search)
    monkeypatch.setattr("app.services.lean_retrieval.fetch_document_overview_chunks", fetch)
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        embedding_service_factory=_embedding,
    )
    assert [parent.id for parent in result.rag_result.parent_chunks] == [
        f"{document_id}-s{index}" for index in range(1, 7)
    ]
    assert fetch.await_args.kwargs["document_ids"] == [document_id]
    trace = result.rag_result.retrieval_trace
    assert trace["preselection_parent_ids"] == [coverage[2].id, unrelated.id]
    assert trace["postselection_parent_ids"] == [parent.id for parent in coverage]
    assert set(trace["ownership_proofs_by_parent_id"]) == {
        parent.id for parent in result.rag_result.parent_chunks
    }
    assert all(
        proof["accepted"]
        for proof in trace["ownership_proofs_by_parent_id"].values()
    )
    assert replace(result.rag_result).retrieval_trace == trace


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target_id", "target_name", "other_id", "other_name"),
    [
        (
            "alpine-orchard",
            "Alpine Orchard Handbook.pdf",
            "coastal-foundry",
            "Coastal Foundry Handbook.pdf",
        ),
        (
            "river-museum",
            "River Museum Operations.pdf",
            "desert-clinic",
            "Desert Clinic Operations.pdf",
        ),
    ],
)
async def test_full_name_overview_excludes_other_authorized_document_from_initial_pool(
    monkeypatch,
    target_id,
    target_name,
    other_id,
    other_name,
):
    query = f"Summarize the {target_name.removesuffix('.pdf')}."
    base_plan = build_query_plan(query)
    plan = replace(
        base_plan,
        effective_classification=replace(
            base_plan.effective_classification,
            intent=QueryIntent.DOCUMENT_SUMMARY,
        ),
        answer_spec=AnswerSpecification(
            AnswerShape.SUMMARY,
            operation="summarize",
            scope={},
        ),
        evidence_slot_plan=EvidenceSlotPlan(),
        resolved_documents=(
            _ready_document(target_id, target_name),
            _ready_document(other_id, other_name),
        ),
    )
    wrong_first = RetrievedParentChunk(
        id=f"{other_id}-ranked-first",
        document_id=other_id,
        document_name=other_name,
        ingestion_run_id="active",
        page_start=1,
        text="# Unrelated overview\nThis belongs to the other authorized document.",
    )
    target_initial = RetrievedParentChunk(
        id=f"{target_id}-initial",
        document_id=target_id,
        document_name=target_name,
        ingestion_run_id="active",
        page_start=3,
        text="### Initial target section\nTarget context.",
    )
    coverage = [
        RetrievedParentChunk(
            id=f"{target_id}-section-{index}",
            document_id=target_id,
            document_name=target_name,
            ingestion_run_id="active",
            chunk_index=index,
            page_start=index,
            text=f"# Topic {index}\nTarget section {index}.",
        )
        for index in range(1, 7)
    ]
    search = AsyncMock(return_value=[wrong_first, target_initial])
    fetch = AsyncMock(return_value=coverage)
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", search)
    monkeypatch.setattr("app.services.lean_retrieval.fetch_document_overview_chunks", fetch)
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        embedding_service_factory=_embedding,
    )
    selected = result.rag_result.parent_chunks
    assert selected
    assert {parent.document_id for parent in selected} == {target_id}
    assert wrong_first.id not in result.rag_result.retrieval_trace["postselection_parent_ids"]
    assert result.rag_result.retrieval_trace["owned_document_ids"] == [target_id]
    assert fetch.await_args.kwargs["document_ids"] == [target_id]


@pytest.mark.asyncio
async def test_plan_lean_retrieval_preserves_duplicate_parent_locator_slices_through_hybrid_recovery(
    monkeypatch,
) -> None:
    """DUPLICATE_PARENT_LOCATOR_SLICE_DROP: hybrid locator recovery and continuation preserve both slices of one parent."""
    from app.services.locator_navigation import navigate_locator_plan
    from app.services.locator_resolver import resolve_locator_plan_against_parents
    from app.utils.document_structure import build_locator_plan

    query = "In harbor_rules.pdf, explain Article 8 and Article 9."
    doc = _ready_document("doc-harbor", "harbor_rules.pdf")
    p0 = RetrievedParentChunk(
        id="p-shared",
        document_id="doc-harbor",
        document_name="harbor_rules.pdf",
        ingestion_run_id="active",
        chunk_index=0,
        page_start=1,
        text=(
            "Article 8 Berth Lights\n"
            "All barges must keep starboard beacons lit.\n"
            "Article 9 Mooring Ropes\n"
            "Inspect hemp lines for wear and"
        ),
    )
    p1 = RetrievedParentChunk(
        id="p-next",
        document_id="doc-harbor",
        document_name="harbor_rules.pdf",
        ingestion_run_id="active",
        chunk_index=1,
        page_start=2,
        text="replace frayed coils before departure.\nArticle 10 Fuel Storage\nKeep valves shut.",
    )
    unresolved = build_locator_plan(query)
    resolved = resolve_locator_plan_against_parents(unresolved, [p0, p1])
    plan = replace(
        build_query_plan(query),
        answer_spec=AnswerSpecification(
            AnswerShape.RECORD,
            operation="extract",
            scope={"document": "harbor_rules.pdf"},
            requested_fields=(RequestedField("rules", "Article 8 and Article 9", True),),
        ),
        resolved_documents=(doc,),
        verified_document_ids=("doc-harbor",),
        locator_plan=unresolved,
    )

    monkeypatch.setattr(
        "app.services.lean_retrieval.search_parent_chunks_hybrid",
        AsyncMock(return_value=[p0, p1]),
    )
    async def resolver_sufficient(loc_plan, **_kwargs):
        return resolved

    # Exercise direct sufficient navigation first
    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        embedding_service_factory=_embedding,
        locator_resolver_fn=resolver_sufficient,
        locator_navigation_fn=lambda loc, **kw: navigate_locator_plan(
            loc,
            organization_id=kw["organization_id"],
            bot_id=kw["bot_id"],
            context_budget_chars=kw["context_budget_chars"],
        ),
    )
    chunks = result.rag_result.parent_chunks
    slice_ids = [c.structural_slice_id for c in chunks]
    assert len(slice_ids) == len(set(slice_ids))
    assert any("Berth Lights" in c.text for c in chunks)
    assert any("Mooring Ropes" in c.text for c in chunks)
    assert any("replace frayed coils" in c.text for c in chunks)
    proofs = result.rag_result.retrieval_trace["ownership_proofs_by_parent_id"]
    for c in chunks:
        assert c.structural_slice_id in proofs
        assert proofs[c.structural_slice_id]["accepted"] is True

    # Also exercise hybrid locator recovery -> _narrow_locator_by_ownership -> _include_boundary_continuations
    other_p0 = RetrievedParentChunk(
        id="p-other-shared",
        document_id="doc-other",
        document_name="other_rules.pdf",
        ingestion_run_id="active",
        chunk_index=0,
        page_start=1,
        text="Article 8 Other\nOther text.\nArticle 9 Other\nMore other text.",
    )
    ambiguous = resolve_locator_plan_against_parents(unresolved, [p0, p1, other_p0])
    async def resolver_ambiguous(loc_plan, **_kwargs):
        return ambiguous

    hybrid_plan = replace(
        plan,
        resolved_documents=(doc, _ready_document("doc-other", "other_rules.pdf")),
    )
    recovery_result = await plan_and_retrieve(
        user_query=query,
        query_plan=hybrid_plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        embedding_service_factory=_embedding,
        locator_resolver_fn=resolver_ambiguous,
        locator_navigation_fn=lambda loc, **kw: navigate_locator_plan(
            loc,
            organization_id=kw["organization_id"],
            bot_id=kw["bot_id"],
            context_budget_chars=kw["context_budget_chars"],
        ),
    )
    assert recovery_result.rag_result.decision == "lean_hybrid_locator_recovery"
    rec_chunks = recovery_result.rag_result.parent_chunks
    assert len(rec_chunks) == 3
    assert [c.id for c in rec_chunks] == ["p-shared", "p-shared", "p-next"]
    assert rec_chunks[0].structural_slice_id != rec_chunks[1].structural_slice_id
    assert any("Berth Lights" in c.text for c in rec_chunks)
    assert any("Mooring Ropes" in c.text for c in rec_chunks)


def test_select_with_required_slot_coverage_preserves_multiple_same_parent_slices() -> None:
    """SAME_PARENT_SLICE_COLLISION_IN_SLOT_SELECTOR: Harbor & Orchard multi-slice preservation."""
    from types import SimpleNamespace
    from app.services.lean_retrieval import _select_with_required_slot_coverage

    # Synthetic Example 1 (Harbor): len(required_slots) > 1 reservation search must not overwrite slice 1.
    harbor_s1 = RetrievedParentChunk(
        id="p-harbor-shared",
        document_id="doc-harbor",
        document_name="Harbor_Code.pdf",
        ingestion_run_id="run-1",
        chunk_index=2,
        text="Section 4 Berth Voltage\nMaximum shore power is 440 volts.",
        structural_slice_id="slice-harbor-s4",
        structural_scope_id="scope-harbor-s4",
        evidence_slot_ids=("slot-voltage",),
        reranker_score=0.92,
    )
    harbor_s2 = RetrievedParentChunk(
        id="p-harbor-shared",
        document_id="doc-harbor",
        document_name="Harbor_Code.pdf",
        ingestion_run_id="run-1",
        chunk_index=2,
        text="Section 5 Berth Inspection\nInspect mooring bollards every 30 days.",
        structural_slice_id="slice-harbor-s5",
        structural_scope_id="scope-harbor-s5",
        evidence_slot_ids=("slot-inspection",),
        reranker_score=0.89,
    )
    slots = (SimpleNamespace(slot_id="slot-voltage"), SimpleNamespace(slot_id="slot-inspection"))
    selected_multi = _select_with_required_slot_coverage(
        parents=[harbor_s1, harbor_s2],
        ranked=[harbor_s1, harbor_s2],
        required_slots=slots,
        limit=5,
        per_slot_candidates={"slot-voltage": ["p-harbor-shared"], "slot-inspection": ["p-harbor-shared"]},
        context_budget_chars=8000,
    )
    assert len(selected_multi) == 2
    assert {c.structural_slice_id for c in selected_multi} == {"slice-harbor-s4", "slice-harbor-s5"}
    assert any("440 volts" in c.text for c in selected_multi)
    assert any("30 days" in c.text for c in selected_multi)

    # Synthetic Example 2 (Orchard): len(required_slots) <= 1 branch must also keep both same-parent slices.
    orchard_s1 = RetrievedParentChunk(
        id="p-orchard-shared",
        document_id="doc-orchard",
        document_name="Orchard_Rules.pdf",
        ingestion_run_id="run-2",
        chunk_index=5,
        text="Clause 8 Frost Protocol\nActivate wind machines at 2 degrees Celsius.",
        structural_slice_id="slice-orchard-c8",
        structural_scope_id="scope-orchard-c8",
        evidence_slot_ids=("slot-frost",),
        reranker_score=0.95,
    )
    orchard_s2 = RetrievedParentChunk(
        id="p-orchard-shared",
        document_id="doc-orchard",
        document_name="Orchard_Rules.pdf",
        ingestion_run_id="run-2",
        chunk_index=5,
        text="Clause 9 Drainage Check\nClear perimeter culverts before autumn rains.",
        structural_slice_id="slice-orchard-c9",
        structural_scope_id="scope-orchard-c9",
        evidence_slot_ids=("slot-frost",),
        reranker_score=0.91,
    )
    selected_single = _select_with_required_slot_coverage(
        parents=[orchard_s1, orchard_s2],
        ranked=[orchard_s1, orchard_s2],
        required_slots=(SimpleNamespace(slot_id="slot-frost"),),
        limit=5,
        context_budget_chars=8000,
    )
    assert len(selected_single) == 2
    assert {c.structural_slice_id for c in selected_single} == {"slice-orchard-c8", "slice-orchard-c9"}
    assert any("wind machines" in c.text for c in selected_single)
    assert any("culverts" in c.text for c in selected_single)


def test_grounded_answer_structure_status_honors_slice_ownership_proof() -> None:
    """grounded_answer._proven_structure_failure must inspect per-slice proof before bare parent.id."""
    from types import SimpleNamespace
    from app.services.grounded_answer import _proven_structure_failure
    from app.services.locator_navigation import StructuralNavigationResult, StructuralNavigationStatus, StructuralReasonCode

    s1 = RetrievedParentChunk(
        id="p-beacon-shared",
        document_id="doc-beacon",
        document_name="Beacon_Spec.pdf",
        ingestion_run_id="run-b1",
        chunk_index=0,
        text="Section 1 Beacon Lamp\nOutput is 1200 lumens.",
        structural_slice_id="slice-beacon-s1",
    )
    s2 = RetrievedParentChunk(
        id="p-beacon-shared",
        document_id="doc-beacon",
        document_name="Beacon_Spec.pdf",
        ingestion_run_id="run-b1",
        chunk_index=0,
        text="Section 2 Beacon Battery\nRuntime is 72 hours.",
        structural_slice_id="slice-beacon-s2",
    )
    proof_s1 = {
        "accepted": True,
        "document_owned": True,
        "parent_id": "p-beacon-shared",
        "structural_slice_id": "slice-beacon-s1",
        "document_id": "doc-beacon",
        "ingestion_run_id": "run-b1",
        "scope": {},
    }
    proof_s2 = {**proof_s1, "structural_slice_id": "slice-beacon-s2"}
    planned = SimpleNamespace(
        structural_navigation=StructuralNavigationResult(
            status=StructuralNavigationStatus.SUFFICIENT,
            reason="all_locator_groups_sufficient",
            reason_code=StructuralReasonCode.STRUCTURE_FOUND,
        ),
        plan=SimpleNamespace(
            resolved_documents=(SimpleNamespace(id="doc-beacon", active_ingestion_run_id="run-b1"),),
            answer_spec=SimpleNamespace(scope={}),
        ),
        rag_result=SimpleNamespace(
            parent_chunks=[s1, s2],
            retrieval_trace={
                "ownership_proofs_by_parent_id": {
                    "slice-beacon-s1": proof_s1,
                    "slice-beacon-s2": proof_s2,
                    "p-beacon-shared": {"accepted": False, "document_owned": False},
                },
            },
        ),
    )
    msg = _proven_structure_failure(planned, require_document_identity=True)
    assert msg is not None
    assert msg[1] == StructuralReasonCode.GENERATION_VALIDATION_FAILED.value


@pytest.mark.parametrize(
    ("doc_id", "doc_name", "slot_id", "gold_texts"),
    [
        (
            "doc-harbor-single",
            "Harbor_Safety_Manual.pdf",
            "slot-harbor-valve",
            ("Harbor valve inspection pressure is 18 bar.", "Emergency valve bypass requires supervisor lock."),
        ),
        (
            "doc-orchard-single",
            "Orchard_Frost_Guide.pdf",
            "slot-orchard-drain",
            ("Orchard terrace culvert drain width is 40 cm.", "Inspect frost drain grate prior to autumn rain."),
        ),
    ],
)
def test_single_slot_selection_preserves_top_slot_focused_candidates_over_global_noise(
    doc_id: str, doc_name: str, slot_id: str, gold_texts: tuple[str, str],
) -> None:
    """Single-slot selection reserves top 2 slot-focused candidates (deprioritizing TOC & respecting budgets)."""
    from app.services.lean_retrieval import _select_with_required_slot_coverage

    noise = [
        RetrievedParentChunk(
            id=f"{doc_id}-n{i}",
            document_id=doc_id,
            document_name=doc_name,
            ingestion_run_id="active",
            chunk_index=i,
            text=f"General berth overview note {i}.",
            reranker_score=0.95 - i * 0.01,
        )
        for i in range(5)
    ]
    toc_slot = RetrievedParentChunk(
        id=f"{doc_id}-toc",
        document_id=doc_id,
        document_name=doc_name,
        ingestion_run_id="active",
        chunk_index=5,
        text="สารบัญ ..... 1\n1.1 ภาพรวม ..... 2\n1.2 ข้อกำหนด ..... 4\n1.3 ภาคผนวก ..... 9",
        evidence_slot_ids=(slot_id,),
        reranker_score=0.80,
    )
    gold_1 = RetrievedParentChunk(
        id=f"{doc_id}-g1",
        document_id=doc_id,
        document_name=doc_name,
        ingestion_run_id="active",
        chunk_index=6,
        text=gold_texts[0],
        evidence_slot_ids=(slot_id,),
        reranker_score=0.50,
    )
    gold_2 = RetrievedParentChunk(
        id=f"{doc_id}-g2",
        document_id=doc_id,
        document_name=doc_name,
        ingestion_run_id="active",
        chunk_index=7,
        text=gold_texts[1],
        evidence_slot_ids=(slot_id,),
        reranker_score=0.45,
    )
    ordered = [*noise, toc_slot, gold_1, gold_2]
    selected = _select_with_required_slot_coverage(
        parents=ordered,
        ranked=ordered,
        required_slots=(SimpleNamespace(slot_id=slot_id),),
        limit=5,
        per_slot_candidates={slot_id: [toc_slot.id, gold_1.id, gold_2.id]},
        context_budget_chars=4000,
        is_toc_query=False,
    )
    selected_ids = [chunk.id for chunk in selected]
    assert len(selected) == 5
    assert gold_1.id in selected_ids and gold_2.id in selected_ids
    assert toc_slot.id not in selected_ids[:2]

    # Context budget still prevents adding a 2nd huge candidate when tight.
    huge_gold_2 = replace(gold_2, text="X" * 300)
    budgeted = _select_with_required_slot_coverage(
        parents=[gold_1, huge_gold_2],
        ranked=[gold_1, huge_gold_2],
        required_slots=(SimpleNamespace(slot_id=slot_id),),
        limit=5,
        per_slot_candidates={slot_id: [gold_1.id, huge_gold_2.id]},
        context_budget_chars=len(gold_1.text) + 20,
    )
    assert [c.id for c in budgeted] == [gold_1.id]

    # fits_fn boundary remains strictly enforced (e.g. excluding unauthorized chunk).
    guarded = _select_with_required_slot_coverage(
        parents=[gold_1, gold_2],
        ranked=[gold_1, gold_2],
        required_slots=(SimpleNamespace(slot_id=slot_id),),
        limit=5,
        per_slot_candidates={slot_id: [gold_1.id, gold_2.id]},
        fits_fn=lambda cands: all(c.id != gold_2.id for c in cands),
    )
    assert [c.id for c in guarded] == [gold_1.id]


@pytest.mark.asyncio
async def test_boundary_continuations_include_same_table_split_and_block_different_table_id(monkeypatch) -> None:
    """Physical adjacent chunk continuing the same [Table row T1.r*] is included even if prose +1 was used, while different table T2 is excluded."""
    from app.services.lean_retrieval import _include_boundary_continuations

    anchor_prose = RetrievedParentChunk(
        id="c-prose",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=0,
        text="Vessel captains must",
    )
    prose_next = RetrievedParentChunk(
        id="c-prose-next",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=1,
        text="an accurate daily harbor berth pressure log.",
    )
    table_head = RetrievedParentChunk(
        id="c-t1-head",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=5,
        text="[Table header T1] | Pump | Max Pressure (bar) |\n[/Table header T1]\n[Table row T1.r1] | Pump A | 40 |\n[/Table row T1.r1]",
    )
    table_cont = RetrievedParentChunk(
        id="c-t1-next",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=6,
        text="[Table row T1.r2] | Pump B | 85 |\n[/Table row T1.r2]",
    )
    other_table_next = RetrievedParentChunk(
        id="c-t2-other",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=11,
        text="[Table row T2.r1] | Crane X | 450 |\n[/Table row T2.r1]",
    )
    table_anchor_diff = RetrievedParentChunk(
        id="c-t1-only",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=10,
        text="[Table header T1] | Pump | Max Pressure |\n[/Table header T1]\n[Table row T1.r1] | Pump A | 40 |\n[/Table row T1.r1]",
    )

    from app.services.answer_spec import AnswerShape, AnswerSpecification

    plan = replace(
        build_query_plan("What is Pump B max pressure in Harbor_Tables.pdf?"),
        answer_spec=AnswerSpecification(AnswerShape.SCALAR, scope={"document": "Harbor_Tables.pdf"}),
        resolved_documents=(_ready_document("doc-harbor", "Harbor_Tables.pdf"),),
        verified_document_ids=("doc-harbor",),
    )

    trace_match: dict = {}
    res_match = await _include_boundary_continuations(
        [anchor_prose, table_head],
        available=[anchor_prose, prose_next, table_head, table_cont],
        plan=plan,
        organization_id="org",
        bot_id="bot",
        supabase=None,
        context_budget_chars=8000,
        trace=trace_match,
    )
    assert [c.id for c in res_match] == ["c-prose", "c-prose-next", "c-t1-head", "c-t1-next"]
    assert any(d.get("reason") == "adjacent_table_continuation_included" and d.get("continuation_id") == "c-t1-next"
               for d in trace_match["boundary_continuations"])

    # Unrelated table ID T2 in chunk_index+1 must NOT be included as continuation of T1.
    trace_diff: dict = {}
    res_diff = await _include_boundary_continuations(
        [table_anchor_diff],
        available=[table_anchor_diff, other_table_next],
        plan=plan,
        organization_id="org",
        bot_id="bot",
        supabase=None,
        context_budget_chars=8000,
        trace=trace_diff,
    )
    assert [c.id for c in res_diff] == ["c-t1-only"]

    # Orphan table header attaches even when prose continuation already took the prose +1 slot.
    orphan_r2 = RetrievedParentChunk(
        id="c-t3-orphan",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=21,
        text="[Table row T3.r2] | Pump C | 60 |\n[/Table row T3.r2]",
    )
    orphan_header = RetrievedParentChunk(
        id="c-t3-hdr",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=20,
        text="[Table header T3] | Pump | Max Pressure |\n[/Table header T3]",
    )
    trace_hdr: dict = {}
    res_hdr = await _include_boundary_continuations(
        [anchor_prose, orphan_r2],
        available=[anchor_prose, prose_next, orphan_header, orphan_r2],
        plan=plan,
        organization_id="org",
        bot_id="bot",
        supabase=None,
        context_budget_chars=8000,
        trace=trace_hdr,
    )
    assert "c-t3-hdr" in [c.id for c in res_hdr]
    assert any(d.get("reason") == "preceding_table_header_included" for d in trace_hdr["boundary_continuations"])


@pytest.mark.asyncio
async def test_commit22_hybrid_anchor_preservation_and_single_slot_rank_order() -> None:
    """Missed top hybrid anchors stay in tail headroom while honoring score, budget, TOC, and single-slot rank order."""
    from app.services.lean_retrieval import _select_with_required_slot_coverage

    slot_a = EvidenceSlot(
        slot_id="slot-a",
        subject=None,
        property="limit",
        request_text="Maximum thermal shutdown limit",
        retrieval_query="Maximum thermal shutdown limit",
        requirement=SlotRequirement.REQUIRED,
        ordinal=1,
    )
    ranked = [
        RetrievedParentChunk(
            id=f"c-{i}",
            document_id="doc-harbor",
            document_name="Harbor_Tables.pdf",
            ingestion_run_id="run-1",
            chunk_index=i,
            text=f"Harbor technical paragraph {i}.",
            reranker_score=0.9 - i * 0.05,
        )
        for i in range(10)
    ]
    toc_chunk = RetrievedParentChunk(
        id="c-toc",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=90,
        text="สารบัญ\nบทที่ 1 .... 1\nบทที่ 2 .... 8\nบทที่ 3 .... 15",
        reranker_score=0.2,
    )
    unscored_anchor = RetrievedParentChunk(
        id="c-unscored",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=91,
        text="Unscored hybrid hit omitted by global reranker.",
        reranker_score=None,
    )

    # Rescues missed rank #8 and #9 into slots 6-7 when limit=7 (reserve=2) without displacing #0..#4.
    trace_rescue: dict = {}
    selected = _select_with_required_slot_coverage(
        parents=[*ranked, toc_chunk, unscored_anchor],
        ranked=ranked,
        required_slots=(),
        limit=7,
        preselection_anchors=[ranked[8], ranked[9], toc_chunk],
        trace=trace_rescue,
    )
    assert [c.id for c in selected] == ["c-0", "c-1", "c-2", "c-3", "c-4", "c-8", "c-9"]
    assert trace_rescue["hybrid_anchor_preserved_ids"] == ["c-8", "c-9"]

    # Already-covered anchors do not waste tail slots or emit rescue telemetry.
    trace_redundant: dict = {}
    selected_redundant = _select_with_required_slot_coverage(
        parents=ranked,
        ranked=ranked,
        required_slots=(),
        limit=7,
        preselection_anchors=[ranked[0], ranked[1]],
        trace=trace_redundant,
    )
    assert [c.id for c in selected_redundant] == [f"c-{i}" for i in range(7)]
    assert "hybrid_anchor_preserved_ids" not in trace_redundant

    # require_scored=True refuses unscored anchor outside `ranked`; TOC anchor skipped; oversized anchor skipped.
    giant_anchor = RetrievedParentChunk(
        id="c-giant",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=9,
        text="Giant anchor " + ("x" * 600),
        reranker_score=0.1,
    )
    trace_guarded: dict = {}
    guarded = _select_with_required_slot_coverage(
        parents=[*ranked[:9], unscored_anchor, toc_chunk, giant_anchor],
        ranked=[*ranked[:9], toc_chunk, giant_anchor],
        required_slots=(),
        limit=7,
        context_budget_chars=300,
        require_scored=True,
        preselection_anchors=[toc_chunk, unscored_anchor, giant_anchor],
        trace=trace_guarded,
    )
    assert "c-unscored" not in [c.id for c in guarded]
    assert "c-toc" not in [c.id for c in guarded]
    assert "c-giant" not in [c.id for c in guarded]
    assert "hybrid_anchor_preserved_ids" not in trace_guarded

    # Single required slot keeps explicit per_slot_candidates ranking over noisy global rank order.
    selected_single = _select_with_required_slot_coverage(
        parents=ranked,
        ranked=ranked,
        required_slots=(slot_a,),
        limit=5,
        per_slot_candidates={"slot-a": ["c-7", "c-6"]},
    )
    assert [c.id for c in selected_single[:2]] == ["c-7", "c-6"]


@pytest.mark.asyncio
async def test_commit22_shortlist_cross_lingual_fallback_and_lexical_identifier_preservation(monkeypatch) -> None:
    """Cross-lingual shortlist keeps hybrid/initial chunks ahead of 0-hit lexical noise and preserves standalone IDs."""
    from app.services import lean_retrieval as retrieval
    from app.utils.text_normalization import extract_normalized_identifiers

    query = "Under IEC 62133-2 what cell overcharge test voltage is required?"
    slot = EvidenceSlot(
        slot_id="slot-overcharge",
        subject=None,
        property="test_voltage",
        request_text="ข้อกำหนดแรงดันทดสอบการชาร์จเกิน IEC 62133-2",
        retrieval_query="ข้อกำหนดแรงดันทดสอบการชาร์จเกิน",
        requirement=SlotRequirement.REQUIRED,
        ordinal=1,
    )
    plan = replace(
        build_query_plan(query),
        standalone_query=query,
        answer_spec=AnswerSpecification(
            AnswerShape.RECORD,
            requested_fields=(RequestedField("test_voltage", "Required overcharge test voltage", True),),
            scope={"document": "Harbor_Tables.pdf"},
        ),
        evidence_slot_plan=EvidenceSlotPlan(slots=(slot,)),
        resolved_documents=(_ready_document("doc-harbor", "Harbor_Tables.pdf"),),
        verified_document_ids=("doc-harbor",),
    )

    initial_parents = [
        RetrievedParentChunk(
            id=f"init-{i}",
            document_id="doc-harbor",
            document_name="Harbor_Tables.pdf",
            ingestion_run_id="active",
            chunk_index=i,
            text=f"ข้อมูลทั่วไปของเอกสารชุดที่ {i} ไม่มีคำตรงข้ามภาษา",
        )
        for i in range(6)
    ]
    slot_hybrid_chunks = [
        RetrievedParentChunk(
            id=f"slot-hyb-{i}",
            document_id="doc-harbor",
            document_name="Harbor_Tables.pdf",
            ingestion_run_id="active",
            chunk_index=20 + i,
            text=(
                "ตามข้อกำหนด 4.25 V สำหรับเซลล์ลิเธียมไอออน"
                if i == 7
                else f"เนื้อหาทางเทคนิคภาษาไทยส่วนย่อยที่ {i}"
            ),
        )
        for i in range(10)
    ]
    noise_pool = [
        RetrievedParentChunk(
            id=f"noise-{i}",
            document_id="doc-harbor",
            document_name="Harbor_Tables.pdf",
            ingestion_run_id="active",
            chunk_index=50 + i,
            text=f"ภาคผนวกตารางตรวจเช็กงานทาสี {i}",
        )
        for i in range(12)
    ]

    hybrid_queries: list[str] = []

    async def fake_hybrid(*, query_text, **kwargs):
        hybrid_queries.append(query_text)
        if len(hybrid_queries) == 1:
            return initial_parents
        return slot_hybrid_chunks

    monkeypatch.setattr(retrieval, "search_parent_chunks_hybrid", AsyncMock(side_effect=fake_hybrid))
    monkeypatch.setattr(
        retrieval,
        "fetch_document_overview_chunks",
        AsyncMock(return_value=[*initial_parents, *noise_pool, *slot_hybrid_chunks]),
    )

    reranked_batches: list[list[str]] = []

    async def fake_rerank(*, query, passages, top_k, score_threshold=0.0):
        reranked_batches.append(list(passages))
        scored = [
            SimpleNamespace(
                original_index=i,
                score=0.96 if "4.25 V" in text else 0.25,
            )
            for i, text in enumerate(passages)
        ]
        scored.sort(key=lambda item: -item.score)
        return scored[:top_k]

    monkeypatch.setattr(retrieval, "get_reranker_service", lambda: SimpleNamespace(rerank=fake_rerank))
    monkeypatch.setattr(
        retrieval,
        "get_settings",
        lambda: SimpleNamespace(vector_search_top_k=24, rag_lean_top_k=6, rag_lean_min_rerank_score=0.0),
    )

    rewritten_no_id = TransformedQuery(
        original_query=query,
        canonical_query="cell overcharge test voltage requirement",
        lexical_query="cell overcharge test voltage",
        keywords=["overcharge", "voltage"],
        used_llm=True,
        transform_reason="synthetic",
    )

    res = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        supabase=object(),
        answer_path="lean",
        transform_fn=AsyncMock(return_value=rewritten_no_id),
        embedding_service_factory=lambda: SimpleNamespace(
            embed_query=AsyncMock(return_value=[0.1, 0.2]),
            embed_texts=AsyncMock(return_value=[[0.1, 0.2]]),
        ),
    )

    expected_ids = extract_normalized_identifiers(query)
    assert expected_ids
    for ident in expected_ids:
        assert ident in hybrid_queries[0]
    assert len(reranked_batches) >= 1
    assert len(reranked_batches[0]) == 12
    # Slot hybrid rank #7 ("4.25 V") must survive shortlist ahead of 0-hit noise pool!
    assert any("4.25 V" in p for p in reranked_batches[0])
    assert any("4.25 V" in c.text for c in res.rag_result.parent_chunks)


@pytest.mark.asyncio
async def test_commit22_consecutive_enumeration_forward_and_mid_list_backward_continuations() -> None:
    """Consecutive-enumeration forward pass (+1) runs separately from prose backward pass, and mid-list starts pull stem."""
    from app.services.lean_retrieval import _include_boundary_continuations

    plan = replace(
        build_query_plan("Summarize statutory duties in Harbor_Tables.pdf"),
        resolved_documents=(_ready_document("doc-harbor", "Harbor_Tables.pdf"),),
        verified_document_ids=("doc-harbor",),
    )

    c_stem = RetrievedParentChunk(
        id="c-stem",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=9,
        text="ผู้ดำเนินการต้องปฏิบัติตามเงื่อนไขดังต่อไปนี้:\n(๑) บันทึกเวลาเข้า\n(๒) ตรวจสอบอุปกรณ์",
    )
    c_enum_a = RetrievedParentChunk(
        id="c-enum-3",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=10,
        text="(๑) แจ้งเจ้าหน้าที่ล่วงหน้า\n(๒) ตรวจวัดแรงดัน\n(๓) บันทึกค่าตรวจสอบประจำวัน",
    )
    c_enum_b = RetrievedParentChunk(
        id="c-enum-4",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=11,
        text="(๔) จัดเก็บรายงานไว้อย่างน้อยห้าปี",
    )
    c_prose_prev = RetrievedParentChunk(
        id="c-prose-prev",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=20,
        text="Operators must retain emergency logs",
    )
    c_prose_next = RetrievedParentChunk(
        id="c-prose-next",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=21,
        text="and submit incident notices within 24 hours.",
    )
    c_mid_list = RetrievedParentChunk(
        id="c-mid-5",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=10,
        text="(๕) ข้อกำหนดเพิ่มเติมสำหรับการขนถ่าย",
    )
    c_first_item = RetrievedParentChunk(
        id="c-first-1",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=30,
        text="(๑) ข้อกำหนดเริ่มต้นของรายการใหม่",
    )
    c_prev_of_first = RetrievedParentChunk(
        id="c-prev-first",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=29,
        text="Unrelated prior paragraph before new list.",
    )
    c_gap_5 = RetrievedParentChunk(
        id="c-gap-5",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=11,
        text="(๕) Non-consecutive item jumping from (3) to (5).",
    )
    c_alpha_a = RetrievedParentChunk(
        id="c-alpha-b",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=40,
        text="(a) Hold valve shut.\n(b) Verify pressure gauge.",
    )
    c_alpha_next = RetrievedParentChunk(
        id="c-alpha-c",
        document_id="doc-harbor",
        document_name="Harbor_Tables.pdf",
        ingestion_run_id="run-1",
        chunk_index=41,
        text="(c) Log completion time.",
    )

    # Forward Thai consecutive enumeration (3)->(4) runs independently alongside prose backward pass.
    trace_both: dict = {}
    res_both = await _include_boundary_continuations(
        [c_enum_a, c_prose_next],
        available=[c_enum_a, c_enum_b, c_prose_prev, c_prose_next],
        plan=plan,
        organization_id="org",
        bot_id="bot",
        supabase=None,
        context_budget_chars=8000,
        trace=trace_both,
    )
    assert [c.id for c in res_both] == ["c-enum-3", "c-enum-4", "c-prose-prev", "c-prose-next"]
    reasons = [d.get("reason") for d in trace_both["boundary_continuations"]]
    assert "consecutive_enumeration_continuation_included" in reasons
    assert "preceding_continuation_included" in reasons

    # Latin (b)->(c) succeeds, while non-consecutive (3)->(5) is blocked.
    trace_alpha: dict = {}
    res_alpha = await _include_boundary_continuations(
        [c_alpha_a],
        available=[c_alpha_a, c_alpha_next],
        plan=plan,
        organization_id="org",
        bot_id="bot",
        supabase=None,
        context_budget_chars=8000,
        trace=trace_alpha,
    )
    assert [c.id for c in res_alpha] == ["c-alpha-b", "c-alpha-c"]

    trace_gap: dict = {}
    res_gap = await _include_boundary_continuations(
        [c_enum_a],
        available=[c_enum_a, c_gap_5],
        plan=plan,
        organization_id="org",
        bot_id="bot",
        supabase=None,
        context_budget_chars=8000,
        trace=trace_gap,
    )
    assert [c.id for c in res_gap] == ["c-enum-3"]

    # Mid-enumeration start (5) triggers backward fetch; (1) does not.
    res_mid = await _include_boundary_continuations(
        [c_mid_list],
        available=[c_stem, c_mid_list],
        plan=plan,
        organization_id="org",
        bot_id="bot",
        supabase=None,
        context_budget_chars=8000,
        trace={},
    )
    assert [c.id for c in res_mid] == ["c-stem", "c-mid-5"]

    res_first = await _include_boundary_continuations(
        [c_first_item],
        available=[c_prev_of_first, c_first_item],
        plan=plan,
        organization_id="org",
        bot_id="bot",
        supabase=None,
        context_budget_chars=8000,
        trace={},
    )
    assert [c.id for c in res_first] == ["c-first-1"]


