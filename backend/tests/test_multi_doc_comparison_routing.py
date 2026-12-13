"""Synthetic regression tests for multi-document comparison planning, slot compilation, and retrieval.

Failure classes covered:
1. COMPARISON_MULTI_DOC_FALSE_CLARIFICATION: naming >=2 distinct authorized
   documents in a comparison must keep intent='comparison' instead of clarifying
   with multiple_documents, while preserving clarify on genuine single-title ambiguity.
2. COMPARISON_PARTIAL_IDENTITY_SINGLE_DOC_LOCKOUT: a partial lexical match on one
   operand of a cross-document comparison must not lock retrieval out of the
   second compared document, while single-container comparisons remain locked.
3. COMPARISON_SLOT_TOPIC_OMISSION: comparison slots preserve scope.subject and
   topic qualifiers in retrieval queries without duplicating substrings.
4. COMPARISON_MULTI_DOC_RETRIEVAL_COVERAGE: multi-doc comparisons acquire balanced
   evidence per operand across compared documents when primary hits skew to one file.
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

import app.core.config as app_config
from app.services import lean_answer as lean
from app.services import lean_retrieval as lr
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField, SemanticConstraint
from app.services.evidence_slots import build_semantic_evidence_slot_plan
from app.services.query_orchestrator import build_semantic_query_plan, plan_and_retrieve
from app.services.semantic_query_planner import (
    AuthorizedDocument,
    PlannedConstraint,
    PlannedField,
    SemanticDecision,
)
from app.services.title_identity import SourceTitleIdentity
from app.services.vector_search import RetrievedParentChunk
from app.utils.query_intent import QueryIntent, classify_query


def _doc(
    doc_id: str,
    name: str,
    *titles: str,
    run_id: str = "run-1",
) -> AuthorizedDocument:
    identities = tuple(
        SourceTitleIdentity(
            title=title,
            identity_kind="first_page_heading",
            page_number=1,
            candidate_order=idx,
            source_block_ids=(f"b{idx}",),
            extractor_version="source-title-v2",
            ingestion_run_id=run_id,
        )
        for idx, title in enumerate(titles)
    )
    return AuthorizedDocument(
        id=doc_id,
        name=name,
        status="ready",
        active_ingestion_run_id=run_id,
        title_identities=identities,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "planned_intent", "clarify_reason", "terms"),
    [
        (
            "Compare cooling rules between HarborGrid Charter (harborgrid-charter.pdf) "
            "and Botanical Safety Code (botanical-safety-code.pdf).",
            "clarify",
            "multiple_documents",
            (),
        ),
        (
            "เปรียบเทียบมาตรการความปลอดภัยระหว่าง กฎท่าเรือเหนือ (north-harbor-rules.pdf) "
            "กับ คู่มือเรือนกระจก (greenhouse-guide.pdf) ว่ามีจุดคล้ายหรือต่างกันอย่างไร",
            "comparison",
            None,
            ("กฎท่าเรือเหนือ", "คู่มือเรือนกระจก"),
        ),
    ],
)
async def test_multi_doc_comparison_keeps_both_documents_without_clarifying(
    query: str,
    planned_intent: str,
    clarify_reason: str | None,
    terms: tuple[str, ...],
) -> None:
    docs = (
        _doc("doc-harbor", "harborgrid-charter.pdf" if "harborgrid" in query else "north-harbor-rules.pdf", "HarborGrid Charter", "กฎท่าเรือเหนือ"),
        _doc("doc-garden", "botanical-safety-code.pdf" if "botanical" in query else "greenhouse-guide.pdf", "Botanical Safety Code", "คู่มือเรือนกระจก"),
        _doc("doc-extra", "unrelated-appendix.pdf", "Unrelated Appendix"),
    )

    async def planner(**_kwargs):
        return SemanticDecision(
            intent=planned_intent,
            clarification_reason=clarify_reason,
            operation="compare",
            answer_shape="comparison",
            cardinality="many",
            evidence_domains=("document_content",),
            standalone_query=query,
            retrieval_query=query,
            subject="safety rules",
            scope={"subject": "safety rules"},
            requested_fields=(
                PlannedField("similarities", "similarities"),
                PlannedField("differences", "differences"),
            ),
            comparison_terms=terms,
            confidence=0.95,
        )

    plan = await build_semantic_query_plan(
        query,
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=docs,
        semantic_plan_fn=planner,
    )

    assert plan.clarification_reason is None
    assert plan.direct_answer is None
    assert plan.effective_intent is QueryIntent.COMPARISON
    assert {doc.id for doc in plan.resolved_documents} == {"doc-harbor", "doc-garden"}
    assert plan.comparison_terms is not None and len(plan.comparison_terms) == 2


@pytest.mark.asyncio
async def test_comparison_with_ambiguous_shared_title_still_clarifies() -> None:
    docs = (
        _doc("doc-q1", "orchard-q1-2031.pdf", "Orchard Operations Review", run_id="run-1"),
        _doc("doc-q2", "orchard-q2-2031.pdf", "Orchard Operations Review", run_id="run-2"),
    )
    query = "Compare Plan A and Plan B in Orchard Operations Review."

    async def planner(**_kwargs):
        return SemanticDecision(
            intent="comparison",
            operation="compare",
            answer_shape="comparison",
            cardinality="many",
            evidence_domains=("document_content",),
            standalone_query=query,
            retrieval_query=query,
            requested_fields=(PlannedField("differences", "differences"),),
            comparison_terms=("Plan A", "Plan B"),
            document_reference_kind="named",
            document_reference_text="Orchard Operations Review",
            scope={"document": "Orchard Operations Review"},
            confidence=0.9,
        )

    plan = await build_semantic_query_plan(
        query,
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=docs,
        semantic_plan_fn=planner,
    )

    assert plan.clarification_reason == "multiple_documents"
    assert plan.direct_answer is not None and "Which document do you mean?" in plan.direct_answer


@pytest.mark.asyncio
async def test_partial_lexical_comparison_operand_match_does_not_lock_out_second_document() -> None:
    doc_a = _doc("doc-harbor", "maritime-hg-charter.pdf", "HarborGrid Standard Charter")
    doc_b = _doc("doc-garden", "greenhouse-notice-th.pdf", "ประกาศมาตรการความปลอดภัยในพื้นที่เพาะพันธุ์")
    query = "เปรียบเทียบทั้งสองฉบับระหว่าง HarborGrid กับ ประกาศความปลอดภัยเรือนกระจก ว่ามีจุดคล้ายหรือต่างกันบ้าง"

    async def planner(**_kwargs):
        return SemanticDecision(
            intent="comparison",
            operation="compare",
            answer_shape="comparison",
            cardinality="many",
            evidence_domains=("document_content",),
            standalone_query=query,
            retrieval_query=query,
            subject="มาตรการความปลอดภัย",
            scope={"subject": "มาตรการความปลอดภัย"},
            relations=(
                PlannedConstraint(
                    kind="comparison",
                    key="document",
                    value="maritime-hg-charter.pdf vs greenhouse-notice-th.pdf",
                    description="compare HarborGrid and greenhouse notice",
                ),
            ),
            requested_fields=(
                PlannedField("similarities", "จุดที่คล้ายกัน"),
                PlannedField("differences", "จุดที่ต่างกัน"),
            ),
            comparison_terms=("HarborGrid", "ประกาศความปลอดภัยเรือนกระจก"),
            confidence=0.95,
        )

    plan = await build_semantic_query_plan(
        query,
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(doc_a, doc_b),
        semantic_plan_fn=planner,
    )

    assert plan.clarification_reason is None
    assert plan.effective_intent is QueryIntent.COMPARISON
    assert {d.id for d in plan.resolved_documents} == {"doc-harbor", "doc-garden"}
    assert plan.verified_document_ids == ()


@pytest.mark.asyncio
async def test_single_container_comparison_still_locks_to_container_document() -> None:
    doc_a = _doc("doc-harbor", "harborgrid-manual.pdf", "HarborGrid Operations Manual")
    doc_b = _doc("doc-other", "greenhouse-manual.pdf", "Botanical Greenhouse Manual")
    query = "Compare Pump A and Pump B in harborgrid-manual.pdf."

    async def planner(**_kwargs):
        return SemanticDecision(
            intent="comparison",
            operation="compare",
            answer_shape="comparison",
            cardinality="many",
            evidence_domains=("document_content",),
            standalone_query=query,
            retrieval_query=query,
            document_reference_kind="named",
            document_reference_text="harborgrid-manual.pdf",
            scope={"document": "harborgrid-manual.pdf"},
            requested_fields=(PlannedField("differences", "differences"),),
            comparison_terms=("Pump A", "Pump B"),
            confidence=0.95,
        )

    plan = await build_semantic_query_plan(
        query,
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(doc_a, doc_b),
        semantic_plan_fn=planner,
    )

    assert tuple(d.id for d in plan.resolved_documents) == ("doc-harbor",)
    assert plan.verified_document_ids == ("doc-harbor",)


def test_comparison_slots_include_subject_and_topic_constraints_without_duplication() -> None:
    query = "Compare HarborGrid and Greenhouse Code regarding thermal limits."
    classification = replace(classify_query(query), intent=QueryIntent.COMPARISON, comparison_terms=("HarborGrid", "Greenhouse Code"))
    spec_with_topic = AnswerSpecification(
        answer_shape=AnswerShape.COMPARISON,
        operation="compare",
        cardinality="many",
        scope={"subject": "thermal limits"},
        qualifiers=(SemanticConstraint(kind="topic", key="focus", value="maximum thermal limits", description="max"),),
        requested_fields=(
            SimpleNamespace(key="similarities", description="similarities", required=True),
            SimpleNamespace(key="differences", description="differences", required=True),
        ),
    )
    plan = build_semantic_evidence_slot_plan(
        request_text=query,
        retrieval_query=query,
        answer_spec=spec_with_topic,
        classification=classification,
        locator_plan=SimpleNamespace(mentions=()),
    )
    assert len(plan.slots) == 4
    for slot in plan.slots:
        assert "maximum thermal limits" in slot.retrieval_query
        assert slot.retrieval_query.count("thermal limits") == 1

    plain_spec = AnswerSpecification(
        answer_shape=AnswerShape.COMPARISON,
        operation="compare",
        cardinality="many",
        requested_fields=(SimpleNamespace(key="differences", description="differences", required=True),),
    )
    plain_plan = build_semantic_evidence_slot_plan(
        request_text=query,
        retrieval_query=query,
        answer_spec=plain_spec,
        classification=classification,
        locator_plan=SimpleNamespace(mentions=()),
    )
    assert [s.retrieval_query for s in plain_plan.slots] == [
        f"{op.retrieval_query} differences"
        for op in classification.comparison_plan.operands
    ]


@pytest.mark.asyncio
async def test_multi_doc_comparison_retrieval_fetches_and_balances_both_compared_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc_a = _doc("doc-a", "harborgrid-charter.pdf", "HarborGrid Charter")
    doc_b = _doc("doc-b", "greenhouse-safety.pdf", "ประกาศความปลอดภัยเรือนกระจก")
    query = "เปรียบเทียบมาตรการควบคุมอุณหภูมิระหว่าง HarborGrid Charter กับ ประกาศเรือนกระจก"

    async def planner(**_kwargs):
        return SemanticDecision(
            intent="comparison",
            operation="compare",
            answer_shape="comparison",
            cardinality="many",
            evidence_domains=("document_content",),
            standalone_query=query,
            retrieval_query=query,
            subject="มาตรการควบคุมอุณหภูมิ",
            scope={"subject": "มาตรการควบคุมอุณหภูมิ"},
            relations=(
                PlannedConstraint(
                    kind="comparison",
                    key="document",
                    value="harborgrid-charter.pdf vs greenhouse-safety.pdf",
                    description="compare HarborGrid and greenhouse safety",
                ),
            ),
            requested_fields=(
                PlannedField("similarities", "จุดที่คล้ายกัน"),
                PlannedField("differences", "จุดที่ต่างกัน"),
            ),
            comparison_terms=("HarborGrid Charter", "ประกาศเรือนกระจก"),
            confidence=0.95,
        )

    plan = await build_semantic_query_plan(
        query,
        organization_id="org-1",
        bot_id="bot-1",
        authorized_documents=(doc_a, doc_b),
        semantic_plan_fn=planner,
    )
    assert {d.id for d in plan.resolved_documents} == {"doc-a", "doc-b"}

    chunk_a = RetrievedParentChunk(
        id="pa1",
        document_id="doc-a",
        document_name="harborgrid-charter.pdf",
        chunk_index=0,
        text="HarborGrid Charter requires cooling valves below 4 C.",
        ingestion_run_id="run-1",
        best_hybrid_score=0.92,
    )
    chunk_b = RetrievedParentChunk(
        id="pb1",
        document_id="doc-b",
        document_name="greenhouse-safety.pdf",
        chunk_index=0,
        text="ประกาศความปลอดภัยเรือนกระจกกำหนดการควบคุมอุณหภูมิไม่เกิน 18 องศา",
        ingestion_run_id="run-1",
        best_hybrid_score=0.89,
    )

    hybrid_calls: list[dict] = []

    async def fake_hybrid(**kwargs):
        hybrid_calls.append(kwargs)
        q_text = kwargs.get("query_text", "")
        doc_ids = tuple(kwargs.get("document_ids") or ())
        if doc_ids == ("doc-a",):
            return [chunk_a]
        if "ประกาศเรือนกระจก" in q_text:
            return [chunk_b]
        # Primary search skewed completely toward doc-a
        return [chunk_a]

    async def fake_rerank(query: str, passages: list[str], top_k: int = 5, score_threshold: float = 0.0):
        return [SimpleNamespace(original_index=idx, score=0.9 - idx * 0.05) for idx in range(len(passages))][:top_k]

    monkeypatch.setattr(lr, "get_settings", lambda: SimpleNamespace(
        vector_search_top_k=20, rag_lean_top_k=9, rag_lean_min_rerank_score=0.0, rag_lean_lite_mode=True,
    ), raising=False)
    monkeypatch.setattr(lr, "search_parent_chunks_hybrid", fake_hybrid)
    monkeypatch.setattr(lr, "get_reranker_service", lambda: SimpleNamespace(rerank=fake_rerank))

    embedder = SimpleNamespace(
        embed_query=AsyncMock(return_value=[0.1, 0.2]),
        embed_texts=AsyncMock(return_value=[[0.1, 0.2], [0.2, 0.3]]),
    )
    planned = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org-1",
        bot_id="bot-1",
        supabase=object(),
        answer_path="lean",
        embedding_service_factory=lambda: embedder,
    )

    selected_doc_ids = {p.document_id for p in planned.rag_result.parent_chunks}
    assert selected_doc_ids == {"doc-a", "doc-b"}
    trace = planned.rag_result.retrieval_trace
    assert trace["multi_doc_comparison_operands"] == ["HarborGrid Charter", "ประกาศเรือนกระจก"]
    assert all(trace["per_slot_candidate_ids"].get(slot.slot_id) for slot in plan.evidence_slot_plan.required_slots)
    assert any(c.get("document_ids") == ("doc-a", "doc-b") and "ประกาศเรือนกระจก" in c.get("query_text", "") for c in hybrid_calls)


@pytest.mark.asyncio
async def test_lite_mode_comparison_partial_field_delivery_and_strict_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LEAN_LITE_STRICT_PARTIAL_FIELD_EARLY_REJECT: deliver partial supported comparison fields in lite mode only."""
    from tests.test_lean_answer import planned as _planned
    from tests.test_lean_unit_citations import unit_draft

    source = "HarborGrid Charter and Greenhouse Code both require daily valve checks at 08:00."
    query = "Compare HarborGrid Charter and Greenhouse Code inspection rules."
    spec = AnswerSpecification(
        AnswerShape.COMPARISON,
        operation="compare",
        cardinality="many",
        allow_partial=False,
        requested_fields=(
            RequestedField("similarities", "similarities between charters", required=True),
            RequestedField("differences", "differences between charters", required=True),
        ),
    )
    base_planned = _planned(source, query=query)
    p = replace(
        base_planned,
        plan=replace(
            base_planned.plan,
            answer_spec=spec,
            effective_classification=replace(
                base_planned.plan.effective_classification,
                intent=QueryIntent.COMPARISON,
                comparison_terms=("HarborGrid Charter", "Greenhouse Code"),
            ),
        ),
    )
    draft_json = unit_draft(
        "HarborGrid Charter and Greenhouse Code both require daily valve checks at 08:00.",
        ["HarborGrid Charter", "Greenhouse Code"],
        address="s1.b1",
    )

    partial_review = {
        "absence_claims": [],
        "supported": [True],
        "field_support": {"similarities": [1], "differences": []},
        "collection_complete": True,
        "auxiliary_claims": [],
    }
    captured: list[tuple[httpx.Request, dict]] = []

    def dispatch(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.method == "POST"
        assert str(request.url).endswith("/api/chat")
        assert body["options"]["temperature"] == 0
        assert isinstance(body["format"], dict) and body["format"].get("type") == "object"
        captured.append((request, body))
        payload = dict(partial_review)
        if "entity_mentions" in body["format"].get("properties", {}):
            payload["entity_mentions"] = [["HarborGrid Charter", "Greenhouse Code"]]
        return httpx.Response(200, json={"message": {"content": json.dumps(payload)}})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(dispatch), **kwargs),
    )

    base = app_config.get_settings()

    # 1. Positive (RAG_LEAN_LITE_MODE=true): one verified required field survives -> partial delivery + missing field notice
    monkeypatch.setenv("RAG_LEAN_LITE_MODE", "true")
    monkeypatch.setattr(app_config, "_settings", base.model_copy(update={"rag_lean_lite_mode": True}))
    res_lite = await lean.finalize_lean_response(draft_json, p, trace={})
    assert res_lite.rejection_reason is None
    assert res_lite.partial is True
    assert res_lite.answer is not None and "daily valve checks" in res_lite.answer
    assert res_lite.limitation_notice is not None and "differences between charters" in res_lite.limitation_notice
    assert len(captured) == 1

    # 2. Negative control 1 (RAG_LEAN_LITE_MODE=false): full mode STILL rejects incomplete comparison scope
    monkeypatch.setenv("RAG_LEAN_LITE_MODE", "false")
    monkeypatch.setattr(app_config, "_settings", base.model_copy(update={"rag_lean_lite_mode": False}))
    res_full = await lean.finalize_lean_response(draft_json, p, trace={})
    assert res_full.answer is None
    assert res_full.rejection_reason == "lean_required_scope_incomplete"

    # 3. Negative control 2 (RAG_LEAN_LITE_MODE=true, 0 required fields supported): STILL fails closed
    zero_field_review = {
        "absence_claims": [],
        "supported": [True],
        "field_support": {"similarities": [], "differences": []},
        "collection_complete": True,
        "auxiliary_claims": [],
    }
    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(200, json={"message": {"content": json.dumps(zero_field_review)}})
            ),
            **kwargs,
        ),
    )
    monkeypatch.setenv("RAG_LEAN_LITE_MODE", "true")
    monkeypatch.setattr(app_config, "_settings", base.model_copy(update={"rag_lean_lite_mode": True}))
    res_zero = await lean.finalize_lean_response(draft_json, p, trace={})
    assert res_zero.answer is None
    assert res_zero.rejection_reason == "lean_required_scope_incomplete"


@pytest.mark.asyncio
async def test_comparison_generation_prompt_and_negative_retry_include_positive_contrast_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """COMPARISON_NEGATIVE_DIFFERENCE_AND_CLAIM_EXPLOSION: prompt, negative retry & lite cap work E2E."""
    from tests.test_lean_answer import planned as _planned

    doc_a = "HarborGrid Charter requires valve checks at 08:00."
    doc_b = "Greenhouse Code requires valve checks at 10:00."
    comp_spec = AnswerSpecification(
        AnswerShape.COMPARISON,
        operation="compare",
        cardinality="many",
        requested_fields=(
            RequestedField("similarities", "similarities", required=True),
            RequestedField("differences", "differences", required=True),
        ),
    )
    scalar_spec = AnswerSpecification(AnswerShape.SCALAR, operation="extract", cardinality="one")

    base_p = _planned(doc_a, doc_b, query="Compare HarborGrid Charter and Greenhouse Code.")
    comp_p = replace(base_p, plan=replace(base_p.plan, answer_spec=comp_spec))
    single_comp_p = replace(_planned(doc_a, query="Compare internal valve schedules."), plan=replace(base_p.plan, answer_spec=comp_spec))
    scalar_p = replace(base_p, plan=replace(base_p.plan, answer_spec=scalar_spec))

    assert "positive contrasting points" in lean._base_generation_prompt(comp_p)
    assert "4-8 focused claims total" in lean._base_generation_prompt(comp_p)
    assert "positive contrasting points" not in lean._base_generation_prompt(single_comp_p)
    assert "positive contrasting points" not in lean._base_generation_prompt(scalar_p)

    first_bad = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {
                "text": "HarborGrid Charter does not state valve pressure limits.",
                "spans": ["s1.b1"],
                "entities": ["HarborGrid Charter"],
            }
        ],
    }
    second_good = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {
                "text": "HarborGrid Charter requires checks at 08:00, whereas Greenhouse Code requires checks at 10:00.",
                "spans": ["s1.b1"],
                "entities": ["HarborGrid Charter", "Greenhouse Code"],
            }
        ],
    }
    captured: list[dict] = []

    def dispatch(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append(body)
        reply = first_bad if len(captured) == 1 else second_good
        return httpx.Response(200, json={"message": {"content": json.dumps(reply)}})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(dispatch), **kwargs),
    )

    base = app_config.get_settings()
    monkeypatch.setenv("RAG_LEAN_LITE_MODE", "true")
    monkeypatch.setattr(app_config, "_settings", base.model_copy(update={"rag_lean_lite_mode": True}))

    trace: dict = {}
    raw_json = await lean.generate_lean_response(comp_p, trace=trace)
    assert len(captured) == 2
    assert "positive contrasting points" in captured[0]["messages"][0]["content"]
    assert "positive contrasting facts" in captured[1]["messages"][-1]["content"]
    assert captured[1]["format"]["properties"]["claims"]["maxItems"] <= 10
    assert "08:00" in raw_json and "10:00" in raw_json
    assert trace["lean_retry"]["reason"] == "unsupported_negative_claim"
    assert trace["lean_retry"]["recovered"] is True


@pytest.mark.asyncio
async def test_comparison_skips_uncovered_collection_retry_while_list_still_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """COMPARISON_HIJACKED_BY_LIST_ENUMERATION_RETRY: E2E comparison skips collection retry; list retries."""
    from tests.test_lean_answer import planned as _planned

    source = "(1) Item Alpha rule\n\n(2) Item Beta rule\n\n(3) Item Gamma rule\n\n(4) Item Delta rule"
    base_single = _planned(source, query="List items.")
    base_multi = _planned(source, "Greenhouse Code item overview.", query="Compare HarborGrid and Greenhouse items.")
    partial_draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "(1) Item Alpha rule", "spans": ["s1.b1"], "entities": []},
            {"text": "(2) Item Beta rule", "spans": ["s1.b2"], "entities": []},
        ],
    }
    full_draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "(1) Item Alpha rule", "spans": ["s1.b1"], "entities": []},
            {"text": "(2) Item Beta rule", "spans": ["s1.b2"], "entities": []},
            {"text": "(3) Item Gamma rule", "spans": ["s1.b3"], "entities": []},
            {"text": "(4) Item Delta rule", "spans": ["s1.b4"], "entities": []},
        ],
    }

    comp_spec = AnswerSpecification(
        AnswerShape.COMPARISON,
        operation="compare",
        cardinality="many",
        requested_fields=(
            RequestedField("similarities", "similarities", required=True),
            RequestedField("differences", "differences", required=True),
        ),
    )
    list_spec = AnswerSpecification(
        AnswerShape.RECORDS,
        operation="extract",
        cardinality="many",
        requested_fields=(RequestedField("items", "Required items", required=True),),
    )
    comp_p = replace(base_multi, plan=replace(base_multi.plan, answer_spec=comp_spec))
    list_p = replace(base_single, plan=replace(base_single.plan, answer_spec=list_spec))

    captured: list[dict] = []
    queued: list[dict] = [partial_draft]

    def dispatch(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        reply = queued.pop(0)
        return httpx.Response(200, json={"message": {"content": json.dumps(reply)}})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(dispatch), **kwargs),
    )

    comp_trace: dict = {}
    await lean.generate_lean_response(comp_p, trace=comp_trace)
    assert len(captured) == 1
    assert comp_trace["lean_retry"]["attempts"] == 0
    assert comp_trace["lean_retry"]["reason"] is None
    assert "lean_generation_retry" not in comp_trace

    captured.clear()
    queued.extend([partial_draft, full_draft])
    list_trace: dict = {}
    await lean.generate_lean_response(list_p, trace=list_trace)
    assert len(captured) == 2
    assert list_trace["lean_retry"]["reason"] == "uncovered_collection_items"
    retry_msg = captured[1]["messages"][-1]["content"]
    assert "s1.b3" in retry_msg and "s1.b4" in retry_msg


@pytest.mark.asyncio
async def test_multi_doc_comparison_drops_both_docs_claim_backed_by_single_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E2E multi-doc comparison guard drops false 'both documents' claim backed by 1 doc and computes field_groups."""
    from tests.test_lean_answer import planned as _planned

    doc_a_text = "HarborGrid Charter requires annual audits and maintains Harbor Desk ext 101."
    doc_b_text = "Greenhouse Code requires annual audits and specifies Hotline 555 for escalation."
    query = "Compare HarborGrid Charter and Greenhouse Code audit and escalation rules."
    comp_spec = AnswerSpecification(
        AnswerShape.COMPARISON,
        operation="compare",
        cardinality="many",
        requested_fields=(
            RequestedField("similarities", "จุดที่คล้ายกัน", required=True),
            RequestedField("differences", "จุดที่ต่างกัน", required=True),
        ),
    )
    base_p = _planned(doc_a_text, doc_b_text, query=query)
    parents = [
        replace(base_p.rag_result.parent_chunks[0], document_id="doc-a", document_name="harborgrid-charter.pdf"),
        replace(base_p.rag_result.parent_chunks[1], document_id="doc-b", document_name="greenhouse-code.pdf"),
    ]
    p = replace(
        base_p,
        plan=replace(base_p.plan, answer_spec=comp_spec),
        rag_result=replace(base_p.rag_result, parent_chunks=parents),
    )

    draft_json = json.dumps(
        {
            "status": "answered",
            "missing_fields": [],
            "evidence": [
                {"source": 1, "quote": doc_a_text},
                {"source": 2, "quote": doc_b_text},
            ],
            "claims": [
                {"text": "Both documents require annual audits.", "evidence": [1, 2], "entities": []},
                {"text": "Both documents specify Hotline 555.", "evidence": [2], "entities": []},
                {"text": "Greenhouse Code specifies Hotline 555 for escalation.", "evidence": [2], "entities": ["Greenhouse Code"]},
            ],
        }
    )

    review_reply = {
        "absence_claims": [],
        "supported": [True, True, True],
        "field_support": {"similarities": [1], "differences": [2, 3]},
        "collection_complete": True,
        "auxiliary_claims": [],
    }
    captured: list[dict] = []

    def dispatch(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": json.dumps(review_reply)}})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(dispatch), **kwargs),
    )
    base = app_config.get_settings()
    monkeypatch.setenv("RAG_LEAN_LITE_MODE", "true")
    monkeypatch.setattr(app_config, "_settings", base.model_copy(update={"rag_lean_lite_mode": True}))

    trace: dict = {}
    res = await lean.finalize_lean_response(draft_json, p, trace=trace)
    assert len(captured) == 1
    assert captured[0]["options"]["temperature"] == 0.0
    assert "For multi-document comparisons:" in captured[0]["messages"][0]["content"]
    assert res.answer is not None
    assert "Both documents require annual audits." in res.answer
    assert "Greenhouse Code specifies Hotline 555" in res.answer
    assert "Both documents specify Hotline 555." not in res.answer
    assert ("Both documents specify Hotline 555.", "comparison_both_docs_single_source") in res.dropped
    assert res.field_groups == (("จุดที่คล้ายกัน", (1,)), ("จุดที่ต่างกัน", (2,)))

    # Also verify full-mode review includes comparison review prompt AND single-doc comparison isn't dropped
    single_p = replace(_planned(doc_a_text, query=query), plan=replace(base_p.plan, answer_spec=comp_spec))
    single_draft_json = json.dumps(
        {
            "status": "answered",
            "missing_fields": [],
            "evidence": [{"source": 1, "quote": doc_a_text}],
            "claims": [{"text": "Both policies in this charter require annual audits.", "evidence": [1], "entities": []}],
        }
    )
    single_review = {
        "absence_claims": [],
        "supported": [True],
        "field_support": {"similarities": [1], "differences": [1]},
        "collection_complete": True,
        "entity_mentions": [[]],
        "auxiliary_claims": [],
    }
    captured.clear()
    monkeypatch.setenv("RAG_LEAN_LITE_MODE", "false")
    monkeypatch.setattr(app_config, "_settings", base.model_copy(update={"rag_lean_lite_mode": False}))

    def dispatch_single(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": json.dumps(single_review)}})

    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(dispatch_single), **kwargs),
    )
    res_single = await lean.finalize_lean_response(single_draft_json, single_p, trace={})
    assert "For multi-document comparisons:" not in captured[0]["messages"][0]["content"]
    assert res_single.answer is not None
    assert "Both policies in this charter require annual audits." in res_single.answer

    # Verify full-mode review DOES include multi-doc comparison guidance when >=2 docs exist
    full_multi_review = {
        "absence_claims": [],
        "supported": [True, False, True],
        "field_support": {"similarities": [1], "differences": [3]},
        "collection_complete": True,
        "entity_mentions": [[], [], ["Greenhouse Code"]],
        "auxiliary_claims": [],
    }
    captured.clear()

    def dispatch_full_multi(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": json.dumps(full_multi_review)}})

    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(dispatch_full_multi), **kwargs),
    )
    res_full_multi = await lean.finalize_lean_response(draft_json, p, trace={})
    assert "For multi-document comparisons:" in captured[0]["messages"][0]["content"]
    assert res_full_multi.answer is not None

    # Verify single-doc comparison does NOT clamp initial claims schema maxItems to 8
    monkeypatch.setenv("RAG_LEAN_LITE_MODE", "true")
    monkeypatch.setattr(app_config, "_settings", base.model_copy(update={"rag_lean_lite_mode": True}))
    single_gen_captured: list[dict] = []

    def dispatch_single_gen(request: httpx.Request) -> httpx.Response:
        single_gen_captured.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": json.dumps({
            "status": "answered", "missing_fields": [],
            "claims": [{"text": "HarborGrid Charter requires annual audits.", "spans": ["s1.b1"], "entities": ["HarborGrid Charter"]}],
        })}})

    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(dispatch_single_gen), **kwargs),
    )
    await lean.generate_lean_response(single_p, trace={})
    assert single_gen_captured[0]["format"]["properties"]["claims"]["maxItems"] > 8


@pytest.mark.asyncio
async def test_multi_doc_comparison_part_c_fills_missing_differences_when_initial_draft_only_has_similarities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Part C completion fills contrasting differences when initial multi-doc comparison emits only similarities."""
    from tests.test_lean_answer import planned as _planned

    doc_a_text = "HarborGrid Charter requires annual audits and sets thermal cap at 4 C."
    doc_b_text = "Greenhouse Code requires annual audits and specifies Hotline 555 for escalation."
    query = "Compare HarborGrid Charter and Greenhouse Code."
    comp_spec = AnswerSpecification(
        AnswerShape.COMPARISON,
        operation="compare",
        cardinality="many",
        requested_fields=(
            RequestedField("similarities", "similarities", required=True),
            RequestedField("differences", "differences", required=True),
        ),
    )
    base_p = _planned(doc_a_text, doc_b_text, query=query)
    parents = [
        replace(base_p.rag_result.parent_chunks[0], document_id="doc-a", document_name="harborgrid-charter.pdf"),
        replace(base_p.rag_result.parent_chunks[1], document_id="doc-b", document_name="greenhouse-code.pdf"),
    ]
    p = replace(
        base_p,
        plan=replace(base_p.plan, answer_spec=comp_spec),
        rag_result=replace(base_p.rag_result, parent_chunks=parents),
    )

    sim_claim = {"text": "Both documents require annual audits.", "spans": ["s1.b1", "s2.b1"], "entities": []}
    diff_claim = {
        "text": "HarborGrid Charter sets thermal cap at 4 C, whereas Greenhouse Code specifies Hotline 555 for escalation.",
        "spans": ["s1.b1", "s2.b1"],
        "entities": ["HarborGrid Charter", "Greenhouse Code"],
    }

    captured: list[dict] = []
    queued: list[dict] = [
        {"status": "answered", "missing_fields": [], "claims": [sim_claim]},
        {"status": "answered", "missing_fields": [], "claims": [diff_claim]},
    ]

    def dispatch(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        reply = queued.pop(0)
        return httpx.Response(200, json={"message": {"content": json.dumps(reply)}})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(dispatch), **kwargs),
    )
    base = app_config.get_settings()
    monkeypatch.setenv("RAG_LEAN_LITE_MODE", "true")
    monkeypatch.setattr(app_config, "_settings", base.model_copy(update={"rag_lean_lite_mode": True}))

    # Case A: similarity lock-in triggers Part C difference fill
    trace_a: dict = {}
    raw_a = await lean.generate_lean_response(p, trace=trace_a)
    assert len(captured) == 2
    assert captured[0]["format"]["properties"]["claims"]["maxItems"] <= 8
    diff_prompt = captured[1]["messages"][-1]["content"]
    assert "positive difference/contrast" in diff_prompt
    assert "both documents" in diff_prompt and "ไม่ได้ระบุ" in diff_prompt
    assert captured[1]["format"]["properties"]["claims"]["maxItems"] <= 5
    assert trace_a["lean_completion_pass"]["added_claims"] == 1
    assert "Both documents require annual audits." in raw_a
    assert "Hotline 555" in raw_a

    # Case B: initial draft already contains a contrasting difference -> no Part C call
    captured.clear()
    queued.clear()
    queued.append({"status": "answered", "missing_fields": [], "claims": [sim_claim, diff_claim]})
    trace_b: dict = {}
    raw_b = await lean.generate_lean_response(p, trace=trace_b)
    assert len(captured) == 1
    assert "lean_completion_pass" not in trace_b
    assert "Hotline 555" in raw_b

    # Case C: Part C emits omission-tail -> triggers positive-only retry recovering single-doc difference claims
    omission_diff = {
        "text": "HarborGrid Charter sets thermal cap at 4 C, whereas Greenhouse Code does not mention thermal limits.",
        "spans": ["s1.b1"],
        "entities": ["HarborGrid Charter", "Greenhouse Code"],
    }
    pos_diff_a = {
        "text": "HarborGrid Charter sets thermal cap at 4 C.",
        "spans": ["s1.b1"],
        "entities": ["HarborGrid Charter"],
    }
    pos_diff_b = {
        "text": "Greenhouse Code specifies Hotline 555 for escalation.",
        "spans": ["s2.b1"],
        "entities": ["Greenhouse Code"],
    }
    captured.clear()
    queued.clear()
    queued.extend([
        {"status": "answered", "missing_fields": [], "claims": [sim_claim]},
        {"status": "answered", "missing_fields": [], "claims": [omission_diff]},
        {"status": "answered", "missing_fields": [], "claims": [pos_diff_a, pos_diff_b]},
    ])
    trace_c: dict = {}
    raw_c = await lean.generate_lean_response(p, trace=trace_c)
    assert len(captured) == 3
    assert trace_c["lean_completion_pass"]["retried_positive_only"] is True
    assert trace_c["lean_completion_pass"]["added_claims"] == 2
    assert "Both documents require annual audits." in raw_c
    assert "HarborGrid Charter sets thermal cap at 4 C." in raw_c
    assert "Greenhouse Code specifies Hotline 555 for escalation." in raw_c
    assert "does not mention" not in raw_c
