"""Synthetic MockTransport tests verifying explicit greedy Ollama options across Stage A calls.

Failure class: OLLAMA_MODELFILE_PENALTY_LEAKAGE_IN_GREEDY_CALLS.
"""

from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace

import httpx
import pytest

from app.core import config as app_config
from app.services import lean_answer as lean
from app.services import query_transformer as qtrans
from app.services import semantic_query_planner as planner_mod
from app.services import verified_prose_renderer as prose
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.query_orchestrator import PlannedRetrieval, build_query_plan
from app.services.query_transformer import fallback_transformed_query
from app.services.rag_pipeline import RerankedResult
from app.services.semantic_query_planner import AuthorizedDocument
from app.services.vector_search import RetrievedParentChunk

_REAL_ASYNC_CLIENT = httpx.AsyncClient
_REAL_GET_SETTINGS = app_config.get_settings


def _assert_strict_greedy_options(options: dict) -> None:
    assert options["temperature"] == 0
    assert options["seed"] == 42
    assert options["top_k"] == 1
    assert options["top_p"] == 1.0
    assert options["presence_penalty"] == 0.0


def _capture_http(monkeypatch, module, handler):
    captured: list[dict] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append(body)
        return handler(request, body)

    monkeypatch.setattr(
        module.httpx,
        "AsyncClient",
        lambda **kwargs: _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(respond), **kwargs),
    )
    return captured


def _settings_override(**overrides):
    return SimpleNamespace(**{**_REAL_GET_SETTINGS().model_dump(), **overrides})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("doc_name", "user_query", "retrieval_query", "field_desc"),
    [
        (
            "Aurora_Coffee_Boiler_SOP.pdf",
            "What carbonate hardness limit applies to the dual-boiler manifold?",
            "carbonate hardness limit dual-boiler manifold",
            "Carbonate hardness limit",
        ),
        (
            "Kestrel_Robotics_Cooling_Manual.pdf",
            "วาล์วระบายความร้อน Kestrel V-4 เปิดทำงานที่แรงดันกี่บาร์",
            "Kestrel V-4 cooling relief valve pressure bar",
            "Relief valve opening pressure",
        ),
    ],
)
async def test_semantic_planner_emits_explicit_greedy_options(
    monkeypatch, doc_name: str, user_query: str, retrieval_query: str, field_desc: str
) -> None:
    docs = (
        AuthorizedDocument(
            id="doc-1",
            name=doc_name,
            status="ready",
            active_ingestion_run_id="run-1",
        ),
    )
    handles = planner_mod.authorized_document_handles(docs)
    handle = next(iter(handles))
    decision_payload = {
        "intent": "fact_qa",
        "operation": "extract",
        "answer_shape": "scalar",
        "cardinality": "one",
        "evidence_domains": ["document_content"],
        "retrieval_query": retrieval_query,
        "standalone_query": user_query,
        "subject": None,
        "requested_fields": [{"key": "limit", "description": field_desc, "required": True}],
        "scope": {},
        "qualifiers": [],
        "relations": [],
        "filters": [],
        "document_handles": [handle],
        "comparison_terms": [],
        "clarification_reason": None,
        "allow_partial": False,
        "confidence": 0.95,
        "document_reference": {"kind": "none", "text": None},
        "response_language": "th" if "ก" in user_query else "en",
    }
    monkeypatch.setattr(
        planner_mod,
        "get_settings",
        lambda: _settings_override(llm_model="qwen3.5:9b", query_transform_model="qwen3.5:9b", ollama_num_ctx=12288),
    )
    captured = _capture_http(
        monkeypatch,
        planner_mod,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": json.dumps(decision_payload)}}),
    )

    await planner_mod.plan_semantic_query(
        user_query=user_query,
        previous_query=None,
        authorized_documents=docs,
    )
    assert len(captured) == 1
    _assert_strict_greedy_options(captured[0]["options"])


@pytest.mark.asyncio
async def test_lean_draft_and_review_emit_explicit_greedy_options(monkeypatch) -> None:
    source = "Feedwater carbonate hardness must remain below 45 ppm for the Aurora dual-boiler manifold."
    query = "What carbonate hardness limit applies to the Aurora dual-boiler manifold?"
    plan = replace(
        build_query_plan(query),
        answer_spec=AnswerSpecification(
            AnswerShape.SCALAR,
            operation="extract",
            requested_fields=(RequestedField("limit", "Carbonate hardness limit", True),),
        ),
    )
    rag_result = RerankedResult(
        parent_chunks=[
            RetrievedParentChunk(
                id="p-1",
                document_id="doc-aurora",
                document_name="Aurora_Boiler_SOP.pdf",
                ingestion_run_id="run-1",
                chunk_index=0,
                text=source,
            )
        ],
        surviving_texts=[source],
        decision="lean_ranked_candidates",
        retrieval_count=1,
        evidence_count=1,
    )
    planned = PlannedRetrieval(
        plan,
        fallback_transformed_query(query, "test"),
        [],
        rag_result,
        answer_path="lean",
    )

    draft_json = json.dumps(
        {
            "status": "answered",
            "missing_fields": [],
            "claims": [
                {
                    "text": "Feedwater carbonate hardness must remain below 45 ppm.",
                    "spans": ["s1.b1"],
                    "entities": [],
                }
            ],
        }
    )
    review_json = json.dumps(
        {
            "supported": [True],
            "absence_claims": [],
            "entity_mentions": [[]],
            "field_support": {"limit": [1]},
            "auxiliary_claims": [],
        }
    )

    monkeypatch.setattr(
        lean,
        "get_settings",
        lambda: _settings_override(llm_model="qwen3.5:9b", ollama_num_ctx=12288, rag_lean_output_tokens=2048),
    )
    responses = iter([draft_json, review_json])
    captured = _capture_http(
        monkeypatch,
        lean,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": next(responses)}, "done_reason": "stop"}),
    )

    raw_draft = await lean.generate_lean_response(planned)
    res = await lean.finalize_lean_response(raw_draft, planned)
    assert res.answer is not None
    assert len(captured) == 2
    for req_body in captured:
        _assert_strict_greedy_options(req_body["options"])


@pytest.mark.asyncio
async def test_prose_renderer_and_query_transformer_emit_explicit_greedy_options(monkeypatch) -> None:
    monkeypatch.setattr(
        prose,
        "get_settings",
        lambda: _settings_override(llm_model="qwen3.5:9b", ollama_num_ctx=12288),
    )
    captured_prose = _capture_http(
        monkeypatch,
        prose,
        lambda _req, _body: httpx.Response(
            200,
            json={"message": {"content": "Aurora dual-boiler feedwater requires carbonate hardness below 45 ppm [1]."}},
        ),
    )
    rendered = await prose.render_verified_prose(
        "What is the carbonate hardness limit?",
        "- Feedwater carbonate hardness must stay below 45 ppm [1].",
        response_language="en",
        trace={},
    )
    assert "45 ppm" in rendered
    assert len(captured_prose) == 1
    _assert_strict_greedy_options(captured_prose[0]["options"])

    captured_qt = _capture_http(
        monkeypatch,
        qtrans,
        lambda _req, _body: httpx.Response(
            200,
            json={"message": {"content": json.dumps({"canonical_query": "Kestrel cooling valve pressure", "keywords": ["Kestrel", "pressure"]})}},
        ),
    )
    parsed_qt = await qtrans._transform_with_ollama(
        "Kestrel cooling valve pressure limit",
        model="qwen3.5:9b",
        base_url="http://localhost:11434",
        timeout=5.0,
    )
    assert parsed_qt["canonical_query"] == "Kestrel cooling valve pressure"
    assert len(captured_qt) == 1
    _assert_strict_greedy_options(captured_qt[0]["options"])
