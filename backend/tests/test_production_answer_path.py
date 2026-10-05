"""Production API-path coverage for the generic answer specification."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from app.core.auth import CurrentUser, require_approved
from app.main import app
from app.services.answer_spec import (
    build_answer_spec,
    parse_and_validate_records,
    render_structured_records,
)
from app.services.query_orchestrator import PlannedRetrieval, build_query_plan
from app.services.query_transformer import TransformedQuery
from app.services.rag_pipeline import RerankedResult
from app.services.vector_search import RetrievedParentChunk


ORG_ID = "org-generic-record-test"
USER = CurrentUser(
    id="user-generic-record-test",
    email="generic-record@sundae.test",
    role="user",
    is_approved=True,
    organization_id=ORG_ID,
    first_name="Generic",
    last_name="Record",
    active_org_id=ORG_ID,
)


async def _approved_user():
    return USER


client = TestClient(app, raise_server_exceptions=False)


def test_chat_ask_uses_the_planned_spec_through_generation_and_finalizer():
    query = "โครงการแต่ละโครงการมีผู้รับผิดชอบและงบประมาณเท่าไร"
    source = "โครงการ Alpha\nผู้รับผิดชอบ: ทีมวิจัย\nงบประมาณ: 100000 บาท"
    plan = build_query_plan(query)
    spec = build_answer_spec(query, plan.effective_classification)
    structured = {
        "records": [
            {
                "fields": {
                    "project": "โครงการ Alpha",
                    "owner": "ทีมวิจัย",
                    "budget": "100000 บาท",
                },
                "evidence": {
                    "project": {"source": 1, "quote": "โครงการ Alpha"},
                    "owner": {"source": 1, "quote": "ทีมวิจัย"},
                    "budget": {"source": 1, "quote": "100000 บาท"},
                },
            }
        ]
    }
    validation = parse_and_validate_records(
        json.dumps(structured, ensure_ascii=False),
        spec,
        [source],
    )
    generated = render_structured_records(validation, spec)
    assert generated is not None

    parent = RetrievedParentChunk(
        id="parent-generic-record-test",
        document_id="doc-generic-record-test",
        document_name="generic-record.pdf",
        chunk_index=0,
        text=source,
        page_start=1,
        page_end=1,
        best_child_similarity=0.9,
    )
    planned = PlannedRetrieval(
        plan=plan,
        transformed_query=TransformedQuery(
            original_query=query,
            canonical_query=query,
            lexical_query=query,
            keywords=[],
            used_llm=False,
            transform_reason="test",
        ),
        query_embedding=[],
        rag_result=RerankedResult(
            parent_chunks=[parent],
            surviving_texts=[source],
        ),
    )

    old_override = app.dependency_overrides.get(require_approved)
    app.dependency_overrides[require_approved] = _approved_user
    try:
        with patch("app.routers.chat.build_semantic_query_plan", new_callable=AsyncMock, return_value=plan), patch("app.routers.chat.verify_organization", new_callable=AsyncMock), patch(
            "app.routers.chat._validate_bot",
            new_callable=AsyncMock,
        ) as validate_bot, patch(
            "app.routers.chat.plan_and_retrieve",
            new_callable=AsyncMock,
            return_value=planned,
        ), patch(
            "app.routers.chat.generate_response",
            new_callable=AsyncMock,
            return_value=generated,
        ) as generate:
            validate_bot.return_value = {
                "id": "bot-generic-record-test",
                "system_prompt": None,
            }
            response = client.post(
                "/api/chat/ask",
                json={
                    "user_query": query,
                    "organization_id": ORG_ID,
                    "bot_id": "bot-generic-record-test",
                    "platform_user_id": "platform-user",
                    "platform_source": "web",
                },
            )
    finally:
        if old_override is None:
            app.dependency_overrides.pop(require_approved, None)
        else:
            app.dependency_overrides[require_approved] = old_override

    assert response.status_code == 200
    assert response.json()["answer"] == generated
    assert generate.call_args.kwargs["answer_spec"] == plan.answer_spec
    assert plan.answer_spec is not None and plan.answer_spec.is_records
