"""PLANNER_PREMATURE_TIMEOUT: synthetic vault and pantry requests, no fixtures."""
import asyncio
from dataclasses import replace

import pytest

from app.services import semantic_query_planner as planner
from tests.test_semantic_query_planner import (
    READY_DOCUMENT, _PlannerClient, _planner_wire_payload, _planner_settings,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout,single_call,repair_call", [(90.0, 35.0, 35.0), (450.0, 330.0, 165.0)])
@pytest.mark.parametrize("subject,field,question,repair", [
    ("Cedar vault", "humidity", "What humidity is recorded for the Cedar vault?", False),
    ("Market pantry", "inspection_date", "When was the Market pantry inspected, excluding volunteer visits?", True),
])
async def test_request_can_plan_with_configured_budget(
    monkeypatch, subject, field, question, repair, timeout, single_call, repair_call,
):
    documents = tuple(replace(READY_DOCUMENT, id=f"synthetic-{i}", name=f"guide-{i}.txt")
                      for i in range(9))
    # Keep this timeout fixture's selected-file assertion explicit, independent
    # of topical retrieval's policy for unanchored model document selections.
    scoped_question = f"{question} Use {documents[0].name}."
    partial = {"kind": "exclusion", "key": "visit", "value": "",
               "description": "exclude volunteer visits", "excluded": True}
    payload = _planner_wire_payload(authorized_documents=documents, subject=subject, retrieval_query=question, standalone_query=scoped_question,
        requested_fields=[{"key": field, "description": field, "required": True}],
        document_ids=[documents[0].id], scope={"document": documents[0].name},
        qualifiers=[partial] if repair else [])
    responses = [payload]
    if repair:
        responses.append({**payload, "qualifiers": [{**partial, "value": "volunteer visits"}]})
    client = _PlannerClient(responses)
    # Advance the actual event-loop deadline without a slow wall-clock sleep.
    loop = asyncio.get_running_loop()
    origin = loop.time()
    elapsed = 0.0
    monkeypatch.setattr(loop, "time", lambda: origin + elapsed)
    post = client.post

    async def delayed_post(url, *, json):
        nonlocal elapsed
        elapsed += repair_call if repair else single_call
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        return await post(url, json=json)

    client.post = delayed_post
    captured_timeouts = []

    def transport(*, timeout):
        captured_timeouts.append(timeout)
        return client

    monkeypatch.setattr(planner, "get_settings", lambda: _planner_settings(timeout=timeout))
    monkeypatch.setattr(planner.httpx, "AsyncClient", transport)
    decision = await planner.plan_semantic_query(user_query=scoped_question, previous_query=None,
                                                authorized_documents=documents)
    assert captured_timeouts == [timeout]
    assert elapsed == (repair_call * 2 if repair else single_call)
    assert decision.subject == subject and decision.document_ids == (documents[0].id,)
    assert decision.requested_fields[0].key == field
    assert len(client.calls) == (2 if repair else 1)
    if repair:
        assert decision.qualifiers[0].excluded
        assert decision.qualifiers[0].value == "volunteer visits"
        assert decision.planner_retry["recovered"]


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout,call_seconds", [(90.0, 50.0), (450.0, 250.0)])
async def test_repair_still_expires_at_shared_configured_deadline(monkeypatch, timeout, call_seconds):
    partial = {"kind": "exclusion", "key": "visit", "value": "",
               "description": "exclude volunteer visits", "excluded": True}
    malformed = _planner_wire_payload(qualifiers=[partial])
    client = _PlannerClient([malformed, {**malformed, "qualifiers": [
        {**partial, "value": "volunteer visits"}]}])
    loop = asyncio.get_running_loop()
    origin = loop.time()
    elapsed = 0.0
    monkeypatch.setattr(loop, "time", lambda: origin + elapsed)
    post = client.post

    async def delayed_post(url, *, json):
        nonlocal elapsed
        elapsed += call_seconds
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        return await post(url, json=json)

    client.post = delayed_post
    monkeypatch.setattr(planner, "get_settings", lambda: _planner_settings(timeout=timeout))
    monkeypatch.setattr(planner.httpx, "AsyncClient", lambda **_kwargs: client)
    with pytest.raises(planner.SemanticPlannerError, match="planner_unavailable") as exc:
        await planner.plan_semantic_query(user_query="Show pantry inspections excluding volunteer visits.",
                                         previous_query=None, authorized_documents=(READY_DOCUMENT,))
    assert elapsed == call_seconds * 2
    assert len(client.calls) == 1  # Repair transport cancelled before returning.
    assert exc.value.planner_retry["final_error_code"] == "semantic_planner_timeout"
