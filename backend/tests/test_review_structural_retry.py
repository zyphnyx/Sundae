"""REVIEW_STRUCTURAL_CONTRACT_BOUNDED_RETRY: bounded single-turn structural recovery tests."""

from __future__ import annotations

import json
from dataclasses import replace

import httpx
import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_draft


def _install_review_transport(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[httpx.Response],
    captured: list[tuple[str, str, dict]],
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append((request.method, str(request.url), body))
        idx = len(captured) - 1
        return responses[min(idx, len(responses) - 1)]

    client_class = httpx.AsyncClient
    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: client_class(transport=transport, **kwargs),
    )


def _assert_review_request_contract(
    captured_req: tuple[str, str, dict],
    expected_field_count: int,
    expected_quote: str,
) -> dict:
    method, url, body = captured_req
    assert method == "POST"
    assert url.endswith("/api/chat")
    assert body["options"]["temperature"] == 0.0
    assert isinstance(body["format"], dict)
    assert body["format"]["type"] == "object"
    assert body["format"].get("additionalProperties") is False
    payload = json.loads(body["messages"][1]["content"])
    assert len(payload["request"]["answer_specification"]["requested_fields"]) == expected_field_count
    assert [q["quote"] for q in payload["draft"]["evidence"]] == [expected_quote]
    return payload


@pytest.mark.asyncio
async def test_structural_retry_recovers_missing_field_support_key_harborgrid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = "HarborGrid depot stores 450 kWh at 800 V bus."
    spec = AnswerSpecification(
        AnswerShape.RECORD,
        operation="extract",
        cardinality="one",
        allow_partial=False,
        requested_fields=(
            RequestedField("capacity", "battery energy capacity in kWh", required=True),
            RequestedField("voltage", "DC bus voltage in V", required=True),
        ),
    )
    p = replace(
        planned(source, query="What are the HarborGrid capacity and bus voltage?"),
        plan=replace(
            planned(source, query="What are the HarborGrid capacity and bus voltage?").plan,
            answer_spec=spec,
        ),
    )
    draft_json = unit_draft(
        "HarborGrid depot provides 450 kWh at 800 V.",
        ["HarborGrid"],
        address="s1.b1",
    )

    first_bad = {
        "absence_claims": [],
        "supported": [True],
        "entities_complete": [True],
        "field_support": {"capacity": [1]},  # Missing required key "voltage"
        "auxiliary_claims": [],
        "entity_mentions": [["HarborGrid"]],
    }
    second_good = {
        "absence_claims": [],
        "supported": [True],
        "entities_complete": [True],
        "field_support": {"capacity": [1], "voltage": [1]},
        "auxiliary_claims": [],
        "entity_mentions": [["HarborGrid"]],
    }

    captured: list[tuple[str, str, dict]] = []
    _install_review_transport(
        monkeypatch,
        [
            httpx.Response(200, json={"message": {"content": json.dumps(first_bad)}}),
            httpx.Response(200, json={"message": {"content": json.dumps(second_good)}}),
        ],
        captured,
    )

    trace: dict = {}
    result = await lean.finalize_lean_response(draft_json, p, trace=trace)

    assert result.rejection_reason is None
    assert result.answer is not None and "450 kWh" in result.answer
    assert len(captured) == 2
    _assert_review_request_contract(captured[0], 2, source)
    retry_body = captured[1][2]
    assert "field_support keys must match" in retry_body["messages"][-1]["content"]
    assert trace["lean_review_retry"]["reason"] == "structural_contract_mismatch"
    assert trace["lean_review_retry"]["recovered"] is True


@pytest.mark.asyncio
async def test_structural_retry_recovers_wrong_lengths_and_oob_index_thai_coldroom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = "ห้องเย็น B-2 ตั้งอุณหภูมิเก็บรักษาที่ 4 องศาเซลเซียส"
    spec = AnswerSpecification(
        AnswerShape.RECORD,
        operation="extract",
        cardinality="one",
        allow_partial=False,
        requested_fields=(
            RequestedField("temperature", "target storage temperature", required=True),
        ),
    )
    query = "ห้องเย็น B-2 ใช้อุณหภูมิเก็บรักษากี่องศาเซลเซียส"
    base_planned = planned(source, query=query)
    p = replace(base_planned, plan=replace(base_planned.plan, answer_spec=spec))
    draft_json = unit_draft(
        "ห้องเย็น B-2 เก็บรักษาที่ 4 องศาเซลเซียส",
        ["ห้องเย็น B-2"],
        address="s1.b1",
    )

    first_bad = {
        "absence_claims": [],
        "supported": [True, True],
        "entities_complete": [True, True],
        "field_support": {"temperature": [1]},
        "auxiliary_claims": [2],
        "entity_mentions": [["ห้องเย็น B-2"], []],
    }
    second_good = {
        "absence_claims": [],
        "supported": [True],
        "entities_complete": [True],
        "field_support": {"temperature": [1]},
        "auxiliary_claims": [],
        "entity_mentions": [["ห้องเย็น B-2"]],
    }

    captured: list[tuple[str, str, dict]] = []
    _install_review_transport(
        monkeypatch,
        [
            httpx.Response(200, json={"message": {"content": json.dumps(first_bad)}}),
            httpx.Response(200, json={"message": {"content": json.dumps(second_good)}}),
        ],
        captured,
    )

    trace: dict = {}
    result = await lean.finalize_lean_response(draft_json, p, trace=trace)

    assert result.rejection_reason is None
    assert result.answer is not None and "4 องศาเซลเซียส" in result.answer
    assert len(captured) == 2
    _assert_review_request_contract(captured[0], 1, source)
    retry_prompt = captured[1][2]["messages"][-1]["content"]
    assert "supported must have exact length 1" in retry_prompt
    assert "auxiliary_claims indices must be integers in 1..1" in retry_prompt
    assert trace["lean_review_retry"]["reason"] == "structural_contract_mismatch"
    assert trace["lean_review_retry"]["recovered"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "retry_response",
    [
        httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "absence_claims": [],
                            "supported": [True, True],  # Still wrong length
                            "entities_complete": [True],
                            "field_support": {"capacity": [1]},
                            "auxiliary_claims": [],
                            "entity_mentions": [["HarborGrid"]],
                        }
                    )
                }
            },
        ),
        httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "absence_claims": [],
                            "supported": [True],
                            "entities_complete": [True],
                            "field_support": {"capacity": [1]},
                            "auxiliary_claims": [1],  # Introduces overlap conflict
                            "entity_mentions": [["HarborGrid"]],
                        }
                    )
                }
            },
        ),
        httpx.Response(200, json={"message": {"content": "{not valid json"}}),
        httpx.Response(500, json={"error": "upstream failure"}),
    ],
)
async def test_structural_retry_fails_closed_when_retry_unrecovered_or_conflicting(
    monkeypatch: pytest.MonkeyPatch,
    retry_response: httpx.Response,
) -> None:
    source = "HarborGrid depot stores 450 kWh in primary racks."
    spec = AnswerSpecification(
        AnswerShape.RECORD,
        operation="extract",
        cardinality="one",
        allow_partial=False,
        requested_fields=(
            RequestedField("capacity", "battery energy capacity in kWh", required=True),
        ),
    )
    base_planned = planned(source, query="What is the HarborGrid capacity?")
    p = replace(base_planned, plan=replace(base_planned.plan, answer_spec=spec))
    draft_json = unit_draft(
        "HarborGrid depot stores 450 kWh.",
        ["HarborGrid"],
        address="s1.b1",
    )

    first_bad = {
        "absence_claims": [],
        "supported": [True, True],
        "entities_complete": [True],
        "field_support": {"capacity": [1]},
        "auxiliary_claims": [],
        "entity_mentions": [["HarborGrid"]],
    }

    captured: list[tuple[str, str, dict]] = []
    _install_review_transport(
        monkeypatch,
        [
            httpx.Response(200, json={"message": {"content": json.dumps(first_bad)}}),
            retry_response,
        ],
        captured,
    )

    trace: dict = {}
    result = await lean.finalize_lean_response(draft_json, p, trace=trace)

    assert len(captured) == 2
    assert result.answer is None
    assert result.rejection_reason == "lean_review_malformed_response"
    assert trace["lean_review_retry"]["reason"] == "structural_contract_mismatch"
    assert trace["lean_review_retry"]["recovered"] is False


@pytest.mark.asyncio
async def test_structural_retry_disabled_performs_single_call_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = "HarborGrid depot stores 450 kWh in primary racks."
    spec = AnswerSpecification(
        AnswerShape.RECORD,
        operation="extract",
        cardinality="one",
        allow_partial=False,
        requested_fields=(
            RequestedField("capacity", "battery energy capacity in kWh", required=True),
        ),
    )
    base_planned = planned(source, query="What is the HarborGrid capacity?")
    p = replace(base_planned, plan=replace(base_planned.plan, answer_spec=spec))
    draft_json = unit_draft(
        "HarborGrid depot stores 450 kWh.",
        ["HarborGrid"],
        address="s1.b1",
    )

    first_bad = {
        "absence_claims": [],
        "supported": [True, True],
        "entities_complete": [True],
        "field_support": {"capacity": [1]},
        "auxiliary_claims": [],
        "entity_mentions": [["HarborGrid"]],
    }

    captured: list[tuple[str, str, dict]] = []
    _install_review_transport(
        monkeypatch,
        [httpx.Response(200, json={"message": {"content": json.dumps(first_bad)}})],
        captured,
    )

    trace: dict = {}
    result = await lean.finalize_lean_response(
        draft_json, p, trace=trace, allow_review_retry=False
    )

    assert len(captured) == 1
    assert result.answer is None
    assert result.rejection_reason == "lean_review_malformed_response"
    assert "lean_review_retry" not in trace
