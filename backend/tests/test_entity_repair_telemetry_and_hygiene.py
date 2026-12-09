"""Synthetic end-to-end tests for entity mention repair telemetry and hygiene.

Failure classes covered:
1. ENTITY_REPAIR_ERROR_TELEMETRY_OMISSION: failed _sanitize_entity_mentions must
   set trace['lean_error'] and trace['lean_error_code'] alongside lean_final_error.
2. ENTITY_REPAIR_PRE_AUDIT_NORMALIZATION_ASYMMETRY: repair batch extraction must
   normalize percent-prefixed acronyms and filter off-claim generic nouns cleanly
   before raising off_claim_entity, while remaining strictly fail-closed on real
   invented entities or generic-only repairs.

Uses entirely synthetic maritime battery and botanical greenhouse domains with
httpx.MockTransport and zero live network calls.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from app.core import config as app_config
from app.services import lean_answer as lean
from app.services.answer_outcome import AnswerOutcome, retry_metadata
from app.services.grounded_answer import finalize_response_for_path
from tests.test_lean_answer import planned

_REAL_ASYNC_CLIENT = httpx.AsyncClient
_REAL_GET_SETTINGS = app_config.get_settings


def _unit_draft_json(claim_text: str, entities: list[str] | None = None) -> str:
    return json.dumps(
        {
            "status": "answered",
            "missing_fields": [],
            "claims": [
                {
                    "text": claim_text,
                    "spans": ["s1.b1"],
                    "entities": list(entities or []),
                }
            ],
        },
        ensure_ascii=False,
    )


def _assert_request_contract(req: httpx.Request, body: dict) -> None:
    assert req.method == "POST"
    assert str(req.url).endswith("/api/chat")
    assert body["stream"] is False
    assert body["think"] is False
    assert isinstance(body["format"], dict)
    assert body["format"].get("type") == "object"
    options = body["options"]
    assert options["temperature"] == 0
    assert options["seed"] == 42
    assert options["top_k"] == 1
    assert options["top_p"] == 1.0
    assert options["presence_penalty"] == 0.0
    assert isinstance(options["num_ctx"], int) and options["num_ctx"] > 0


def _install_mock_transport(monkeypatch, handler):
    captured: list[tuple[httpx.Request, dict]] = []

    def dispatch(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        _assert_request_contract(request, body)
        captured.append((request, body))
        return handler(request, body)

    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(dispatch), **kwargs),
    )
    return captured


def _disable_prose_rendering(monkeypatch) -> None:
    settings = SimpleNamespace(**{**_REAL_GET_SETTINGS().model_dump(), "rag_lean_prose_synthesis": False})
    monkeypatch.setattr(lean, "get_settings", lambda: settings)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "claim", "query", "repair_outcome", "expected_code", "expected_repair_reason"),
    [
        (
            "Berth 9 hosts the solar reserve managed by HarborGrid X4.",
            "HarborGrid X4 operates a solar reserve at Berth 9.",
            "Where does HarborGrid X4 operate a solar reserve?",
            ("json", {"entity_mentions": [["Atlantis Bureau"]]}),
            "lean_review_malformed_response",
            "off_claim_entity",
        ),
        (
            "โรงเรือนพฤกษา 2 ติดตั้งเครื่องทำความเย็น DeltaCool S8 ในโซนเพาะพันธุ์",
            "โรงเรือนพฤกษา 2 ใช้เครื่องทำความเย็น DeltaCool S8",
            "โรงเรือนพฤกษา 2 ใช้เครื่องทำความเย็นรุ่นใด",
            ("timeout", None),
            "lean_review_timeout",
            "lean_review_timeout",
        ),
        (
            "HarborGrid X4 maintenance teams inspect coolant pumps every 14 days.",
            "HarborGrid X4 inspects coolant pumps every 14 days.",
            "How often does HarborGrid X4 inspect coolant pumps?",
            ("truncated", '{"entity_mentions":[["HarborGrid'),
            "lean_output_truncated",
            "lean_output_truncated",
        ),
        (
            "ระดับความชื้นภายในโรงเรือนพฤกษา 2 ถูกควบคุมไว้ที่ 65% ตลอดทั้งวัน",
            "โรงเรือนพฤกษา 2 รักษาความชื้นที่ระดับ 65%",
            "โรงเรือนพฤกษา 2 รักษาความชื้นระดับใด",
            ("http_500", "upstream unavailable"),
            "lean_review_transport_error",
            "lean_review_transport_error",
        ),
    ],
)
async def test_failed_entity_repair_sets_lean_error_and_error_code_across_failure_modes(
    monkeypatch,
    source: str,
    claim: str,
    query: str,
    repair_outcome: tuple[str, object],
    expected_code: str,
    expected_repair_reason: str,
) -> None:
    _disable_prose_rendering(monkeypatch)

    def handler(request: httpx.Request, body: dict) -> httpx.Response:
        required = set(body["format"].get("required", []))
        if "supported" in required:
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "supported": [True],
                                "absence_claims": [],
                                "entity_mentions": [["UnrelatedOutsideRegistry"]],
                            }
                        )
                    },
                    "done_reason": "stop",
                },
            )
        kind, payload = repair_outcome
        if kind == "timeout":
            raise httpx.ReadTimeout("synthetic entity repair timeout", request=request)
        if kind == "http_500":
            return httpx.Response(500, text=str(payload))
        if kind == "truncated":
            return httpx.Response(
                200,
                json={"message": {"content": str(payload)}, "done_reason": "length"},
            )
        return httpx.Response(
            200,
            json={"message": {"content": json.dumps(payload)}, "done_reason": "stop"},
        )

    captured = _install_mock_transport(monkeypatch, handler)
    trace: dict = {}
    res = await finalize_response_for_path(
        _unit_draft_json(claim, []),
        planned(source, query=query),
        generation_trace=trace,
    )

    assert len(captured) == 2
    assert res.outcome is AnswerOutcome.SYSTEM_ERROR
    assert res.rejection_reason == "lean_support_review_failed"
    assert res.parent_chunks == ()
    assert trace["lean_error"] == "entity_mention_repair_failed"
    assert trace["lean_error_code"] == expected_code
    assert trace["lean_final_error"]["stage"] == "entity_mention_repair"
    assert trace["lean_final_error"]["code"] == expected_code
    assert trace["lean_entity_mention_repair"]["status"] == "system_error"
    assert trace["lean_entity_mention_repair"]["reason"] == expected_repair_reason
    assert retry_metadata(trace)["final_error_code"] == expected_code


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "claim", "query", "repaired_mentions", "expected_audited"),
    [
        (
            "HarborGrid X4 battery banks operate at 90% state of charge (SoC).",
            "HarborGrid X4 operates at 90% SoC.",
            "What charge level does HarborGrid X4 operate at?",
            [["HarborGrid X4", "90% SoC"]],
            ["HarborGrid X4", "SoC"],
        ),
        (
            "Greenhouse B2 maintains 95% service level agreement (SLA) for cooling.",
            "Greenhouse B2 maintains 95% SLA for cooling.",
            "What target does Greenhouse B2 maintain?",
            [["Greenhouse B2", "95% SLA"]],
            ["Greenhouse B2", "SLA"],
        ),
    ],
)
async def test_entity_repair_normalizes_percent_prefixed_acronyms(
    monkeypatch,
    source: str,
    claim: str,
    query: str,
    repaired_mentions: list[list[str]],
    expected_audited: list[str],
) -> None:
    _disable_prose_rendering(monkeypatch)

    def handler(request: httpx.Request, body: dict) -> httpx.Response:
        required = set(body["format"].get("required", []))
        if "supported" in required:
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "supported": [True],
                                "absence_claims": [],
                                "entity_mentions": [["UnrelatedOutsideRegistry"]],
                            }
                        )
                    },
                    "done_reason": "stop",
                },
            )
        return httpx.Response(
            200,
            json={"message": {"content": json.dumps({"entity_mentions": repaired_mentions})}, "done_reason": "stop"},
        )

    captured = _install_mock_transport(monkeypatch, handler)
    trace: dict = {}
    res = await finalize_response_for_path(
        _unit_draft_json(claim, []),
        planned(source, query=query),
        generation_trace=trace,
    )

    assert len(captured) == 2
    assert res.outcome is AnswerOutcome.ANSWERED
    assert res.rejection_reason is None
    assert trace["lean_entity_mention_repair"]["status"] == "extracted"
    assert trace["lean_entity_audit"][0]["mentions"] == expected_audited


@pytest.mark.asyncio
async def test_entity_repair_still_rejects_invented_percent_prefixed_acronym(monkeypatch) -> None:
    _disable_prose_rendering(monkeypatch)
    source = "HarborGrid X4 battery banks operate at 90% state of charge (SoC)."
    claim = "HarborGrid X4 operates at 90% SoC."

    def handler(request: httpx.Request, body: dict) -> httpx.Response:
        required = set(body["format"].get("required", []))
        if "supported" in required:
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "supported": [True],
                                "absence_claims": [],
                                "entity_mentions": [["UnrelatedOutsideRegistry"]],
                            }
                        )
                    },
                    "done_reason": "stop",
                },
            )
        return httpx.Response(
            200,
            json={"message": {"content": json.dumps({"entity_mentions": [["HarborGrid X4", "90% XYZ"]]})}, "done_reason": "stop"},
        )

    _install_mock_transport(monkeypatch, handler)
    trace: dict = {}
    res = await finalize_response_for_path(
        _unit_draft_json(claim, []),
        planned(source, query="What charge level does HarborGrid X4 operate at?"),
        generation_trace=trace,
    )

    assert res.outcome is AnswerOutcome.SYSTEM_ERROR
    assert res.rejection_reason == "lean_support_review_failed"
    assert trace["lean_error"] == "entity_mention_repair_failed"
    assert trace["lean_error_code"] == "lean_review_malformed_response"
    assert trace["lean_entity_mention_repair"]["reason"] == "off_claim_entity"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "claim", "query", "repaired_mentions", "expected_audited"),
    [
        (
            "HarborGrid X4 stations enforce thermal limits below 45°C.",
            "HarborGrid X4 enforces thermal limits below 45°C.",
            "What thermal limit does HarborGrid X4 enforce?",
            [["HarborGrid X4", "temperature"]],
            ["HarborGrid X4"],
        ),
        (
            "อาคารโรงเรือนพฤกษา 2 กำหนดพิกัดความร้อนสูงสุดไม่เกิน 45 องศา",
            "โรงเรือนพฤกษา 2 กำหนดพิกัดความร้อนไม่เกิน 45 องศา",
            "โรงเรือนพฤกษา 2 กำหนดพิกัดความร้อนเท่าไร",
            [["โรงเรือนพฤกษา 2", "อุณหภูมิ"]],
            ["โรงเรือนพฤกษา 2"],
        ),
    ],
)
async def test_entity_repair_ignores_off_claim_generic_noun_noise_alongside_real_entity(
    monkeypatch,
    source: str,
    claim: str,
    query: str,
    repaired_mentions: list[list[str]],
    expected_audited: list[str],
) -> None:
    _disable_prose_rendering(monkeypatch)

    def handler(request: httpx.Request, body: dict) -> httpx.Response:
        required = set(body["format"].get("required", []))
        if "supported" in required:
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "supported": [True],
                                "absence_claims": [],
                                "entity_mentions": [["UnrelatedOutsideRegistry"]],
                            }
                        )
                    },
                    "done_reason": "stop",
                },
            )
        return httpx.Response(
            200,
            json={"message": {"content": json.dumps({"entity_mentions": repaired_mentions})}, "done_reason": "stop"},
        )

    captured = _install_mock_transport(monkeypatch, handler)
    trace: dict = {}
    res = await finalize_response_for_path(
        _unit_draft_json(claim, []),
        planned(source, query=query),
        generation_trace=trace,
    )

    assert len(captured) == 2
    assert res.outcome is AnswerOutcome.ANSWERED
    assert trace["lean_entity_mention_repair"]["status"] == "extracted"
    assert trace["lean_entity_audit"][0]["mentions"] == expected_audited


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("repaired_mentions", "expected_reason"),
    [
        ([["document"]], "invalid_entity_extraction"),
        ([["HarborGrid X4", "Atlantis Bureau"]], "off_claim_entity"),
    ],
)
async def test_entity_repair_negative_controls_fail_closed(
    monkeypatch,
    repaired_mentions: list[list[str]],
    expected_reason: str,
) -> None:
    _disable_prose_rendering(monkeypatch)
    source = "HarborGrid X4 daily inspection schedules run at 08:00."
    claim = "HarborGrid X4 operates daily."

    def handler(request: httpx.Request, body: dict) -> httpx.Response:
        required = set(body["format"].get("required", []))
        if "supported" in required:
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "supported": [True],
                                "absence_claims": [],
                                "entity_mentions": [["UnrelatedOutsideRegistry"]],
                            }
                        )
                    },
                    "done_reason": "stop",
                },
            )
        return httpx.Response(
            200,
            json={"message": {"content": json.dumps({"entity_mentions": repaired_mentions})}, "done_reason": "stop"},
        )

    _install_mock_transport(monkeypatch, handler)
    trace: dict = {}
    res = await finalize_response_for_path(
        _unit_draft_json(claim, []),
        planned(source, query="When does HarborGrid X4 operate?"),
        generation_trace=trace,
    )

    assert res.outcome is AnswerOutcome.SYSTEM_ERROR
    assert res.rejection_reason == "lean_support_review_failed"
    assert trace["lean_error"] == "entity_mention_repair_failed"
    assert trace["lean_error_code"] == "lean_review_malformed_response"
    assert trace["lean_entity_mention_repair"]["reason"] == expected_reason
    assert trace["lean_entity_mention_repair"]["status"] == "system_error"
