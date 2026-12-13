"""Synthetic unit and Argon-compliant E2E tests for Verified Prose Renderer:
- LEAN_BULLETED_ATOMIC_CLAIM_RELEVANCY_GAP
"""
from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace

import httpx
import pytest

from app.core import config as app_config
from app.services import grounded_answer
from app.services import lean_answer as lean
from app.services import verified_prose_renderer as prose
from app.services.answer_outcome import AnswerOutcome
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from tests.test_lean_answer import planned

_REAL_ASYNC_CLIENT = httpx.AsyncClient
_REAL_GET_SETTINGS = app_config.get_settings


def _mock_prose_http(monkeypatch, handler):
    captured: list[tuple[httpx.Request, dict]] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append((request, body))
        return handler(request, body)

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(respond), **kwargs),
    )
    return captured


def _prose_settings(**overrides):
    return SimpleNamespace(**{**_REAL_GET_SETTINGS().model_dump(), **overrides})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "lang", "source_bullets", "rendered_ok"),
    [
        (
            "What is the standby pressure of Coolant Valve V-4?",
            "en",
            "- Standby pressure is 18 bar under normal operating mode [1].\n- Relief valve opens at 25 bar [2].",
            "Coolant Valve V-4 maintains a standby pressure of 18 bar under normal operating mode [1], with the relief valve opening at 25 bar [2].",
        ),
        (
            "วาล์วระบายความร้อน V-4 มีแรงดันใช้งานปกติเท่าไร",
            "th",
            "- แรงดันใช้งานปกติอยู่ที่ 18 บาร์ [1]\n- วาล์วนิรภัยเปิดที่ 25 บาร์ [2]",
            "วาล์วระบายความร้อน V-4 มีแรงดันใช้งานปกติอยู่ที่ 18 บาร์ [1] และวาล์วนิรภัยจะเปิดทำงานที่ 25 บาร์ [2]",
        ),
    ],
)
async def test_render_verified_prose_applies_clean_thai_and_english_synthesis(
    monkeypatch, query: str, lang: str, source_bullets: str, rendered_ok: str
) -> None:
    settings_obj = _prose_settings(llm_model="qwen3.5:9b", ollama_num_ctx=12288)
    monkeypatch.setattr(prose, "get_settings", lambda: settings_obj)
    captured = _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": rendered_ok}}),
    )

    trace: dict = {}
    out = await prose.render_verified_prose(query, source_bullets, response_language=lang, trace=trace)

    assert out == rendered_ok
    assert len(captured) == 1
    req, req_body = captured[0]
    assert req.method == "POST"
    assert req.url.path.endswith("/api/chat")
    assert req_body["options"]["temperature"] == 0.0
    assert req_body["think"] is False
    assert trace["lean_prose_synthesis"]["status"] == "applied"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rendered_bad", "expected_reason"),
    [
        ("Coolant Valve V-4 runs at 18 bar and 99 bar maximum [1].", "fabricated_number"),
        ("Coolant Valve V-4 operates normally according to the manual [1].", "dropped_number"),
        ("Coolant Valve V-4 maintains 18 bar under normal operation [1] [2].", "citation_mismatch"),
        ("Coolant Valve V-4 maintains 18 bar under normal operation.", "citation_mismatch"),
    ],
)
async def test_render_verified_prose_falls_back_on_numeric_or_citation_drift(
    monkeypatch, rendered_bad: str, expected_reason: str
) -> None:
    query = "What is Coolant Valve V-4 standby pressure?"
    source_bullets = "- Standby pressure is 18 bar under normal operating mode [1]."
    settings_obj = _prose_settings()
    monkeypatch.setattr(prose, "get_settings", lambda: settings_obj)
    _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": rendered_bad}}),
    )

    trace: dict = {}
    out = await prose.render_verified_prose(query, source_bullets, response_language="en", trace=trace)

    assert out == source_bullets
    assert trace["lean_prose_synthesis"]["status"] == "fallback"
    assert trace["lean_prose_synthesis"]["reason"] == expected_reason


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["http_500", "timeout"])
async def test_render_verified_prose_falls_back_on_http_or_timeout(monkeypatch, mode: str) -> None:
    query = "What is Coolant Valve V-4 standby pressure?"
    source_bullets = "- Standby pressure is 18 bar under normal operating mode [1]."
    settings_obj = _prose_settings()
    monkeypatch.setattr(prose, "get_settings", lambda: settings_obj)

    def fail_handler(_req, _body):
        if mode == "timeout":
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(500, json={"error": "server error"})

    _mock_prose_http(monkeypatch, fail_handler)
    trace: dict = {}
    out = await prose.render_verified_prose(query, source_bullets, response_language="en", trace=trace)

    assert out == source_bullets
    assert trace["lean_prose_synthesis"]["status"] == "fallback"
    assert trace["lean_prose_synthesis"]["reason"] == ("timeout" if mode == "timeout" else "http_error")


@pytest.mark.asyncio
@pytest.mark.parametrize("enable_prose", [False, True])
async def test_finalize_response_for_path_honors_prose_flag_and_preserves_notices(
    monkeypatch, enable_prose: bool
) -> None:
    source = "Hydraulic Press Spec\n\nMaximum clamping force is 240 kN during pressing."
    query = "What is the maximum clamping force of the hydraulic press?"
    base = planned(source, query=query)
    spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORD,
        operation="extract",
        cardinality="one",
        requested_fields=(RequestedField("force", "Maximum clamping force", True),),
        scope={"subject": "hydraulic press"},
        allow_partial=False,
        response_language="en",
    )
    p = replace(
        base,
        plan=replace(base.plan, standalone_query=query, answer_spec=spec),
        rag_result=replace(base.rag_result, coverage_mode="bounded_summary"),
    )
    draft_payload = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {
                "text": "Maximum clamping force is 240 kN during pressing.",
                "spans": ["s1.b2"],
                "entities": [],
            }
        ],
    }
    review_payload = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [[]],
        "field_support": {"force": [1]},
        "auxiliary_claims": [],
    }
    rendered_answer = "The hydraulic press achieves a maximum clamping force of 240 kN during pressing [1]."

    settings_obj = _prose_settings(rag_lean_prose_synthesis=enable_prose, llm_model="qwen3.5:9b")
    monkeypatch.setattr(lean, "get_settings", lambda: settings_obj)
    monkeypatch.setattr(grounded_answer, "get_settings", lambda: settings_obj)
    monkeypatch.setattr(prose, "get_settings", lambda: settings_obj)

    lean_responses = [
        {"message": {"content": json.dumps(draft_payload)}, "done": True, "done_reason": "stop"},
        {"message": {"content": json.dumps(review_payload)}, "done": True, "done_reason": "stop"},
    ]
    all_captured = _mock_prose_http(
        monkeypatch,
        lambda _req, body: httpx.Response(
            200,
            json=(
                {"message": {"content": rendered_answer}}
                if "Rewrite ONLY the provided verified claims" in body["messages"][0]["content"]
                else lean_responses.pop(0)
            ),
        ),
    )

    trace: dict = {}
    raw = await lean.generate_lean_response(p, trace=trace)
    out = await grounded_answer.finalize_response_for_path(raw, p, generation_trace=trace)

    prose_calls = [
        body for _req, body in all_captured
        if "Rewrite ONLY the provided verified claims" in body["messages"][0]["content"]
    ]
    assert len(all_captured) == (3 if enable_prose else 2)
    assert out.outcome == AnswerOutcome.PARTIAL
    assert any(n.code == "partial_answer_limitation" for n in out.system_notices)
    if enable_prose:
        assert len(prose_calls) == 1
        assert out.answer == rendered_answer
        assert trace["lean_prose_synthesis"]["status"] == "applied"
    else:
        assert len(prose_calls) == 0
        assert out.answer.startswith("- Maximum clamping force is 240 kN")


@pytest.mark.parametrize(
    ("query", "lang", "source_bullets", "rendered", "expected_ok", "expected_reason"),
    [
        (
            "What is the standby pressure of Coolant Valve V-4?",
            "en",
            "- Standby pressure is 18 bar under normal operating mode [1].",
            "What is the standby pressure of Coolant Valve V-4?\n\nCoolant Valve V-4 maintains 18 bar [1].",
            False,
            "question_echo",
        ),
        (
            "วาล์วระบายความร้อน V-4 มีแรงดันใช้งานปกติเท่าไร?",
            "th",
            "- แรงดันใช้งานปกติอยู่ที่ 18 บาร์ [1]",
            "คำถาม: วาล์วระบายความร้อน V-4 มีแรงดันใช้งานปกติเท่าไร?\n\nวาล์วระบายความร้อน V-4 มีแรงดันใช้งานปกติ 18 บาร์ [1]",
            False,
            "question_echo",
        ),
        (
            "What is the standby pressure of Coolant Valve V-4?",
            "en",
            "- Standby pressure is 18 bar under normal operating mode [1].",
            "What is the standby pressure of Coolant Valve V-4? Coolant Valve V-4 maintains 18 bar [1].",
            False,
            "question_echo",
        ),
        (
            "What is the standby pressure of Coolant Valve V-4?",
            "en",
            "- Standby pressure is 18 bar under normal operating mode [1].",
            "Coolant Valve V-4 maintains a standby pressure of 18 bar under normal operating mode [1].",
            True,
            "ok",
        ),
        (
            "วาล์วระบายความร้อน V-4 มีแรงดันใช้งานปกติเท่าไร?",
            "th",
            "- แรงดันใช้งานปกติอยู่ที่ 18 บาร์ [1]",
            "วาล์วระบายความร้อน V-4 มีแรงดันใช้งานปกติอยู่ที่ 18 บาร์ [1]",
            True,
            "ok",
        ),
    ],
)
def test_validate_rendered_prose_rejects_question_echo_and_allows_declarative_openings(
    query: str,
    lang: str,
    source_bullets: str,
    rendered: str,
    expected_ok: bool,
    expected_reason: str,
) -> None:
    ok, reason = prose.validate_rendered_prose(
        query,
        source_bullets,
        rendered,
        response_language=lang,
    )
    assert ok is expected_ok
    assert reason == expected_reason


@pytest.mark.asyncio
async def test_render_verified_prose_strips_standalone_question_echo_and_falls_back_on_inline_echo(
    monkeypatch,
) -> None:
    query = "What is the standby pressure of Coolant Valve V-4?"
    source_bullets = "- Standby pressure is 18 bar under normal operating mode [1]."
    settings_obj = _prose_settings(llm_model="qwen3.5:9b", ollama_num_ctx=12288)
    monkeypatch.setattr(prose, "get_settings", lambda: settings_obj)

    standalone_echo_reply = (
        "What is the standby pressure of Coolant Valve V-4?\n\n"
        "Coolant Valve V-4 maintains a standby pressure of 18 bar under normal operating mode [1]."
    )
    captured_standalone = _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": standalone_echo_reply}}),
    )
    trace_stripped: dict = {}
    out_stripped = await prose.render_verified_prose(
        query, source_bullets, response_language="en", trace=trace_stripped
    )

    assert out_stripped == (
        "Coolant Valve V-4 maintains a standby pressure of 18 bar under normal operating mode [1]."
    )
    assert trace_stripped["lean_prose_synthesis"]["status"] == "applied"
    assert trace_stripped["lean_prose_synthesis"]["stripped_question_echo"] is True
    assert "Never repeat, quote, or restate the user's question" in captured_standalone[0][1]["messages"][0]["content"]

    inline_echo_reply = (
        "What is the standby pressure of Coolant Valve V-4? "
        "Coolant Valve V-4 maintains a standby pressure of 18 bar under normal operating mode [1]."
    )
    _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": inline_echo_reply}}),
    )
    trace_inline: dict = {}
    out_inline = await prose.render_verified_prose(
        query, source_bullets, response_language="en", trace=trace_inline
    )

    assert out_inline == source_bullets
    assert trace_inline["lean_prose_synthesis"]["status"] == "fallback"
    assert trace_inline["lean_prose_synthesis"]["reason"] == "question_echo"


@pytest.mark.asyncio
async def test_render_verified_prose_canonicalizes_grouped_citations_and_allows_brief_thai_terms(
    monkeypatch,
) -> None:
    query = "What are the standby and relief valve pressures of Coolant Valve V-4?"
    source_bullets = (
        "- Standby pressure is 18 bar under normal operating mode [1].\n"
        "- Relief valve opens at 25 bar [2]."
    )
    settings_obj = _prose_settings(llm_model="qwen3.5:9b", ollama_num_ctx=12288)
    monkeypatch.setattr(prose, "get_settings", lambda: settings_obj)

    grouped_reply = (
        "Coolant Valve V-4 operates at a standby pressure of 18 bar and opens its relief valve "
        "(วาล์วนิรภัย) at 25 bar [1, 2]."
    )
    _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": grouped_reply}}),
    )
    trace_ok: dict = {}
    out_ok = await prose.render_verified_prose(
        query, source_bullets, response_language="en", trace=trace_ok
    )

    assert out_ok == (
        "Coolant Valve V-4 operates at a standby pressure of 18 bar and opens its relief valve "
        "(วาล์วนิรภัย) at 25 bar [1] [2]."
    )
    assert trace_ok["lean_prose_synthesis"]["status"] == "applied"

    bad_grouped_reply = (
        "Coolant Valve V-4 operates at a standby pressure of 18 bar and opens its relief valve at 25 bar [1, 3]."
    )
    _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": bad_grouped_reply}}),
    )
    trace_bad_cite: dict = {}
    out_bad_cite = await prose.render_verified_prose(
        query, source_bullets, response_language="en", trace=trace_bad_cite
    )

    assert out_bad_cite == source_bullets
    assert trace_bad_cite["lean_prose_synthesis"]["status"] == "fallback"
    assert trace_bad_cite["lean_prose_synthesis"]["reason"] == "citation_mismatch"

    thai_dominant_reply = "วาล์วระบายความร้อนมีแรงดันใช้งาน 18 บาร์ และเปิดที่ 25 บาร์ [1] [2]"
    _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": thai_dominant_reply}}),
    )
    trace_lang: dict = {}
    out_lang = await prose.render_verified_prose(
        query, source_bullets, response_language="en", trace=trace_lang
    )

    assert out_lang == source_bullets
    assert trace_lang["lean_prose_synthesis"]["status"] == "fallback"
    assert trace_lang["lean_prose_synthesis"]["reason"] == "language_mismatch"


@pytest.mark.asyncio
async def test_render_verified_prose_normalizes_decimals_citation_ranges_and_sends_citation_checklist(
    monkeypatch,
) -> None:
    query = "What are the setpoint values and operating years for Coolant Valve V-4?"
    source_bullets = (
        "- Setpoint is 1.00 bar during standby [1].\n"
        "- Warmup hold is 05 minutes [2].\n"
        "- Inspection record covers [2020-2024] logs [3]."
    )
    settings_obj = _prose_settings(llm_model="qwen3.5:9b", ollama_num_ctx=12288)
    monkeypatch.setattr(prose, "get_settings", lambda: settings_obj)

    range_and_decimal_reply = (
        "Coolant Valve V-4 uses a 1 bar standby setpoint with a 5-minute warmup hold, "
        "and its inspection record covers [2020-2024] logs [1-3]."
    )
    captured = _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": range_and_decimal_reply}}),
    )
    trace_ok: dict = {}
    out_ok = await prose.render_verified_prose(
        query, source_bullets, response_language="en", trace=trace_ok
    )

    assert len(captured) == 1
    assert "Required citation markers (preserve all): [1] [2] [3]" in captured[0][1]["messages"][1]["content"]
    assert out_ok == (
        "Coolant Valve V-4 uses a 1 bar standby setpoint with a 5-minute warmup hold, "
        "and its inspection record covers [2020-2024] logs [1] [2] [3]."
    )
    assert trace_ok["lean_prose_synthesis"]["status"] == "applied"

    semicolon_reply = (
        "Coolant Valve V-4 uses a 1.0 bar standby setpoint with a 5-minute warmup [1; 2], "
        "covering [2020-2024] logs [3]."
    )
    _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": semicolon_reply}}),
    )
    trace_semi: dict = {}
    out_semi = await prose.render_verified_prose(
        query, source_bullets, response_language="en", trace=trace_semi
    )

    assert out_semi.endswith("[1] [2], covering [2020-2024] logs [3].")
    assert trace_semi["lean_prose_synthesis"]["status"] == "applied"

    numeric_drift_reply = (
        "Coolant Valve V-4 uses a 2 bar standby setpoint with a 5-minute warmup hold, "
        "covering [2020-2024] logs [1-3]."
    )
    _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": numeric_drift_reply}}),
    )
    trace_bad: dict = {}
    out_bad = await prose.render_verified_prose(
        query, source_bullets, response_language="en", trace=trace_bad
    )

    assert out_bad == source_bullets
    assert trace_bad["lean_prose_synthesis"]["status"] == "fallback"
    assert trace_bad["lean_prose_synthesis"]["reason"] == "fabricated_number"


@pytest.mark.asyncio
async def test_render_verified_prose_expands_mixed_grouped_ranges_and_keeps_completeness_prompt(
    monkeypatch,
) -> None:
    assert "without omitting any supported detail" in prose._PROSE_SYSTEM_PROMPT

    query = "What are all operating limits and inspection years for Coolant Valve V-4?"
    source_bullets = (
        "- Standby pressure is 18 bar [1].\n"
        "- Relief valve opens at 25 bar [2].\n"
        "- Warmup hold is 5 minutes [3].\n"
        "- Inspection record covers [2020-2024] logs [4]."
    )
    settings_obj = _prose_settings(llm_model="qwen3.5:9b", ollama_num_ctx=12288)
    monkeypatch.setattr(prose, "get_settings", lambda: settings_obj)

    mixed_reply = (
        "Coolant Valve V-4 has a 18 bar standby pressure, 25 bar relief limit, "
        "5 minutes warmup hold, and [2020-2024] logs [1, 2-4]."
    )
    _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": mixed_reply}}),
    )
    trace: dict = {}
    out = await prose.render_verified_prose(
        query, source_bullets, response_language="en", trace=trace
    )

    assert out == (
        "Coolant Valve V-4 has a 18 bar standby pressure, 25 bar relief limit, "
        "5 minutes warmup hold, and [2020-2024] logs [1] [2] [3] [4]."
    )
    assert trace["lean_prose_synthesis"]["status"] == "applied"


@pytest.mark.asyncio
async def test_render_verified_prose_retries_once_on_citation_mismatch_and_recovers(
    monkeypatch,
) -> None:
    query = "What are the standby and relief valve pressures of Coolant Valve V-4?"
    source_bullets = (
        "- Standby pressure is 18 bar under normal operating mode [1].\n"
        "- Relief valve opens at 25 bar [2]."
    )
    settings_obj = _prose_settings(llm_model="qwen3.5:9b", ollama_num_ctx=12288)
    monkeypatch.setattr(prose, "get_settings", lambda: settings_obj)

    replies = [
        "Coolant Valve V-4 maintains a standby pressure of 18 bar and opens its relief valve at 25 bar [1].",
        "Coolant Valve V-4 maintains a standby pressure of 18 bar [1] and opens its relief valve at 25 bar [2].",
    ]
    captured = _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": replies.pop(0)}}),
    )

    trace: dict = {}
    out = await prose.render_verified_prose(
        query, source_bullets, response_language="en", trace=trace
    )

    assert len(captured) == 2
    assert "[2]" in captured[1][1]["messages"][-1]["content"]
    assert out == (
        "Coolant Valve V-4 maintains a standby pressure of 18 bar [1] and opens its relief valve at 25 bar [2]."
    )
    assert trace["lean_prose_synthesis"]["status"] == "applied"
    assert trace["lean_prose_synthesis"]["retried"] is True
    assert trace["lean_prose_synthesis"]["initial_reason"] == "citation_mismatch"


@pytest.mark.asyncio
async def test_render_verified_prose_retries_once_on_dropped_number_and_recovers(
    monkeypatch,
) -> None:
    query = "What are the standby and relief valve pressures of Coolant Valve V-4?"
    source_bullets = (
        "- Standby pressure is 18 bar under normal operating mode [1].\n"
        "- Relief valve opens at 25 bar [2]."
    )
    settings_obj = _prose_settings(llm_model="qwen3.5:9b", ollama_num_ctx=12288)
    monkeypatch.setattr(prose, "get_settings", lambda: settings_obj)

    replies = [
        "Coolant Valve V-4 maintains a standby pressure of 18 bar [1] and opens its relief valve under high pressure [2].",
        "Coolant Valve V-4 maintains a standby pressure of 18 bar [1] and opens its relief valve at 25 bar [2].",
    ]
    captured = _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": replies.pop(0)}}),
    )

    trace: dict = {}
    out = await prose.render_verified_prose(
        query, source_bullets, response_language="en", trace=trace
    )

    assert len(captured) == 2
    assert "25" in captured[1][1]["messages"][-1]["content"]
    assert trace["lean_prose_synthesis"]["status"] == "applied"
    assert trace["lean_prose_synthesis"]["retried"] is True
    assert trace["lean_prose_synthesis"]["initial_reason"] == "dropped_number"


@pytest.mark.asyncio
async def test_render_verified_prose_does_not_retry_fabricated_number_and_caps_retry_at_one(
    monkeypatch,
) -> None:
    query = "What are the standby and relief valve pressures of Coolant Valve V-4?"
    source_bullets = (
        "- Standby pressure is 18 bar under normal operating mode [1].\n"
        "- Relief valve opens at 25 bar [2]."
    )
    settings_obj = _prose_settings(llm_model="qwen3.5:9b", ollama_num_ctx=12288)
    monkeypatch.setattr(prose, "get_settings", lambda: settings_obj)

    fab_reply = "Coolant Valve V-4 runs at 18 bar [1] and 99 bar maximum [2]."
    captured_fab = _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": fab_reply}}),
    )
    trace_fab: dict = {}
    out_fab = await prose.render_verified_prose(
        query, source_bullets, response_language="en", trace=trace_fab
    )

    assert len(captured_fab) == 1
    assert out_fab == source_bullets
    assert trace_fab["lean_prose_synthesis"]["status"] == "fallback"
    assert trace_fab["lean_prose_synthesis"]["reason"] == "fabricated_number"
    assert "retried" not in trace_fab["lean_prose_synthesis"]

    bad_cite_replies = [
        "Coolant Valve V-4 maintains 18 bar [1] and opens relief at 25 bar.",
        "Coolant Valve V-4 maintains 18 bar [1] and opens relief at 25 bar.",
    ]
    captured_cap = _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(
            200, json={"message": {"content": bad_cite_replies.pop(0)}}
        ),
    )
    trace_cap: dict = {}
    out_cap = await prose.render_verified_prose(
        query, source_bullets, response_language="en", trace=trace_cap
    )

    assert len(captured_cap) == 2
    assert out_cap == source_bullets
    assert trace_cap["lean_prose_synthesis"]["status"] == "fallback"
    assert trace_cap["lean_prose_synthesis"]["reason"] == "citation_mismatch"
    assert trace_cap["lean_prose_synthesis"]["retried"] is True


@pytest.mark.asyncio
async def test_render_verified_prose_normalizes_fullwidth_thai_digit_and_labelled_citations(
    monkeypatch,
) -> None:
    assert "(explicitly naming the subject and requested aspect)" in prose._PROSE_SYSTEM_PROMPT
    assert "without omitting any supported detail" in prose._PROSE_SYSTEM_PROMPT

    query = "What are the standby limits and inspection logs for Coolant Valve V-4?"
    source_bullets = (
        "- Standby pressure is 18 bar during normal operation [1].\n"
        "- Inspection record covers [2020-2024] logs [2]."
    )
    settings_obj = _prose_settings(llm_model="qwen3.5:9b", ollama_num_ctx=12288)
    monkeypatch.setattr(prose, "get_settings", lambda: settings_obj)

    unicode_and_labelled_reply = (
        "Coolant Valve V-4 standby pressure is 18 bar [Source 1] 【๑】, "
        "with [2020-2024] inspection logs [ 2 ] [แหล่งที่มา ๒]."
    )
    captured = _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": unicode_and_labelled_reply}}),
    )

    trace: dict = {}
    out = await prose.render_verified_prose(
        query, source_bullets, response_language="en", trace=trace
    )

    assert len(captured) == 1
    assert out == (
        "Coolant Valve V-4 standby pressure is 18 bar [1] [1], "
        "with [2020-2024] inspection logs [2] [2]."
    )
    assert trace["lean_prose_synthesis"]["status"] == "applied"


@pytest.mark.asyncio
async def test_render_verified_prose_retries_shared_single_source_over_incremented_citation_and_recovers(
    monkeypatch,
) -> None:
    query = "What are the standby and relief valve pressures of Coolant Valve V-4?"
    source_bullets = (
        "- Standby pressure is 18 bar under normal operating mode [1].\n"
        "- Relief valve opens at 25 bar [1]."
    )
    settings_obj = _prose_settings(llm_model="qwen3.5:9b", ollama_num_ctx=12288)
    monkeypatch.setattr(prose, "get_settings", lambda: settings_obj)

    replies = [
        "Coolant Valve V-4 standby pressure is 18 bar [1] and its relief valve opens at 25 bar [2].",
        "Coolant Valve V-4 standby pressure is 18 bar [1] and its relief valve opens at 25 bar [1].",
    ]
    captured = _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": replies.pop(0)}}),
    )

    trace: dict = {}
    out = await prose.render_verified_prose(
        query, source_bullets, response_language="en", trace=trace
    )

    assert len(captured) == 2
    retry_user_prompt = captured[1][1]["messages"][-1]["content"]
    assert "Required citation markers: [1]." in retry_user_prompt
    assert "Remove unauthorized citation markers: [2]." in retry_user_prompt
    assert "Reuse the exact required markers" in retry_user_prompt
    assert out == (
        "Coolant Valve V-4 standby pressure is 18 bar [1] and its relief valve opens at 25 bar [1]."
    )
    assert trace["lean_prose_synthesis"]["status"] == "applied"
    assert trace["lean_prose_synthesis"]["retried"] is True
    assert trace["lean_prose_synthesis"]["initial_reason"] == "citation_mismatch"


@pytest.mark.asyncio
@pytest.mark.parametrize(("configured_timeout", "expected_timeout"), [(120.0, 90.0), (45.0, 45.0)])
async def test_render_verified_prose_uses_90s_timeout_ceiling(
    monkeypatch, configured_timeout: float, expected_timeout: float
) -> None:
    query = "What is the standby pressure of Coolant Valve V-4?"
    source_bullets = "- Standby pressure is 18 bar under normal operating mode [1]."
    settings_obj = _prose_settings(
        llm_model="qwen3.5:9b",
        ollama_num_ctx=12288,
        rag_lean_timeout_seconds=configured_timeout,
    )
    monkeypatch.setattr(prose, "get_settings", lambda: settings_obj)

    seen_timeouts: list[float] = []

    async def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": "Coolant Valve V-4 standby pressure is 18 bar under normal operating mode [1]."
                }
            },
        )

    def client_factory(**kwargs):
        seen_timeouts.append(kwargs.get("timeout"))
        return _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)
    trace: dict = {}
    out = await prose.render_verified_prose(
        query, source_bullets, response_language="en", trace=trace
    )

    assert seen_timeouts == [expected_timeout]
    assert out == "Coolant Valve V-4 standby pressure is 18 bar under normal operating mode [1]."
    assert trace["lean_prose_synthesis"]["status"] == "applied"


@pytest.mark.parametrize(
    ("query", "source", "bad_prose", "lang", "expected_ok"),
    [
        (
            "เปรียบเทียบมาตรการควบคุมอุณหภูมิระหว่างคู่มือท่าเรือกับคู่มือเรือนกระจก",
            "- ทั้งสองฉบับกำหนดให้ตรวจวาล์วทุกวัน [1]\n- ทั้งสองฉบับกำหนดเพดานความดัน 25 บาร์ [2]",
            "คู่มือทั้งสองฉบับมีลักษณะคล้ายคลึงกันในทุกด้าน [1] โดยตรวจวาล์วทุกวันและเพดาน 25 บาร์ [2]",
            "th",
            False,
        ),
        (
            "Compare HarborGrid Charter and Greenhouse Code.",
            "- Both charters inspect valves daily at 25 bar [1].",
            "The two charters are similar in all aspects regarding daily 25 bar valve checks [1].",
            "en",
            False,
        ),
        (
            "Compare HarborGrid Charter and Greenhouse Code.",
            "- Both charters are identical in all aspects of 25 bar valve inspection [1].",
            "Both charters are identical in all aspects of 25 bar valve inspection [1].",
            "en",
            True,
        ),
    ],
)
def test_validate_rendered_prose_rejects_ungrounded_absolutist_generalizations(
    query: str, source: str, bad_prose: str, lang: str, expected_ok: bool
) -> None:
    ok, reason = prose.validate_rendered_prose(
        query, source, bad_prose, response_language=lang
    )
    assert ok is expected_ok
    assert reason == ("ok" if expected_ok else "unsupported_generalization")


def test_consolidate_repeated_list_citations_collapses_spam_while_preserving_distinct_clusters() -> None:
    spam_th = (
        "ทั้งสองฉบับกำหนดสิทธิ ก [1] [5] [6], สิทธิ ข [1] [5] [6], "
        "และสิทธิ ค [1] [5] [6] ไว้ให้รับทราบ"
    )
    assert prose._consolidate_repeated_list_citations(spam_th) == (
        "ทั้งสองฉบับกำหนดสิทธิ ก, สิทธิ ข, และสิทธิ ค [1] [5] [6] ไว้ให้รับทราบ"
    )

    mixed = "ตรวจวาล์ว [1] [2], ตรวจพัดลม [1] [5] [6], ตรวจท่อ [1] [5] [6], และตรวจถัง [3]"
    assert prose._consolidate_repeated_list_citations(mixed) == (
        "ตรวจวาล์ว [1] [2], ตรวจพัดลม, ตรวจท่อ [1] [5] [6], และตรวจถัง [3]"
    )

    single_run = "Item A [1], Item B [1], Item C [1]"
    assert prose._consolidate_repeated_list_citations(single_run) == "Item A, Item B, Item C [1]"

    two_distinct = "Item A [1], Item B [2]"
    assert prose._consolidate_repeated_list_citations(two_distinct) == "Item A [1], Item B [2]"


@pytest.mark.asyncio
async def test_render_verified_prose_forwards_partial_limitation_and_cleans_citation_spam(
    monkeypatch,
) -> None:
    query = "เปรียบเทียบมาตรการท่าเรือกับเรือนกระจก"
    source_bullets = (
        "- ทั้งสองฉบับกำหนดให้ตรวจวาล์ว [1] [2]\n"
        "- ทั้งสองฉบับกำหนดให้ตรวจแรงดัน [1] [2]"
    )
    settings_obj = _prose_settings(llm_model="qwen3.5:9b", ollama_num_ctx=12288)
    monkeypatch.setattr(prose, "get_settings", lambda: settings_obj)

    model_spam = (
        "ทั้งสองฉบับกำหนดมาตรการตรวจวาล์ว [1] [2], การตรวจแรงดัน [1] [2], "
        "และการบันทึกผล [1] [2] ไว้ชัดเจน"
    )
    captured = _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": model_spam}}),
    )

    trace: dict = {}
    limitation = "ข้อจำกัดของข้อมูล: ยังยืนยันข้อมูลเกี่ยวกับ จุดที่ต่างกัน ไม่ได้"
    out = await prose.render_verified_prose(
        query,
        source_bullets,
        response_language="th",
        partial_limitation=limitation,
        trace=trace,
    )

    assert len(captured) == 1
    req_body = captured[0][1]
    assert req_body["options"]["temperature"] == 0.0
    assert limitation in req_body["messages"][1]["content"]
    assert out == "ทั้งสองฉบับกำหนดมาตรการตรวจวาล์ว, การตรวจแรงดัน, และการบันทึกผล [1] [2] ไว้ชัดเจน"
    assert trace["lean_prose_synthesis"]["status"] == "applied"


def test_clean_markdown_and_intro_citations_strips_redundant_intro_cluster_and_normalizes_bullets() -> None:
    raw = (
        "สิทธิภายใต้เอกสารทั้งสองฉบับมีจุดคล้ายกันดังต่อไปนี้ [1] [2] [3]:\n\n"
        "*   **หัวข้อแรก:** รายละเอียดจากเอกสารแรก [1] [2]\n"
        "*   **หัวข้อสอง:** รายละเอียดจากเอกสารสอง [3]"
    )
    cleaned = prose._clean_markdown_and_intro_citations(raw)
    assert cleaned == (
        "สิทธิภายใต้เอกสารทั้งสองฉบับมีจุดคล้ายกันดังต่อไปนี้:\n\n"
        "- **หัวข้อแรก:** รายละเอียดจากเอกสารแรก [1] [2]\n"
        "- **หัวข้อสอง:** รายละเอียดจากเอกสารสอง [3]"
    )

    # Do NOT strip an intro citation if one of its numbers is absent from body bullets
    unlisted = (
        "ประเด็นต่อไปนี้ [1] [2] [3]:\n"
        "- จุดแรก [1]\n"
        "- จุดสอง [2]"
    )
    assert prose._clean_markdown_and_intro_citations(unlisted) == (
        "ประเด็นต่อไปนี้ [1] [2] [3]:\n"
        "- จุดแรก [1]\n"
        "- จุดสอง [2]"
    )


@pytest.mark.asyncio
async def test_render_verified_prose_forwards_source_documents_and_field_groups(
    monkeypatch,
) -> None:
    query = "Compare HarborGrid Charter and Greenhouse Code."
    source_bullets = (
        "- HarborGrid Charter and Greenhouse Code both require daily valve checks [1] [2]\n"
        "- Greenhouse Code specifies Hotline 555 for escalation [2]"
    )
    settings_obj = _prose_settings(llm_model="qwen3.5:9b", ollama_num_ctx=12288)
    monkeypatch.setattr(prose, "get_settings", lambda: settings_obj)

    model_reply = (
        "### Similarities\n"
        "- **Daily checks:** HarborGrid Charter and Greenhouse Code both require daily valve checks [1] [2]\n\n"
        "### Differences\n"
        "- **Escalation:** Greenhouse Code specifies Hotline 555 for escalation [2]"
    )
    captured = _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": model_reply}}),
    )

    trace: dict = {}
    out = await prose.render_verified_prose(
        query,
        source_bullets,
        response_language="en",
        source_documents=("[1] harborgrid-charter.pdf", "[2] greenhouse-code.pdf"),
        field_groups=(("Similarities", (1,)), ("Differences", (2,))),
        trace=trace,
    )

    assert len(captured) == 1
    sys_msg = captured[0][1]["messages"][0]["content"]
    user_msg = captured[0][1]["messages"][1]["content"]
    assert "6. For multi-document comparisons" in sys_msg
    assert "Source documents:\n[1] harborgrid-charter.pdf\n[2] greenhouse-code.pdf" in user_msg
    assert "Claim grouping (organize sections by these labels):\n- Similarities: claims 1\n- Differences: claims 2" in user_msg
    assert "### Similarities" in out and "### Differences" in out
    assert trace["lean_prose_synthesis"]["status"] == "applied"

    # Standard non-comparison calls preserve the lean 5-rule prompt without comparison rules 6-10
    std_captured = _mock_prose_http(
        monkeypatch,
        lambda _req, _body: httpx.Response(200, json={"message": {"content": "Valve checks happen daily [1]."}}),
    )
    await prose.render_verified_prose(
        "When do valve checks happen?",
        "- Valve checks happen daily [1].",
        response_language="en",
        trace={},
    )
    assert "6. For multi-document comparisons" not in std_captured[0][1]["messages"][0]["content"]
