"""Synthetic context-budget and runtime-diagnostic regressions."""
import json
from types import SimpleNamespace

import httpx
import pytest

from app.services import lean_answer as lean
from tests.test_lean_answer import planned, draft

THAI = ("ก่อนเริ่มใช้งานเครื่องปั๊มน้ำทุกครั้ง ให้ตรวจสอบระดับน้ำมันหล่อลื่นและแรงดันในระบบท่อ "
        "หากพบว่าแรงดันต่ำกว่าค่าที่กำหนดให้หยุดเครื่องทันทีและแจ้งเจ้าหน้าที่ซ่อมบำรุงประจำอาคาร ")
ENGLISH = ("Before each use of the water pump, check the lubricant level and the pipe pressure. "
           "If the pressure is below the specified value, stop the machine and notify maintenance. ")
TABLE = "| ฝ่าย | 2566 | 2567 | 2568 |\n| บริการ | 1,463.75 | 1,520.10 | 1,610.42 |\n| ขาย | 980.00 | 1,015.33 | 1,102.97 |\n"
THAI_DIGITS = "งบประมาณปี ๒๕๖๗ จำนวน ๑,๒๐๐,๐๐๐ บาท ระยะเวลา ๑๘๐ วัน "


def repeat(text, size):
    return (text * (size // len(text) + 1))[:size]


def test_normal_thai_context_keeps_at_least_three_whole_parents(monkeypatch):
    monkeypatch.setattr(lean, "get_settings", lambda: SimpleNamespace(ollama_num_ctx=8192, rag_lean_output_tokens=1536))
    bounded = lean.prepare_lean_context(planned(*([repeat(THAI, 1500)] * 5)))
    assert len(bounded.rag_result.parent_chunks) >= 3
    assert all(len(parent.text) == 1500 for parent in bounded.rag_result.parent_chunks)


@pytest.mark.parametrize("text,measured", [(repeat(THAI, 1500), 337), (repeat(ENGLISH, 1500), 300),
    (repeat(TABLE, 1500), 1167), (repeat(THAI_DIGITS, 600), 464)],
    ids=["thai", "english", "numeric-table", "thai-digits"])
def test_estimator_covers_handoff_measurements_without_byte_inflation(text, measured):
    assert hasattr(lean, "estimate_tokens")
    assert measured <= lean.estimate_tokens(text) <= measured * 2


def test_budget_omissions_have_separate_source_identity(monkeypatch):
    monkeypatch.setattr(lean, "get_settings", lambda: SimpleNamespace(ollama_num_ctx=8192, rag_lean_output_tokens=1536))
    bounded = lean.prepare_lean_context(planned("Pump capacity is 2 litres.", "ข้อมูลประกอบ " * 4000))
    assert [parent.id for parent in bounded.rag_result.parent_chunks] == ["p0"]
    assert bounded.rag_result.coverage_mode is None
    assert bounded.rag_result.context_omitted_parent_ids == ("p1",)


@pytest.mark.asyncio
async def test_generation_records_model_and_actual_token_counts(monkeypatch):
    source = "Pump capacity is 2 litres."
    # Match the server-owned generation schema; legacy finalizer fixtures keep
    # their optional span IDs for compatibility coverage.
    payload = json.loads(draft(source, source))
    payload["evidence"][0]["span_id"] = "s1.b1"
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={
        "message": {"content": json.dumps(payload)}, "prompt_eval_count": 75, "eval_count": 42})))
    monkeypatch.setattr(lean.httpx, "AsyncClient", lambda **kwargs: client)
    trace = {}
    assert await lean.generate_lean_response(planned(source), trace=trace)
    entry = trace["lean_ollama"][0]
    assert entry["stage"] == "generation"
    assert entry["prompt_eval_count"] == 75 and entry["eval_count"] == 42
    assert entry["estimated_prompt_tokens"] >= 75
    assert entry["model"] and entry["num_ctx"] > 0


@pytest.mark.parametrize(
    "payload,measured",
    [
        (
            json.dumps(
                [{"evidence": i, "source": (i % 5) + 1, "span_id": f"s{(i % 5) + 1}.b{(i % 13) + 1}"} for i in range(1, 65)],
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            1166,
        ),
        (
            json.dumps(
                [{"evidence": i, "source": (i % 5) + 1, "span_id": f"s{(i % 5) + 1}.b{(i % 13) + 1}"} for i in range(1, 65)],
                ensure_ascii=False,
            ),
            1549,
        ),
    ],
    ids=["json-compact", "json-spaced"],
)
def test_estimator_covers_json_reference_inventory_without_delimiter_inflation(payload, measured):
    est = lean.estimate_tokens(payload)
    assert measured <= est <= measured * 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lang,unit_template,claim_text,query",
    [
        (
            "en",
            "Harbor berth rule {n}: crane rails stay locked during wind alerts above 25 knots.",
            "Harbor crane rails stay locked during wind alerts above 25 knots.",
            "When do harbor crane rails stay locked?",
        ),
        (
            "th",
            "ระเบียบโรงเรือนข้อ {n}: การตรวจสอบระดับน้ำในรางเพาะชำต้องบันทึกทุกเช้าเวลาแปดนาฬิกา",
            "การตรวจสอบระดับน้ำในรางเพาะชำต้องบันทึกทุกเช้าเวลาแปดนาฬิกา",
            "ต้องบันทึกระดับน้ำในรางเพาะชำเมื่อใด",
        ),
    ],
    ids=["en-64-spans", "th-64-spans"],
)
async def test_e2e_64_unit_draft_fits_review_under_12k_ctx_and_true_overflow_fails_closed(
    monkeypatch, lang, unit_template, claim_text, query
):
    """REVIEW_JSON_TOKEN_OVERESTIMATE: 64-unit drafts fit 12288 review budget without dropping grounding."""
    from dataclasses import replace
    from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField

    blocks = [unit_template.format(n=i) for i in range(1, 65)]
    sources = ["\n\n".join(blocks[i * 13:(i + 1) * 13]) for i in range(5)]
    base = planned(*sources, query=query)
    spec = AnswerSpecification(
        AnswerShape.SCALAR,
        operation="extract",
        allow_partial=False,
        requested_fields=(RequestedField("rule", "Applicable rule", required=True),),
        response_language=lang,
    )
    p = replace(base, plan=replace(base.plan, answer_spec=spec))
    span_ids = [f"s{s}.b{b}" for s in range(1, 6) for b in range(1, 14)][:64]
    draft_json = json.dumps(
        {
            "status": "answered",
            "missing_fields": [],
            "claims": [{"text": claim_text, "spans": span_ids, "entities": []}],
        },
        ensure_ascii=False,
    )

    settings = lean.get_settings()
    monkeypatch.setattr(settings, "ollama_base_url", "http://mock-ollama.local:11434")
    monkeypatch.setattr(settings, "llm_model", "qwen3.5:9b")
    monkeypatch.setattr(settings, "reviewer_model", None)
    monkeypatch.setattr(settings, "ollama_num_ctx", 12288)
    monkeypatch.setattr(settings, "rag_lean_output_tokens", 2048)
    monkeypatch.setattr(settings, "rag_lean_semantic_review", True)

    captured_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured_requests.append((request.method, str(request.url), request.content, body))
        verdict = {
            "absence_claims": [],
            "supported": [True],
            "field_support": {"rule": [1]},
            "entity_mentions": [[]],
            "auxiliary_claims": [],
        }
        return httpx.Response(
            200,
            json={"message": {"content": json.dumps(verdict)}, "prompt_eval_count": 7200, "eval_count": 48, "done_reason": "stop"},
        )

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler), **kwargs),
    )

    trace = {}
    res = await lean.finalize_lean_response(draft_json, p, trace=trace)
    assert res.rejection_reason is None
    assert res.answer and claim_text in res.answer
    assert len(captured_requests) == 1
    method, url, _raw_wire_bytes, req_body = captured_requests[0]
    assert method == "POST" and url.endswith("/api/chat")
    assert req_body["options"]["temperature"] == 0.0
    assert req_body["options"]["num_ctx"] == 12288
    assert isinstance(req_body.get("format"), dict) and "absence_claims" in req_body["format"].get("required", [])
    user_json_str = req_body["messages"][-1]["content"]
    assert '": ' not in user_json_str  # Compact wire serialization saved delimiter bloat.
    sent_payload = json.loads(user_json_str)
    assert len(sent_payload["draft"]["evidence"]) == 64
    assert len(sent_payload["reference_mapping"]["evidence"]) == 64

    # Negative: when num_ctx is genuinely too small, fail closed pre-dispatch with 0 HTTP calls.
    captured_requests.clear()
    monkeypatch.setattr(settings, "ollama_num_ctx", 4096)
    overflow_trace = {}
    res_overflow = await lean.finalize_lean_response(draft_json, p, trace=overflow_trace)
    assert res_overflow.answer is None
    assert res_overflow.rejection_reason == "lean_review_budget_exceeded"
    assert len(captured_requests) == 0
    assert overflow_trace["lean_budget"][-1]["status"] == "exceeded"
