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
