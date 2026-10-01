"""Synthetic adversarial quote and per-claim grounding regressions."""
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification
from tests.test_lean_answer import planned, draft, reviewer


@pytest.mark.asyncio
@pytest.mark.parametrize("source,quote", [
    ("Valve settings are 1 2 bar.", "Valve settings are 12 bar."),
    ("The pump is not able to open.", "The pump is notable to open."),
    ("Pump must remain closed.", "\u200b"),
    ("Pump must remain closed.", "\u200b\u200c\ufeff"),
    ("Pump A must not open.", "Pump A must open."),
    ("Pressure is 2.5 bar.", "Pressure is 25 bar."),
    ("Items 1, 234 and 5.", "Items 1234 and 5."),
    ("Budget is 1,23,456 units.", "Budget is 123456 units."),
    ("Output is 12.345,678 units.", "Output is 12.345678 units."),
    ("Pressure is -2.5 bar.", "Pressure is 2.5 bar."),
    ("Valve ZX 42 is closed.", "Valve ZX42 is closed."),
    ("Valve settings are 1\u200b2 bar.", "Valve settings are 12 bar."),
    ("The pump is not\u200bable to open.", "The pump is notable to open."),
])
async def test_quote_membership_preserves_semantic_boundaries(source, quote):
    review = reviewer(True)
    result = await lean.finalize_lean_response(draft(quote, quote), planned(source), review_fn=review)
    assert result.answer is None
    assert result.rejection_reason == "lean_quote_not_in_source"
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("source,quote,claim", [
    ("ผู้ใช้ต้องเเจ้งซ่อมภายใน 7 วัน", "ผู้ใช้ต้องแจ้งซ่อมภายใน 7 วัน", "ต้องแจ้งซ่อมภายใน 7 วัน"),
    ("การ ตีความ ข้อกำหนดให้ยึดตามคู่มือฉบับล่าสุด", "การตีความข้อกำหนดให้ยึดตามคู่มือฉบับล่าสุด", "ให้ยึดตามคู่มือฉบับล่าสุด"),
    ("ระยะเวลารับประกัน ๑๘๐ วัน", "ระยะเวลารับประกัน 180 วัน", "รับประกัน 180 วัน"),
    ('The label reads "Do not open while running".', 'The label reads “Do not open while running”.', "Do not open while running."),
    ("วงเงินสูงสุด 1,500,000 บาท", "วงเงินสูงสุด 1500000 บาท", "วงเงินสูงสุด 1,500,000 บาท"),
    ("การ\u200bตีความข้อกำหนดให้ยึดตามคู่มือ", "การตีความข้อกำหนดให้ยึดตามคู่มือ", "ให้ยึดตามคู่มือ"),
])
async def test_safe_presentation_variants_keep_verified_claim(source, quote, claim):
    result = await lean.finalize_lean_response(draft(claim, quote), planned(source), review_fn=reviewer(True))
    assert result.answer is not None, result.rejection_reason


@pytest.mark.asyncio
async def test_one_bad_claim_does_not_discard_a_supported_scalar_answer():
    source = "Pump capacity is 2 litres."
    payload = json.loads(draft(source, source))
    payload["claims"].append({"text": "Pump height is 75 cm.", "evidence": [1]})
    review = reviewer(True)
    trace = {}
    result = await lean.finalize_lean_response(json.dumps(payload), planned(source), trace=trace, review_fn=review)
    assert result.answer.startswith("- Pump capacity is 2 litres. [1]")
    assert "75" not in result.answer and "Limitation" in result.answer
    assert len(review.await_args.args[1].claims) == 1
    assert trace["lean_dropped_claims"][0][1] == "unsupported_number"


@pytest.mark.asyncio
async def test_thai_question_labels_a_partial_answer_in_thai():
    source = "ความจุปั๊ม 2 ลิตร"
    result = await lean.finalize_lean_response(draft(source, source, status="partial"),
        planned(source, query="ปั๊มมีความจุเท่าไหร่"), review_fn=reviewer(True, complete=False))
    assert "ข้อจำกัดของข้อมูล" in result.answer and "Limitation" not in result.answer


@pytest.mark.asyncio
async def test_reviewer_rejects_only_one_claim_and_keeps_surviving_citations():
    payload = {"status": "answered", "missing_fields": [],
        "evidence": [{"source": 1, "quote": "Pump A capacity is 2 litres."},
                     {"source": 2, "quote": "Pump B capacity is 5 litres."}],
        "claims": [{"text": "Pump A capacity is 5 litres.", "evidence": [2]},
                   {"text": "Pump B capacity is 5 litres.", "evidence": [2]}]}
    review = reviewer(False, True)
    result = await lean.finalize_lean_response(json.dumps(payload),
        planned("Pump A capacity is 2 litres.", "Pump B capacity is 5 litres."), review_fn=review)
    assert result.answer.startswith("- Pump B capacity is 5 litres. [1]")
    assert [parent.id for parent in result.parents] == ["p1"]


@pytest.mark.asyncio
async def test_reviewer_receives_only_surviving_quotes_with_remapped_links():
    payload = {"status": "answered", "missing_fields": [],
        "evidence": [{"source": 8, "quote": "Invented quote."},
                     {"source": 1, "quote": "Pump capacity is 2 litres."}],
        "claims": [{"text": "Pump capacity is 2 litres.", "evidence": [1, 2]}]}
    review = reviewer(True)
    result = await lean.finalize_lean_response(json.dumps(payload), planned("Pump capacity is 2 litres."), review_fn=review)
    assert result.answer
    reviewed = review.await_args.args[1]
    assert len(reviewed.evidence) == 1 and reviewed.claims[0].evidence == [1]


@pytest.mark.asyncio
async def test_thai_number_words_support_digits_without_parsing_prose_as_numbers():
    source = "ระยะเวลารับประกันสินค้าหนึ่งร้อยแปดสิบวันนับจากวันที่ส่งมอบ"
    result = await lean.finalize_lean_response(draft("รับประกันสินค้า 180 วัน", source), planned(source), review_fn=reviewer(True))
    assert result.answer
    assert lean._thai_word_numbers("สามารถเริ่มใช้งานได้") == set()
    assert "12" not in lean._thai_word_numbers("หมายเลขหนึ่ง สอง")


@pytest.mark.asyncio
async def test_question_numbers_need_the_cited_source_as_well():
    table = "| ฝ่าย | 2566 | 2567 |\n| บริการ | 120 | 150 |"
    row = "| บริการ | 120 | 150 |"
    for year,accepted in [(2567,True),(2570,False)]:
        result = await lean.finalize_lean_response(draft(f"ปี {year} บริการได้ 150",row),
            planned(table,query=f"ปี {year} บริการได้เท่าไหร่"),review_fn=reviewer(True))
        assert bool(result.answer) is accepted


@pytest.mark.asyncio
async def test_model_markers_are_replaced_by_server_citations():
    source = "Capacity is 2 litres."
    result = await lean.finalize_lean_response(draft("Capacity is 2 litres [99].",source),planned(source),review_fn=reviewer(True))
    assert result.answer == "- Capacity is 2 litres. [1]"


def test_missing_field_schema_is_constrained_to_requested_keys():
    assert lean._generation_schema(("capacity",))["properties"]["missing_fields"]["items"]["enum"] == ["capacity"]
    assert lean._generation_schema(())["properties"]["missing_fields"]["maxItems"] == 0


@pytest.mark.asyncio
async def test_disabled_review_remains_strict_when_context_was_omitted(monkeypatch):
    monkeypatch.setattr(lean,"get_settings",lambda:SimpleNamespace(rag_lean_max_claims=12,rag_lean_semantic_review=False))
    source = "Approved pumps: Beacon, Cedar, Maple."
    p = planned(source)
    p = replace(p,plan=replace(p.plan,answer_spec=AnswerSpecification(AnswerShape.SCALAR,operation="count")),
        rag_result=replace(p.rag_result,context_budget_status="lean_whole_units_selected"))
    payload = json.loads(draft("There are 3 approved pumps.",source))
    payload["claims"][0]["derivation"]={"operation":"count","items":["Beacon","Cedar","Maple"]}
    review = reviewer(True)
    result = await lean.finalize_lean_response(json.dumps(payload),p,review_fn=review)
    assert result.answer is None and result.rejection_reason == "lean_required_scope_incomplete"
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("spec", [
    AnswerSpecification(AnswerShape.SCALAR, operation="count"),
    AnswerSpecification(AnswerShape.COMPARISON, operation="compare"),
    AnswerSpecification(AnswerShape.SUMMARY, cardinality="exact:2"),
    AnswerSpecification(AnswerShape.RECORDS, cardinality="all"),
])
async def test_reviewer_off_draft_cannot_self_certify_strict_scope(monkeypatch, spec):
    monkeypatch.setattr(lean, "get_settings", lambda: SimpleNamespace(rag_lean_max_claims=12, rag_lean_semantic_review=False))
    source = "Pump capacity is 2 litres."
    p = planned(source)
    p = replace(p, plan=replace(p.plan, answer_spec=spec))
    result = await lean.finalize_lean_response(draft(source, source), p)
    assert result.rejection_reason == "lean_required_scope_incomplete"


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["Quote the opening sentence verbatim.", "How many pumps are approved?",
                                   "คัดข้อความตามต้นฉบับ", "มีเครื่องปั๊มกี่ตัว"])
async def test_natural_quote_and_count_requests_keep_strict_scope(query):
    source = "Pump capacity is 2 litres."
    result = await lean.finalize_lean_response(draft(source, source, status="partial"),
        planned(source, query=query), review_fn=reviewer(True, complete=False))
    assert result.rejection_reason == "lean_required_scope_incomplete"


@pytest.mark.asyncio
@pytest.mark.parametrize("source,claim", [
    ("Pump capacity is 2litres.", "Pump capacity is 75litres."),
    ("Pressure2bar is the maximum.", "Pressure75bar is the maximum."),
    ("แรงดันไม่เกินสองบาร์", "แรงดันไม่เกินสามบาร์"),
])
async def test_numeric_checks_cover_joined_units_and_thai_word_claims(source, claim):
    review = reviewer(True)
    result = await lean.finalize_lean_response(draft(claim, source), planned(source), review_fn=review)
    assert result.rejection_reason == "lean_unsupported_number"
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["ZX42", "ZX-42", "zx42", "ZX 4 2"])
async def test_identifier_values_cannot_prove_a_measurement_and_aliases_remain_valid(code):
    source = "Pump ZX42 capacity is 2litres."
    result = await lean.finalize_lean_response(draft(f"Pump {code} capacity is 2litres.", source),
        planned(source), review_fn=reviewer(True))
    assert result.answer
    result = await lean.finalize_lean_response(draft("Pump capacity is 42litres.", source),
        planned(source), review_fn=reviewer(True))
    assert result.rejection_reason == "lean_unsupported_number"
