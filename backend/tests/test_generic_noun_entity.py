"""GENERIC_COMMON_NOUN_ENTITY_CONFLATION: synthetic common nouns."""
from unittest.mock import AsyncMock
import pytest
from app.services import lean_answer as lean
from app.services.lean_verification import (
    LeanClaim,
    LeanDraft,
    LeanQuote,
    check_claim,
    is_generic_noun_entity,
    numbers,
    _is_entity_in_text,
)
from app.services.vector_search import RetrievedParentChunk


@pytest.mark.parametrize('entity,source,expected', [
    ('flow_rate', 'The flowrate is 12 units.', True),
    ('pump_speed', 'The pump speed is 8 units.', True),
    ('flowrate', 'The flow_rate is 12 units.', True),
    ('flow_rate', 'The overflowrate is 12 units.', False),
    ('flow_rate', 'The flowmeter is 12 units.', False),
])
def test_parameter_delimiters_respect_entity_boundaries(entity, source, expected):
    assert _is_entity_in_text(entity, source) is expected


@pytest.mark.parametrize('term', ['เกณฑ์', 'แนวทาง', 'ระดับ', 'หมวด', 'ขั้นตอน',
                                  'หลักเกณฑ์', 'criterion', 'criteria', 'stage', 'threshold'])
def test_generic_assessment_terms(term):
    assert is_generic_noun_entity(term)


@pytest.mark.parametrize('name', ['เกณฑ์ มาลี', 'ระดับ สายธาร'])
def test_generic_prefix_does_not_erase_proper_name(name):
    assert not is_generic_noun_entity(name)


@pytest.mark.parametrize(
    "noun",
    [
        "การประชุม",
        "การสัมมนา",
        "การจัดทำ",
        "รายงาน",
        "เอกสาร",
        "นโยบาย",
        "มาตรการ",
        "meeting",
        "conference",
        "report",
        "document",
        "policy",
        "addition",
        "operation",
        "42 million units",
        "1,500 ล้านหน่วยเทียบเท่า",
        "ปี 2568",
    ],
)
def test_generic_common_nouns_are_recognized(noun: str):
    assert is_generic_noun_entity(noun)


@pytest.mark.parametrize(
    "name",
    [
        "นายสมชาย ใจดี",
        "บมจ. นวัตกรรมสยาม",
        "การบินไทย",
        "Alpha Corp",
        "Project Orion",
        "Transformer",
    ],
)
def test_proper_names_are_not_generic_nouns(name: str):
    assert not is_generic_noun_entity(name)


def test_generic_nouns_in_claims_do_not_cause_unsupported_entity_drop():
    quote = LeanQuote(source=1, quote="คณะกรรมการมีมติอนุมัติงบประมาณ 500 บาท")
    quote._unit_citation = True
    claim = LeanClaim(
        text="ในการประชุม คณะกรรมการมีมติอนุมัติงบประมาณ 500 บาท",
        evidence=[1],
        entities=["การประชุม"],
    )
    draft = LeanDraft(claims=[claim], evidence=[quote], status="answered", missing_fields=[])
    parent = RetrievedParentChunk(
        id="c-1",
        document_id="doc-1",
        chunk_index=0,
        text="คณะกรรมการมีมติอนุมัติงบประมาณ 500 บาท",
    )
    checked, reason = check_claim(claim, draft, valid_quotes={1}, parents=[parent], question_numbers=set())
    assert checked is not None
    assert reason is None


@pytest.mark.asyncio
async def test_generic_nouns_are_ignored_in_entity_mentions_sanitation(monkeypatch):
    claim = LeanClaim(text="มติใน การประชุม ผ่านการเห็นชอบ", evidence=[1])
    quote = LeanQuote(source=1, quote="ผ่านการเห็นชอบ")
    draft = LeanDraft(claims=[claim], evidence=[quote], status="answered", missing_fields=[])
    chat = AsyncMock(side_effect=AssertionError("No extraction needed"))
    monkeypatch.setattr(lean, "_chat", chat)
    clean, ignored = await lean._sanitize_entity_mentions(draft, [["การประชุม"]])
    assert clean == [[]]
    assert ignored == [["การประชุม"]]
    chat.assert_not_awaited()


@pytest.mark.parametrize(
    "claim_text,quote_text,q_nums,planned_q",
    [
        (
            "(1) การจัดฝึกอบรมพัฒนาศักยภาพบุคลากรประจำปี",
            "(9) การจัดฝึกอบรมพัฒนาศักยภาพบุคลากรประจำปี",
            set(),
            "มีแนวทางพัฒนาบุคลากรอย่างไร",
        ),
        (
            "ปัจจัยเสี่ยงต่อประมาณการในปี 2569 และ 2570 ได้แก่ ต้นทุนขนส่งเพิ่มขึ้น",
            "ปัจจัยเสี่ยงต่อประมาณการ ได้แก่ ต้นทุนขนส่งเพิ่มขึ้น",
            {"2569", "2570"},
            "ปัจจัยเสี่ยงต่อประมาณการในปี 2569 และ 2570 มีอะไรบ้าง",
        ),
    ],
)
def test_leading_ordinal_and_coordinated_years_do_not_drop_supported_claims(
    claim_text: str, quote_text: str, q_nums: set[str], planned_q: str
):
    quote = LeanQuote(source=1, span_id="s1.b1", quote=quote_text)
    quote._unit_citation = True
    claim = LeanClaim(text=claim_text, evidence=[1])
    draft = LeanDraft(claims=[claim], evidence=[quote], status="answered", missing_fields=[])
    parent = RetrievedParentChunk(
        id="c-1",
        document_id="doc-1",
        document_name="report_2569_2570.pdf",
        chunk_index=0,
        text=f"แนวโน้มปี 2569 และปี 2570\n\n{quote_text}",
    )
    checked, reason = check_claim(
        claim,
        draft,
        valid_quotes={1},
        parents=[parent],
        question_numbers=q_nums | numbers(planned_q),
        planned_question=planned_q,
    )
    assert checked is not None
    assert reason is None


@pytest.mark.parametrize(
    "query,expected",
    [
        ("ตามข้อ ๑๒ ของระเบียบฯ ต้องดำเนินการอย่างไร", ""),
        ("ในกรณีที่องค์กรต้องส่งข้อมูลข้ามแดนตามข้อ 8 มีเกณฑ์อย่างไร", ""),
        ("Under Article 9 of the GDPR, what is required?", "GDPR"),
    ],
)
def test_locator_document_context_ignores_anaphoric_and_condition_clauses(query: str, expected: str):
    from app.services.lean_retrieval import _locator_document_context

    assert _locator_document_context(query) == expected


@pytest.mark.parametrize(
    "phrase",
    [
        "ความท้าทายด้านการขนส่งทางน้ำ",
        "ความเสี่ยงในการจัดเก็บสารเคมี",
        "การเข้าถึงห้องสมุดชุมชน",
        "challenges in coastal logistics",
        "risks of greenhouse ventilation",
        "access to rural clinics",
    ],
)
def test_generic_nominal_phrases_are_recognized(phrase: str):
    assert is_generic_noun_entity(phrase)


@pytest.mark.parametrize(
    "entity",
    [
        "ความท้าทายของ ระบบ Atlas",
        "ธนาคารแห่งประเทศไทย",
        "การเข้าถึงห้องสมุดชุมชน (CLC-4)",
        "challenges in Project Orion",
        "Bank of Thailand",
    ],
)
def test_proper_entities_inside_nominal_frames_are_not_treated_as_generic(entity: str):
    assert not is_generic_noun_entity(entity)

