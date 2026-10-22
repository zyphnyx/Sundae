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
)
from app.services.vector_search import RetrievedParentChunk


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
