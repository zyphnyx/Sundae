from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.services.query_transformer import (
    ThaiDocumentSelector,
    extract_thai_document_selectors,
    text_contains_thai_document_selectors,
    transform_query,
)


def _settings(**overrides):
    values = {
        "query_transform_mode": "hybrid",
        "query_transform_model": None,
        "query_transform_timeout_seconds": 2.5,
        "query_transform_max_keywords": 5,
        "llm_model": "qwen3.5:9b",
        "ollama_base_url": "http://localhost:11434",
        "log_raw_queries": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_thai_document_selectors_keep_section_and_article_distinct():
    assert extract_thai_document_selectors("หมวดที่ 5 และข้อ 40") == (
        ThaiDocumentSelector(kind="section", number=5),
        ThaiDocumentSelector(kind="article", number=40),
    )

    section = (ThaiDocumentSelector(kind="section", number=5),)
    assert text_contains_thai_document_selectors("หมวดที่ ๕ การบัญชี", section)
    assert not text_contains_thai_document_selectors("ข้อ 5 กรรมการ", section)
    assert not text_contains_thai_document_selectors(
        "การบัญชี รายงาน และการสอบบัญชี หมวดที่\n- ข้อ 39",
        section,
    )


@pytest.mark.asyncio
async def test_hybrid_mode_keeps_structured_selector_deterministic():
    with patch("app.services.query_transformer.get_settings", return_value=_settings()), \
         patch("app.services.query_transformer._transform_with_ollama", new_callable=AsyncMock) as mock_ollama:
        result = await transform_query("เนื้อหา หมวดที่ 5 กล่าวว่ายังไงบ้าง")

    mock_ollama.assert_not_called()
    assert result.canonical_query == "เนื้อหา หมวดที่ 5 กล่าวว่ายังไงบ้าง"
    assert result.lexical_query == "หมวดที่ 5"
    assert result.transform_reason == "structured_selector"


@pytest.mark.asyncio
async def test_article_selector_builds_distinct_lexical_anchor():
    with patch(
        "app.services.query_transformer.get_settings",
        return_value=_settings(query_transform_mode="rules"),
    ):
        result = await transform_query("เนื้อหา ข้อ 5 กล่าวว่ายังไงบ้าง")

    assert result.canonical_query == "เนื้อหา ข้อ 5 กล่าวว่ายังไงบ้าง"
    assert result.lexical_query == "ข้อ 5"


@pytest.mark.asyncio
async def test_forced_llm_mode_still_does_not_rewrite_structured_selector():
    with patch(
        "app.services.query_transformer.get_settings",
        return_value=_settings(query_transform_mode="llm"),
    ), patch(
        "app.services.query_transformer._transform_with_ollama",
        new_callable=AsyncMock,
    ) as mock_ollama:
        result = await transform_query("หมวดที่ 5 กล่าวถึงอะไร")

    mock_ollama.assert_not_called()
    assert result.used_llm is False
    assert result.canonical_query == "หมวดที่ 5 กล่าวถึงอะไร"
    assert result.lexical_query == "หมวดที่ 5"


@pytest.mark.asyncio
async def test_deterministic_cleanup_preserves_meaning():
    with patch("app.services.query_transformer.get_settings", return_value=_settings(query_transform_mode="rules")):
        result = await transform_query("  Deploy   production   Friday?  ")

    assert result.original_query == "  Deploy   production   Friday?  "
    assert result.canonical_query == "Deploy production Friday?"
    assert result.lexical_query == "Deploy production Friday?"
    assert result.keywords == []
    assert result.used_llm is False


@pytest.mark.asyncio
async def test_thai_polite_prefix_is_removed_without_llm_or_typo_guessing():
    query = "ช่วยบอกหน่อยว่า บริษัท โทรคมนาคมแห่งชาติ จำากัด (มหาชน) คืออะไร"
    with patch(
        "app.services.query_transformer.get_settings",
        return_value=_settings(),
    ), patch(
        "app.services.query_transformer._transform_with_ollama",
        new_callable=AsyncMock,
    ) as mock_ollama:
        result = await transform_query(query)

    mock_ollama.assert_not_awaited()
    assert result.original_query == query
    assert result.canonical_query == "บริษัท โทรคมนาคมแห่งชาติ จำากัด (มหาชน) คืออะไร"
    assert "จำากัด" in result.canonical_query
    assert result.used_llm is False


@pytest.mark.asyncio
async def test_thai_summary_prefix_and_polite_suffix_are_stripped_deterministically():
    query1 = "ช่วยสรุปภาพรวมของข้อบังคับคณะกรรมการบริหารสถาบันให้หน่อยครับ"
    with patch(
        "app.services.query_transformer.get_settings",
        return_value=_settings(),
    ), patch(
        "app.services.query_transformer._transform_with_ollama",
        new_callable=AsyncMock,
    ) as mock_ollama:
        result1 = await transform_query(query1)

    mock_ollama.assert_not_awaited()
    assert result1.canonical_query == "ข้อบังคับคณะกรรมการบริหารสถาบัน"
    assert result1.used_llm is False


    query2 = "สรุปสาระสำคัญของเอกสารแนวปฏิบัติการรักษาความปลอดภัยข้อมูลให้หน่อย"
    with patch(
        "app.services.query_transformer.get_settings",
        return_value=_settings(),
    ), patch(
        "app.services.query_transformer._transform_with_ollama",
        new_callable=AsyncMock,
    ) as mock_ollama:
        result2 = await transform_query(query2)

    mock_ollama.assert_not_awaited()
    assert result2.canonical_query == "แนวปฏิบัติการรักษาความปลอดภัยข้อมูล"
    assert result2.used_llm is False


@pytest.mark.asyncio

async def test_rules_mode_normalizes_layout_spaced_identifier():
    with patch(
        "app.services.query_transformer.get_settings",
        return_value=_settings(query_transform_mode="rules"),
    ):
        result = await transform_query("GE 01 4 คือวิชาอะไร?")

    assert result.canonical_query == "GE014 คือวิชาอะไร?"
    assert result.lexical_query == "GE014 คือวิชาอะไร?"


@pytest.mark.asyncio
async def test_off_mode_returns_original_query():
    with patch("app.services.query_transformer.get_settings", return_value=_settings(query_transform_mode="off")):
        result = await transform_query("  Keep   exact spacing  ")

    assert result.canonical_query == "  Keep   exact spacing  "
    assert result.lexical_query == "  Keep   exact spacing  "
    assert result.used_llm is False
    assert result.transform_reason == "off"


@pytest.mark.asyncio
async def test_rules_mode_never_calls_ollama():
    with patch("app.services.query_transformer.get_settings", return_value=_settings(query_transform_mode="rules")), \
         patch("app.services.query_transformer._transform_with_ollama", new_callable=AsyncMock) as mock_ollama:
        result = await transform_query("please explain LINE token ABC-123")

    mock_ollama.assert_not_called()
    assert result.canonical_query == "please explain LINE token ABC-123"


@pytest.mark.asyncio
async def test_hybrid_mode_calls_llm_for_noisy_query_and_filters_keywords():
    ollama_result = {
        "canonical_query": "LINE access token ABC-123",
        "keywords": ["LINE", "access token", "ABC-123", "policy", "invented", "please"],
    }

    with patch("app.services.query_transformer.get_settings", return_value=_settings()), \
         patch("app.services.query_transformer._transform_with_ollama", new_callable=AsyncMock) as mock_ollama:
        mock_ollama.return_value = ollama_result
        result = await transform_query("please explain LINE access token ABC-123 policy")

    mock_ollama.assert_called_once()
    assert result.used_llm is True
    assert result.canonical_query == "LINE access token ABC-123"
    assert result.keywords == ["LINE", "access token", "ABC-123"]
    assert result.lexical_query == "LINE access token ABC-123 LINE access token ABC-123"


@pytest.mark.asyncio
async def test_hybrid_mode_skips_llm_for_simple_query():
    with patch("app.services.query_transformer.get_settings", return_value=_settings()), \
         patch("app.services.query_transformer._transform_with_ollama", new_callable=AsyncMock) as mock_ollama:
        result = await transform_query("MFA required")

    mock_ollama.assert_not_called()
    assert result.canonical_query == "MFA required"
    assert result.used_llm is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "side_effect",
    [
        TimeoutError("timeout"),
        RuntimeError("http error"),
        json.JSONDecodeError("bad json", "not-json", 0),
    ],
)
async def test_llm_errors_fallback_safely(side_effect):
    with patch("app.services.query_transformer.get_settings", return_value=_settings(query_transform_mode="llm")), \
         patch("app.services.query_transformer._transform_with_ollama", new_callable=AsyncMock) as mock_ollama:
        mock_ollama.side_effect = side_effect
        result = await transform_query("please explain LINE token ABC-123")

    assert result.used_llm is False
    assert result.canonical_query == "please explain LINE token ABC-123"
    assert result.lexical_query == "please explain LINE token ABC-123"


@pytest.mark.asyncio
async def test_empty_llm_canonical_fallback_safely():
    with patch("app.services.query_transformer.get_settings", return_value=_settings(query_transform_mode="llm")), \
         patch("app.services.query_transformer._transform_with_ollama", new_callable=AsyncMock) as mock_ollama:
        mock_ollama.return_value = {"canonical_query": "", "keywords": ["LINE"]}
        result = await transform_query("please explain LINE token")

    assert result.used_llm is False
    assert result.canonical_query == "please explain LINE token"


@pytest.mark.asyncio
async def test_unsafe_llm_canonical_falls_back_to_original_terms():
    with patch("app.services.query_transformer.get_settings", return_value=_settings(query_transform_mode="llm")), \
         patch("app.services.query_transformer._transform_with_ollama", new_callable=AsyncMock) as mock_ollama:
        mock_ollama.return_value = {
            "canonical_query": "Use VPN to deploy Friday",
            "keywords": ["VPN"],
        }
        result = await transform_query("deploy Friday")

    assert result.used_llm is False
    assert result.canonical_query == "deploy Friday"


@pytest.mark.asyncio
async def test_llm_rewrite_cannot_delete_original_identifier():
    with patch(
        "app.services.query_transformer.get_settings",
        return_value=_settings(query_transform_mode="llm"),
    ), patch(
        "app.services.query_transformer._transform_with_ollama",
        new_callable=AsyncMock,
    ) as mock_ollama:
        mock_ollama.return_value = {
            "canonical_query": "คือวิชาอะไร?",
            "keywords": [],
        }
        result = await transform_query("GE014 คือวิชาอะไร?")

    assert result.used_llm is False
    assert result.canonical_query == "GE014 คือวิชาอะไร?"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "lexical"),
    [
        ("What does chapter IV say?", "chapter IV"),
        ("บทที่ ๓ กล่าวถึงอะไร", "บทที่ 3"),
        ("ส่วนที่ 2 กล่าวถึงอะไร", "ส่วนที่ 2"),
    ],
)
async def test_structural_locators_bypass_llm_and_keep_exact_lexical_anchor(
    query,
    lexical,
):
    with patch(
        "app.services.query_transformer.get_settings",
        return_value=_settings(query_transform_mode="llm"),
    ), patch(
        "app.services.query_transformer._transform_with_ollama",
        new_callable=AsyncMock,
    ) as mock_ollama:
        result = await transform_query(query)

    mock_ollama.assert_not_awaited()
    assert result.transform_reason == "structured_selector"
    assert result.lexical_query == lexical
