"""Synthetic tests for Thai-aware hybrid lexical segmentation and SQL migration."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from scripts import migrate
from app.services.vector_search import (
    _prepare_hybrid_lexical_query_text,
    search_child_chunks_hybrid_parent_aware,
)


class _RecordingRPC:
    def __init__(self, calls: list[tuple[str, dict]]) -> None:
        self._calls = calls

    def rpc(self, fn_name: str, params: dict):
        self._calls.append((fn_name, dict(params)))

        async def _execute():
            return SimpleNamespace(data=[])

        return SimpleNamespace(execute=_execute)


def test_prepare_hybrid_lexical_query_text_preserves_english_and_short_locators() -> None:
    english = "HarborGrid station battery reserve capacity kWh"
    assert _prepare_hybrid_lexical_query_text(english) == english

    short_locator = "ข้อ 18"
    assert _prepare_hybrid_lexical_query_text(short_locator) == short_locator

    short_chapter = "หมวดที่ 5"
    assert _prepare_hybrid_lexical_query_text(short_chapter) == short_chapter


def test_prepare_hybrid_lexical_query_text_segments_synthetic_thai_domains() -> None:
    # Synthetic Domain 1: HarborGrid solar battery depot
    q1 = "ระบบแบตเตอรี่สำรองของสถานีชาร์จใช้ความจุกี่กิโลวัตต์ชั่วโมงครับ"
    prepared_q1 = _prepare_hybrid_lexical_query_text(q1)
    tokens_q1 = prepared_q1.split()
    assert len(tokens_q1) >= 4
    assert "สถานี" in tokens_q1
    assert "ความจุ" in tokens_q1
    assert "กี่" not in tokens_q1
    assert "ครับ" not in tokens_q1
    assert "ของ" not in tokens_q1

    # Synthetic Domain 2: Botanical Cold-Room B-2 storage facility
    q2 = "ห้องเย็น B-2 เก็บรักษาตัวอย่างพันธุ์ไม้ที่อุณหภูมิเท่าไรในโหมดประหยัดพลังงาน"
    prepared_q2 = _prepare_hybrid_lexical_query_text(q2)
    tokens_q2 = prepared_q2.split()
    assert "b-2" in tokens_q2
    assert "อุณหภูมิ" in tokens_q2
    assert "เท่าไร" not in tokens_q2
    assert "ใน" not in tokens_q2

    # Deduplication and 16-token cap
    long_q = (
        "ห้องเย็น อุณหภูมิ ความชื้น เซนเซอร์ แบตเตอรี่ สำรอง สถานี ชาร์จ ไฟฟ้า กำลังไฟ "
        "มาตรวัด ประหยัด พลังงาน ระบบ ควบคุม อัตโนมัติ แจ้งเตือน สัญญาณ ฉุกเฉิน "
        "ห้องเย็น อุณหภูมิ"
    )
    prepared_long = _prepare_hybrid_lexical_query_text(long_q).split()
    assert len(prepared_long) <= 16
    assert len(prepared_long) == len(set(prepared_long))


def test_hybrid_search_rpc_forwards_segmented_thai_query_and_raw_english() -> None:
    calls: list[tuple[str, dict]] = []
    client = _RecordingRPC(calls)

    thai_query = "ระบบแบตเตอรี่สำรองของสถานีชาร์จใช้ความจุกี่กิโลวัตต์ชั่วโมง"
    asyncio.run(
        search_child_chunks_hybrid_parent_aware(
            [0.1] * 4,
            thai_query,
            "org-harbor-grid",
            supabase=client,
        )
    )
    assert len(calls) == 1
    fn_name, params = calls[0]
    assert fn_name == "match_child_chunks_hybrid_parent_aware_v2"
    assert params["query_text"] == _prepare_hybrid_lexical_query_text(thai_query)
    assert " " in params["query_text"]

    english_query = "cold-room B2 standby humidity threshold"
    asyncio.run(
        search_child_chunks_hybrid_parent_aware(
            [0.1] * 4,
            english_query,
            "org-botanical-b2",
            supabase=client,
        )
    )
    assert calls[1][1]["query_text"] == english_query


def test_migration_0007_sql_and_manifests_verified() -> None:
    sql_path = (
        Path(__file__).resolve().parents[1]
        / "migrations"
        / "20261209_0007_thai_aware_hybrid_lexical_scoring.sql"
    )
    sql = sql_path.read_text(encoding="utf-8")

    assert "DROP FUNCTION IF EXISTS public.match_child_chunks_hybrid_parent_aware_v2(" in sql
    assert "CREATE OR REPLACE FUNCTION match_child_chunks_hybrid_parent_aware_v2(" in sql
    assert "target_document_runs JSONB DEFAULT NULL" in sql
    assert "split_tokens AS (" in sql
    assert "token_totals AS (" in sql
    assert "thai_cov AS (" in sql
    assert "[ก-๛]" in sql
    assert "strpos(lower(coalesce(base.text, '')), split_tokens.tok) > 0" in sql
    assert ">= 0.35" in sql
    assert "token_totals.total_non_thai_tokens = 0" in sql
    assert "coalesce(sum(split_tokens.tok_len) FILTER (WHERE split_tokens.is_thai), 0) >= 3" in sql
    assert "total_all_chars" in sql
    assert "FILTER (WHERE split_tokens.is_thai)" in sql
    assert "token_totals.total_all_chars" in sql
    assert "* 0.7)" in sql
    assert "* 0.3)" in sql
    assert "REVOKE ALL ON FUNCTION match_child_chunks_hybrid_parent_aware_v2(" in sql
    assert "GRANT EXECUTE ON FUNCTION match_child_chunks_hybrid_parent_aware_v2(" in sql

    legacy = migrate.audit_legacy_manifest()
    assert legacy.migrations[-1].version == "20261209_0007"
    assert legacy.migrations[-1].integrity_status == "VERIFIED"

    clean = migrate.load_manifest(migrate.DEFAULT_CLEAN_MANIFEST)
    assert clean.integrity_status == "VERIFIED"
    assert clean.migrations[-1].version == "20261209_0007"
