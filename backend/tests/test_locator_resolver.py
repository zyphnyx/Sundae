from __future__ import annotations

from dataclasses import replace

import pytest

from app.services.locator_resolver import (
    clear_structure_index_cache,
    load_active_structure_indexes,
    resolve_locator_plan_against_parents,
)
from app.services.vector_search import (
    RetrievedParentChunk,
    fetch_adjacent_parent_chunks,
    fetch_active_document_parent_chunks,
)
from app.utils.document_structure import (
    LocatorResolutionStatus,
    build_locator_plan,
)


def _parent(
    parent_id: str,
    text: str,
    *,
    chunk_index: int,
    document_id: str = "doc-1",
    ingestion_run_id: str = "run-active",
) -> RetrievedParentChunk:
    return RetrievedParentChunk(
        id=parent_id,
        document_id=document_id,
        ingestion_run_id=ingestion_run_id,
        document_name="policy.pdf",
        chunk_index=chunk_index,
        text=text,
        page_start=chunk_index + 1,
        page_end=chunk_index + 1,
    )


def test_unknown_ordinal_remains_ambiguous_when_multiple_anchor_kinds_exist() -> None:
    plan = build_locator_plan("สรุปข้อกำหนดที่ 2")
    parents = [
        _parent("article", "ข้อ 2 นิยามคำศัพท์", chunk_index=1),
        _parent("section", "หมวดที่ 2 การออกหุ้น", chunk_index=4),
    ]

    resolved = resolve_locator_plan_against_parents(plan, parents)

    assert resolved.status is LocatorResolutionStatus.AMBIGUOUS
    assert resolved.resolutions[0].status is LocatorResolutionStatus.AMBIGUOUS
    assert resolved.resolutions[0].selected == ()
    assert {(item.kind, item.ordinal) for item in resolved.resolutions[0].candidates} == {
        ("article", "2"),
        ("section", "2"),
    }


def test_exact_kind_and_ordinal_resolve_without_using_answer_intent() -> None:
    plan = build_locator_plan("อธิบายหมวดที่ 2")
    parents = [
        _parent("article", "ข้อ 2 นิยามคำศัพท์", chunk_index=1),
        _parent("section", "หมวดที่ 2 การออกหุ้น", chunk_index=4),
    ]

    resolved = resolve_locator_plan_against_parents(plan, parents)

    assert resolved.status is LocatorResolutionStatus.RESOLVED
    assert [item.parent_id for item in resolved.resolutions[0].selected] == [
        "section"
    ]


def test_unknown_ordinal_resolves_only_when_document_evidence_is_unique() -> None:
    plan = build_locator_plan("สรุปข้อกำหนดที่ 2")

    resolved = resolve_locator_plan_against_parents(
        plan,
        [_parent("section", "หมวดที่ 2 การออกหุ้น", chunk_index=4)],
    )

    assert resolved.status is LocatorResolutionStatus.RESOLVED
    assert resolved.resolutions[0].selected[0].kind == "section"


def test_missing_anchor_is_reported_as_not_found() -> None:
    plan = build_locator_plan("อธิบายหมวดที่ 9")

    resolved = resolve_locator_plan_against_parents(
        plan,
        [_parent("section", "หมวดที่ 2 การออกหุ้น", chunk_index=4)],
    )

    assert resolved.status is LocatorResolutionStatus.NOT_FOUND
    assert resolved.resolutions[0].status is LocatorResolutionStatus.NOT_FOUND
    assert resolved.resolutions[0].candidates == ()


def test_named_heading_resolves_against_actual_heading_text() -> None:
    plan = build_locator_plan('อธิบายหัวข้อ "การบริหารความเสี่ยง"')
    parents = [
        _parent("risk", "# การบริหารความเสี่ยง\nรายละเอียด", chunk_index=3),
        _parent("audit", "# การตรวจสอบภายใน\nรายละเอียด", chunk_index=5),
    ]

    resolved = resolve_locator_plan_against_parents(plan, parents)

    assert resolved.status is LocatorResolutionStatus.RESOLVED
    assert [item.parent_id for item in resolved.resolutions[0].selected] == ["risk"]


def test_duplicate_named_heading_across_documents_requires_clarification() -> None:
    plan = build_locator_plan("ขอข้อความทั้งหมดของหัวข้อ การรับบัตร")
    parents = [
        _parent(
            "visitors",
            "# การรับบัตร\nรับได้ที่ศูนย์บริการ",
            chunk_index=2,
            document_id="visitor-guide",
        ),
        _parent(
            "staff",
            "# การรับบัตร\nรับได้หลังยืนยันตัวตน",
            chunk_index=4,
            document_id="staff-handbook",
        ),
    ]

    resolved = resolve_locator_plan_against_parents(plan, parents)

    assert resolved.status is LocatorResolutionStatus.AMBIGUOUS
    assert resolved.resolutions[0].selected == ()
    assert {item.parent_id for item in resolved.resolutions[0].candidates} == {
        "visitors",
        "staff",
    }


def test_ordinal_and_named_heading_conflict_requires_clarification() -> None:
    plan = build_locator_plan("ขอข้อความทั้งหมดของหัวข้อ 2 การรับแขก ในคู่มือบ้านพัก")
    parents = [
        _parent("visitors", "หัวข้อ 1 การรับแขก\nต้องลงชื่อ", chunk_index=1),
        _parent("parcels", "หัวข้อ 2 การรับพัสดุ\nรับที่เคาน์เตอร์", chunk_index=2),
    ]

    resolved = resolve_locator_plan_against_parents(plan, parents)

    assert resolved.status is LocatorResolutionStatus.AMBIGUOUS
    assert resolved.resolutions[0].reason == "ordinal_and_named_heading_conflict"
    assert resolved.resolutions[0].selected == ()
    assert {item.parent_id for item in resolved.resolutions[0].candidates} == {
        "visitors", "parcels"
    }


def test_ordinal_and_named_heading_resolves_when_both_identify_one_anchor() -> None:
    plan = build_locator_plan("ขอข้อความทั้งหมดของหัวข้อ 2 การรับแขก ในคู่มือบ้านพัก")

    resolved = resolve_locator_plan_against_parents(
        plan,
        [_parent("visitors", "หัวข้อ 2 การรับแขก\nต้องลงชื่อ", chunk_index=2)],
    )

    assert resolved.status is LocatorResolutionStatus.RESOLVED
    assert [item.parent_id for item in resolved.resolutions[0].selected] == ["visitors"]


class _Response:
    def __init__(self, data: list[dict]):
        self.data = data


class _Query:
    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.filters: list[tuple[str, object]] = []
        self.start = 0
        self.end: int | None = None

    def select(self, *_args):
        return self

    def eq(self, key, value):
        self.filters.append((key, value))
        return self

    def contains(self, key, value):
        self.filters.append((key, value))
        return self

    def order(self, *_args, **_kwargs):
        return self

    def limit(self, *_args):
        return self

    def gte(self, key, value):
        self.rows = [row for row in self.rows if row.get(key, value) >= value]
        return self

    def lte(self, key, value):
        self.rows = [row for row in self.rows if row.get(key, value) <= value]
        return self

    def range(self, start, end):
        self.start = start
        self.end = end
        return self

    async def execute(self):
        rows = list(self.rows)
        for key, value in self.filters:
            if key == "bot_ids":
                rows = [row for row in rows if all(v in row.get(key, []) for v in value)]
            else:
                rows = [row for row in rows if row.get(key) == value]
        if self.end is not None:
            rows = rows[self.start : self.end + 1]
        return _Response(rows)


class _FilteringSupabase:
    def __init__(self):
        self.table_calls: list[str] = []
        self.rows = {
            "documents": [
                {
                    "id": "doc-1",
                    "name": "policy.pdf",
                    "organization_id": "org-1",
                    "bot_ids": ["bot-1"],
                    "status": "ready",
                    "active_ingestion_run_id": "run-active",
                }
            ],
            "document_parent_chunks": [
                {
                    "id": "old-parent",
                    "document_id": "doc-1",
                    "organization_id": "org-1",
                    "ingestion_run_id": "run-old",
                    "chunk_index": 0,
                    "text": "หมวดที่ 1 old",
                    "page_start": 1,
                    "page_end": 1,
                },
                {
                    "id": "active-parent",
                    "document_id": "doc-1",
                    "organization_id": "org-1",
                    "ingestion_run_id": "run-active",
                    "chunk_index": 0,
                    "text": "หมวดที่ 1 active",
                    "page_start": 1,
                    "page_end": 1,
                },
            ],
        }

    def table(self, name: str):
        self.table_calls.append(name)
        return _Query(self.rows[name])


@pytest.mark.asyncio
async def test_active_parent_read_excludes_old_run_rows() -> None:
    parents = await fetch_active_document_parent_chunks(
        organization_id="org-1",
        bot_id="bot-1",
        supabase=_FilteringSupabase(),
    )

    assert [item.id for item in parents] == ["active-parent"]
    assert parents[0].ingestion_run_id == "run-active"


@pytest.mark.asyncio
async def test_adjacency_window_is_pinned_to_the_anchor_active_run() -> None:
    client = _FilteringSupabase()
    anchor = _parent("active-parent", "หมวดที่ 1 active", chunk_index=0)

    parents = await fetch_adjacent_parent_chunks(
        [anchor],
        organization_id="org-1",
        chunks_after=1,
        supabase=client,
    )

    assert [item.id for item in parents] == ["active-parent"]
    assert {item.ingestion_run_id for item in parents} == {"run-active"}


@pytest.mark.asyncio
async def test_stale_anchor_cannot_reopen_old_ingestion_context() -> None:
    client = _FilteringSupabase()
    stale = replace(
        _parent("old-parent", "หมวดที่ 1 old", chunk_index=0),
        ingestion_run_id="run-old",
    )

    parents = await fetch_adjacent_parent_chunks(
        [stale],
        organization_id="org-1",
        chunks_after=1,
        supabase=client,
    )

    assert parents == []


@pytest.mark.asyncio
async def test_runless_anchor_is_not_preserved_as_active_evidence() -> None:
    client = _FilteringSupabase()
    untrusted = replace(
        _parent("old-parent", "หมวดที่ 1 old", chunk_index=0),
        ingestion_run_id=None,
    )

    parents = await fetch_adjacent_parent_chunks(
        [untrusted],
        organization_id="org-1",
        chunks_after=1,
        supabase=client,
    )

    assert [item.id for item in parents] == ["active-parent"]
    assert {item.ingestion_run_id for item in parents} == {"run-active"}


@pytest.mark.asyncio
async def test_structure_index_cache_reads_parent_rows_only_on_cache_miss() -> None:
    clear_structure_index_cache()
    client = _FilteringSupabase()

    first, first_metrics = await load_active_structure_indexes(
        organization_id="org-1",
        bot_id="bot-1",
        supabase=client,
    )
    second, second_metrics = await load_active_structure_indexes(
        organization_id="org-1",
        bot_id="bot-1",
        supabase=client,
    )

    assert first[0] is second[0]
    assert first_metrics[0]["cache_hit"] is False
    assert first_metrics[0]["rows_read"] == 1
    assert second_metrics[0]["cache_hit"] is True
    assert second_metrics[0]["rows_read"] == 0
    assert client.table_calls.count("document_parent_chunks") == 1
    clear_structure_index_cache()


@pytest.mark.asyncio
async def test_active_run_change_builds_a_new_cache_key() -> None:
    clear_structure_index_cache()
    client = _FilteringSupabase()
    await load_active_structure_indexes(
        organization_id="org-1",
        bot_id="bot-1",
        supabase=client,
    )
    client.rows["documents"][0]["active_ingestion_run_id"] = "run-next"
    client.rows["document_parent_chunks"].append(
        {
            "id": "next-parent",
            "document_id": "doc-1",
            "organization_id": "org-1",
            "ingestion_run_id": "run-next",
            "chunk_index": 0,
            "text": "หมวดที่ 2 next",
            "page_start": 1,
            "page_end": 1,
        }
    )

    indexes, metrics = await load_active_structure_indexes(
        organization_id="org-1",
        bot_id="bot-1",
        supabase=client,
    )

    assert indexes[0].ingestion_run_id == "run-next"
    assert metrics[0]["cache_hit"] is False
    assert metrics[0]["rows_read"] == 1
    assert client.table_calls.count("document_parent_chunks") == 2
    clear_structure_index_cache()
