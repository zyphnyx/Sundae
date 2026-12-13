from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services.chunking import StructuredTextSegment
from app.services.docling_parser import (
    ParsedDocument,
    _decode_worker_result,
    _encode_worker_result,
)
from app.services.query_orchestrator import (
    build_semantic_query_plan,
    load_authorized_documents,
)
from app.services.semantic_query_planner import (
    AuthorizedDocument,
    PlannedField,
    SemanticDecision,
)
from app.services.title_identity import (
    TITLE_IDENTITY_VERSION,
    SourceTitleIdentity,
    extract_source_title_identities,
    literal_reference_in_query,
    matching_document_ids,
    title_phrase_in_query,
)
from scripts.backfill_source_title_identities import _load_manifest


def _identity(title: str, *, run_id: str = "run-1") -> SourceTitleIdentity:
    return SourceTitleIdentity(
        title=title,
        identity_kind="source_title",
        page_number=1,
        source_block_ids=("pymupdf:p1:b0:l0",),
        ingestion_run_id=run_id,
    )


def _document(
    document_id: str,
    filename: str,
    title: str,
    *,
    run_id: str = "run-1",
) -> AuthorizedDocument:
    return AuthorizedDocument(
        id=document_id,
        name=filename,
        status="ready",
        active_ingestion_run_id=run_id,
        title_identities=(_identity(title, run_id=run_id),),
    )


def _overview(*, document_ids=(), scope=None, document_reference_kind="unspecified") -> SemanticDecision:
    return SemanticDecision(
        intent="document_overview",
        operation="summarize",
        answer_shape="summary",
        cardinality="one",
        evidence_domains=("document_content",),
        retrieval_query="requested document overview",
        standalone_query="requested document overview",
        requested_fields=(PlannedField("summary", "key points"),),
        scope=scope or {},
        document_ids=tuple(document_ids),
        confidence=0.98,
        document_reference_kind=document_reference_kind,
    )


@pytest.mark.parametrize(
    ("title", "query"),
    (
        ("Aurora Transit Resilience Plan", "Summarize Aurora Transit Resilience Plan"),
        ("คู่มือ ระบบ คลังสินค้า", "ช่วยสรุป คู่มือระบบคลังสินค้า"),
    ),
)
def test_exact_source_title_matches_despite_unrelated_filename(title: str, query: str):
    document = _document("doc-a", "upload-7f31.pdf", title)

    assert matching_document_ids(query, (document,)) == ("doc-a",)


@pytest.mark.parametrize(("title", "acronym"), (
    ("Personal Data Protection Act", "PDPA"),
    ("California Consumer Privacy Act", "CCPA"),
))
def test_computed_uppercase_title_acronym_resolves_without_aliases(title, acronym):
    intended = _document("doc-a", "opaque-a.pdf", title)
    other = _document("doc-b", "opaque-b.pdf", "Maritime Cargo Handling Code", run_id="run-2")
    query = f"Under Article 6 of the {acronym}, what safeguards apply?"

    assert title_phrase_in_query(title, query)
    assert matching_document_ids(query, (intended, other), reference_text=acronym) == ("doc-a",)


def test_computed_acronym_remains_case_sensitive_and_ambiguity_preserving():
    first = _document("doc-a", "opaque-a.pdf", "Portable Device Protection Agreement")
    second = _document("doc-b", "opaque-b.pdf", "Public Data Processing Authority", run_id="run-2")

    assert matching_document_ids("Apply PDPA article 3", (first, second)) == ("doc-a", "doc-b")
    assert matching_document_ids("Apply pdpa article 3", (first, second)) == ()


# Independent safety/ventilation manuals, unrelated to evaluation documents.
_THAI_BOUNDARY_TITLES = (
    "แนวทางการรักษาความปลอดภัยของข้อมูลองค์กร",
    "คู่มือการตรวจสอบระบบระบายอากาศ",
)


@pytest.mark.parametrize("title", _THAI_BOUNDARY_TITLES)
@pytest.mark.parametrize("prefix", ("ตาม", "จาก", "ใน", "เกี่ยวกับ", "เรื่อง", "ฉบับ"))
def test_joined_thai_functional_prefix_resolves_only_the_named_document(title, prefix):
    intended = _document("doc-a", "opaque-a.pdf", title)
    other = _document("doc-b", "opaque-b.pdf", "แผนบำรุงรักษาสะพานไม้", run_id="run-2")
    for context in ("", "อ้างอิง: "):
        query = f"{context}{prefix}{title} มีข้อยกเว้นอะไรบ้าง"
        assert title_phrase_in_query(title, query)
        assert literal_reference_in_query(title, query)
        assert matching_document_ids(query, (intended, other)) == ("doc-a",)
        assert matching_document_ids(query, (intended, other), reference_text=title) == ("doc-a",)


@pytest.mark.parametrize("title", _THAI_BOUNDARY_TITLES)
@pytest.mark.parametrize("embedded_prefix", ("หน่วยงาน", "ติดตาม", "ออกจาก", "ภายใน", "กล่าวเรื่อง", "xตาม", "7จาก"))
def test_functional_prefix_must_itself_start_at_a_real_boundary(title, embedded_prefix):
    query = f"{embedded_prefix}{title} มีข้อยกเว้นอะไรบ้าง"
    document = _document("doc-a", "opaque-a.pdf", title)
    assert not title_phrase_in_query(title, query)
    assert not literal_reference_in_query(title, query)
    assert matching_document_ids(query, (document,)) == ()


@pytest.mark.parametrize("title", _THAI_BOUNDARY_TITLES)
@pytest.mark.parametrize("suffix", ("เพิ่มเติม", "Plus", "2"))
def test_joined_prefix_does_not_relax_the_title_right_boundary(title, suffix):
    short = _document("doc-short", "opaque-a.pdf", title)
    longer = _document("doc-long", "opaque-b.pdf", title + suffix)
    query = f"ตาม{title}{suffix} มีข้อยกเว้นอะไรบ้าง"
    assert not title_phrase_in_query(title, query)
    assert not literal_reference_in_query(title, query)
    assert matching_document_ids(query, (short, longer)) == ("doc-long",)


@pytest.mark.parametrize("query", ("เหมาะสม", "ตามเหมาะสม", "เรื่องเหมาะสม"))
def test_short_common_word_cannot_match_inside_an_unrelated_word(query):
    assert not literal_reference_in_query("สม", query)
    assert not title_phrase_in_query("สม", query)
    assert matching_document_ids(query, (_document("doc-a", "opaque-a.pdf", "สม"),)) == ()


def test_distinctiveness_is_still_required_after_a_functional_prefix():
    assert literal_reference_in_query("สม", "ตามสม")
    assert not title_phrase_in_query("สม", "ตามสม")
    assert matching_document_ids("ตามสม", (_document("doc-a", "opaque-a.pdf", "สม"),)) == ()


@pytest.mark.parametrize("title", ("Aurora Freight Manual", "2040 Harbor Handbook"))
def test_thai_functional_prefix_does_not_relax_latin_or_numeric_boundaries(title):
    assert not title_phrase_in_query(title, "ตาม" + title)
    assert title_phrase_in_query(title, "ตาม " + title)


@pytest.mark.parametrize("title", _THAI_BOUNDARY_TITLES)
def test_joined_functional_prefix_preserves_duplicate_title_ambiguity(title):
    first = _document("doc-a", "opaque-a.pdf", title)
    second = _document("doc-b", "opaque-b.pdf", title, run_id="run-2")
    assert matching_document_ids("จาก" + title, (first, second)) == ("doc-a", "doc-b")


@pytest.mark.asyncio
@pytest.mark.parametrize("title", _THAI_BOUNDARY_TITLES)
async def test_joined_reference_propagates_single_document_scope_to_semantic_plan(title):
    intended = _document("doc-a", "opaque-a.pdf", title)
    other = _document("doc-b", "opaque-b.pdf", "แผนบำรุงรักษาสะพานไม้", run_id="run-2")
    query = f"ตาม{title} กำหนดเวลาตรวจสอบเมื่อใด"

    async def planner(**_kwargs):
        return SemanticDecision(
            intent="fact_qa", operation="extract", answer_shape="scalar", cardinality="one",
            evidence_domains=("document_content",), retrieval_query=query, standalone_query=query,
            requested_fields=(PlannedField("deadline", "inspection deadline"),),
            document_ids=(other.id,), document_reference_kind="named", document_reference_text=title,
            confidence=.98,
        )

    plan = await build_semantic_query_plan(query, organization_id="org-a", bot_id="bot-a",
        authorized_documents=(intended, other), semantic_plan_fn=planner)
    assert plan.resolved_documents == (intended,)
    assert plan.answer_spec.scope["document"] == title
    assert plan.clarification_reason is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested_title", "filename"),
    (
        ("Aurora Transit Resilience Plan", "scan-001.pdf"),
        ("คู่มือระบบคลังสินค้า", "archive-002.pdf"),
    ),
)
async def test_server_title_match_overrides_model_filename_guess(
    requested_title: str,
    filename: str,
):
    intended = _document("doc-a", filename, requested_title)
    other = _document("doc-b", "named-by-user.pdf", "Other Source", run_id="run-2")

    async def planner(**_kwargs):
        return _overview(
            document_ids=(other.id,),
            scope={"document": requested_title},
        )

    plan = await build_semantic_query_plan(
        f"Summarize {requested_title}",
        organization_id="org-a",
        bot_id="bot-a",
        authorized_documents=(intended, other),
        semantic_plan_fn=planner,
    )

    assert plan.resolved_documents == (intended,)
    assert plan.direct_answer is None


@pytest.mark.asyncio
async def test_duplicate_source_title_requires_clarification():
    first = _document("doc-a", "upload-a.pdf", "Northwind Safety Manual")
    second = _document("doc-b", "upload-b.pdf", "Northwind Safety Manual", run_id="run-2")

    async def planner(**_kwargs):
        return _overview(document_ids=(first.id,), scope={"document": "Northwind Safety Manual"})

    plan = await build_semantic_query_plan(
        "Summarize Northwind Safety Manual",
        organization_id="org-a",
        bot_id="bot-a",
        authorized_documents=(first, second),
        semantic_plan_fn=planner,
    )

    assert plan.answer_contract.value == "CLARIFY"
    assert plan.resolved_documents == (first, second)


@pytest.mark.asyncio
async def test_exact_title_limits_metadata_many_to_the_proven_document():
    first = _document("doc-a", "opaque-a.pdf", "Aurora Transit Plan")
    second = _document("doc-b", "opaque-b.pdf", "Cobalt Warehouse Guide", run_id="run-2")

    async def planner(**_kwargs):
        return SemanticDecision(
            intent="document_metadata",
            operation="show",
            answer_shape="records",
            cardinality="many",
            evidence_domains=("document_metadata",),
            retrieval_query="",
            standalone_query="Show Aurora Transit Plan",
            document_ids=(),
            confidence=0.97,
        )

    plan = await build_semantic_query_plan(
        "Show Aurora Transit Plan",
        organization_id="org-a",
        bot_id="bot-a",
        authorized_documents=(first, second),
        semantic_plan_fn=planner,
    )

    assert plan.resolved_documents == (first,)
    assert "opaque-a.pdf" in (plan.direct_answer or "")
    assert "opaque-b.pdf" not in (plan.direct_answer or "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "missing_title",
    ("Silver Orchard Procedures", "คู่มือศูนย์กระจายสินค้าตะวันตก"),
)
async def test_explicit_unmatched_title_requires_clarification(missing_title: str):
    available = _document("doc-a", "available.pdf", "Available Operations Guide")

    async def planner(**_kwargs):
        return _overview(document_ids=(available.id,), scope={"document": missing_title})

    plan = await build_semantic_query_plan(
        f"Summarize {missing_title}",
        organization_id="org-a",
        bot_id="bot-a",
        authorized_documents=(available,),
        semantic_plan_fn=planner,
    )

    assert plan.answer_contract.value == "CLARIFY"
    assert plan.clarification_reason == "document_not_found"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    ("Summarize warehouse continuity practices", "สรุปแนวทางความปลอดภัยโดยรวม"),
)
async def test_generic_topical_summary_remains_bounded_to_authorized_inventory(query: str):
    first = _document("doc-a", "a.pdf", "Aurora Transit Plan")
    second = _document("doc-b", "b.pdf", "Cobalt Warehouse Guide", run_id="run-2")

    async def planner(**_kwargs):
        return _overview(document_ids=(first.id,), document_reference_kind="topical")

    plan = await build_semantic_query_plan(
        query,
        organization_id="org-a",
        bot_id="bot-a",
        authorized_documents=(first, second),
        semantic_plan_fn=planner,
    )

    assert {document.id for document in plan.resolved_documents} == {"doc-a", "doc-b"}
    assert plan.direct_answer is None


class _InventoryQuery:
    def __init__(self, client: "_InventoryClient", table: str):
        self.client = client
        self.table = table
        self.filters: list[tuple[str, object]] = []

    def select(self, columns: str):
        self.columns = columns
        return self

    def eq(self, column: str, value: object):
        self.filters.append(("eq", column, value))
        return self

    def contains(self, column: str, value: object):
        self.filters.append(("contains", column, value))
        return self

    def in_(self, column: str, value: object):
        self.filters.append(("in", column, value))
        return self

    def order(self, *_args, **_kwargs):
        return self

    def range(self, *_args):
        return self

    async def execute(self):
        self.client.calls.append((self.table, self.columns, tuple(self.filters)))
        return SimpleNamespace(data=self.client.rows[self.table])


class _InventoryClient:
    def __init__(self):
        self.calls = []
        self.rows = {
            "documents": [
                {
                    "id": "doc-a",
                    "name": "opaque-a.pdf",
                    "status": "ready",
                    "active_ingestion_run_id": "run-new",
                },
                {
                    "id": "doc-b",
                    "name": "opaque-b.pdf",
                    "status": "ready",
                    "active_ingestion_run_id": "run-b",
                },
            ],
            "document_title_identities": [
                {
                    "document_id": "doc-a",
                    "ingestion_run_id": "run-new",
                    "title": "Aurora Active Handbook",
                    "extractor_version": TITLE_IDENTITY_VERSION,
                    "identity_kind": "source_title",
                    "page_number": 1,
                    "source_block_ids": ["p1:b0"],
                    "candidate_order": 0,
                },
                {
                    "document_id": "doc-a",
                    "ingestion_run_id": "run-old",
                    "title": "Stale Handbook",
                    "identity_kind": "source_title",
                    "page_number": 1,
                    "source_block_ids": ["p1:b0"],
                    "candidate_order": 0,
                },
                {
                    "document_id": "doc-x",
                    "ingestion_run_id": "run-x",
                    "title": "Unauthorized Handbook",
                    "identity_kind": "source_title",
                    "page_number": 1,
                    "source_block_ids": ["p1:b0"],
                    "candidate_order": 0,
                },
                {
                    "document_id": "doc-a",
                    "ingestion_run_id": "run-b",
                    "title": "Cross-paired Handbook",
                    "identity_kind": "source_title",
                    "page_number": 1,
                    "source_block_ids": ["p1:b0"],
                    "candidate_order": 0,
                },
            ],
        }

    def table(self, name: str):
        return _InventoryQuery(self, name)


@pytest.mark.asyncio
async def test_inventory_transport_exposes_only_authorized_active_run_titles():
    client = _InventoryClient()

    documents = await load_authorized_documents(
        organization_id="org-a",
        bot_id="bot-a",
        supabase=client,
    )

    assert [identity.title for identity in documents[0].title_identities] == [
        "Aurora Active Handbook"
    ]
    assert documents[1].title_identities == ()
    document_call, identity_call = client.calls
    assert ("eq", "organization_id", "org-a") in document_call[2]
    assert ("contains", "bot_ids", ["bot-a"]) in document_call[2]
    assert ("eq", "organization_id", "org-a") in identity_call[2]


@pytest.mark.parametrize(
    "heading",
    ("Aurora Transit Resilience Plan", "คู่มือ ระบบ คลังสินค้า"),
)
def test_parser_helper_transport_reconstructs_title_provenance(heading: str):
    parsed = ParsedDocument(
        segments=[
            StructuredTextSegment(
                heading,
                page_start=1,
                page_end=1,
                source_block_ids=("pymupdf:p1:b0:l0",),
            ),
            StructuredTextSegment(
                "Body text with a complete sentence.",
                page_start=2,
                page_end=2,
                source_block_ids=("pymupdf:p2:b0:l0",),
            ),
        ],
        text_char_count=len(heading) + len("Body text with a complete sentence."),
        page_count=2,
    )

    decoded = _decode_worker_result(
        _encode_worker_result(parsed, include_canonical_text=False),
        include_canonical_text=False,
    )

    assert decoded.title_identities == extract_source_title_identities(decoded.segments)
    assert decoded.title_identities[0].title == heading
    assert decoded.title_identities[0].source_block_ids == ("pymupdf:p1:b0:l0",)


def test_backfill_manifest_requires_pinned_active_runs(tmp_path):
    manifest = tmp_path / "title-backfill.json"
    manifest.write_text(
        """{
          "title_identity_version": "VERSION",
          "organization_id": "org-a",
          "documents": [
            {"id": "doc-a", "active_ingestion_run_id": "run-a",
             "source_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
            {"id": "doc-b", "active_ingestion_run_id": "run-b",
             "source_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}
          ]
        }""".replace("VERSION", TITLE_IDENTITY_VERSION),
        encoding="utf-8",
    )

    organization_id, documents = _load_manifest(manifest)

    assert organization_id == "org-a"
    assert documents == (
        {
            "id": "doc-a",
            "active_ingestion_run_id": "run-a",
            "source_sha256": "a" * 64,
        },
        {
            "id": "doc-b",
            "active_ingestion_run_id": "run-b",
            "source_sha256": "b" * 64,
        },
    )


@pytest.mark.parametrize(
    "documents",
    (
        '[{"id":"doc-a","active_ingestion_run_id":"run-a",'
        '"source_sha256":"not-a-sha"}]',
        '[{"id":"doc-a","active_ingestion_run_id":"",'
        '"source_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]',
        '[{"id":"doc-a","active_ingestion_run_id":"run-a",'
        '"source_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},'
        '{"id":"doc-a","active_ingestion_run_id":"run-b",'
        '"source_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}]',
    ),
)
def test_backfill_manifest_rejects_unpinned_or_duplicate_documents(tmp_path, documents):
    manifest = tmp_path / "invalid-title-backfill.json"
    manifest.write_text(
        "{"
        f'"title_identity_version":"{TITLE_IDENTITY_VERSION}",'
        '"organization_id":"org-a",'
        f'"documents":{documents}'
        "}",
        encoding="utf-8",
    )

    with pytest.raises(SystemExit):
        _load_manifest(manifest)


def test_backfill_manifest_rejects_superseded_title_extractor(tmp_path):
    manifest = tmp_path / "stale-title-backfill.json"
    manifest.write_text('{"title_identity_version":"source-title-v1"}', encoding="utf-8")
    with pytest.raises(SystemExit, match="version"):
        _load_manifest(manifest)


# COMPOSITE_TITLE_FILENAME_ACRONYM_MISMATCH: independent source-observed identities.
@pytest.mark.parametrize('title', ['Harbor Safety Notice', 'ประกาศความปลอดภัยท่าเรือ'])
@pytest.mark.parametrize('prefix', [False, True])
@pytest.mark.parametrize('token,count', [('NWA', 1), ('XYZ', 0), ('TH', 0),
                                       ('EN', 0), ('PDF', 0), ('DOC', 0), ('TXT', 0),
                                       ('nwa', 0), ('Plus', 0)])
def test_composite_title_filename_acronym_is_bounded(title, prefix, token, count):
    document = _document('doc-a', 'nwa-th-en-pdf-doc-txt-harbor.pdf', title)
    reference = f'{token} {title}' if prefix else f'{title} {token}'
    query = f'According to {reference}, describe inspection.'
    assert matching_document_ids(query, (document,), reference_text=reference) == (('doc-a',) if count else ())


@pytest.mark.asyncio
@pytest.mark.parametrize('title', ['Harbor Safety Notice', 'ประกาศความปลอดภัยท่าเรือ'])
@pytest.mark.parametrize('other_token,token,expected', [
    ('sbp', 'NWA', ('doc-a',)), ('nwa', 'NWA', ('doc-a', 'doc-b')),
    ('sbp', 'XYZ', ()), ('sbp', 'TH', ()),
])
async def test_composite_reference_scope_and_ambiguity(title, other_token, token, expected):
    documents = (_document('doc-a', 'nwa-safety-notice-th.pdf', title),
                 _document('doc-b', f'{other_token}-safety-notice.pdf', title, run_id='run-2'))
    reference = f'{title} {token}'
    query = f'According to {reference}, describe inspection.'
    assert matching_document_ids(query, documents, reference_text=reference) == expected

    async def planner(**kwargs):
        return SemanticDecision(intent='fact_qa', operation='extract', answer_shape='scalar',
            cardinality='one', evidence_domains=('document_content',), retrieval_query=query,
            standalone_query=query, requested_fields=(PlannedField('inspection', 'inspection'),),
            document_reference_kind='named', document_reference_text=reference,
            subject=reference, scope={'document': reference, 'subject': reference}, confidence=.98)

    plan = await build_semantic_query_plan(query, organization_id='org-a', bot_id='bot-a',
        authorized_documents=documents, semantic_plan_fn=planner)
    if len(expected) == 1:
        assert tuple(d.id for d in plan.resolved_documents) == expected
        assert plan.clarification_reason is None
        assert plan.answer_spec.scope['document'] == title
        assert 'subject' not in plan.answer_spec.scope
        # Identity evidence must survive into runtime ownership, even when the
        # leaf does not repeat the document heading or filename acronym.
        from app.services.lean_answer import _parent_ownership
        from types import SimpleNamespace
        parent = SimpleNamespace(id='leaf', document_id='doc-a', ingestion_run_id='run-1',
                                 document_name=documents[0].name, text='Inspection occurs weekly.')
        runtime = SimpleNamespace(plan=plan, rag_result=SimpleNamespace(retrieval_trace={}))
        assert _parent_ownership(runtime, parent).accepted
        foreign = SimpleNamespace(**{**vars(parent), 'document_id': 'outside'})
        assert not _parent_ownership(runtime, foreign).accepted
        assert plan.answer_spec.scope['document_edition_reference'] == reference
    else:
        assert plan.clarification_reason == ('multiple_documents' if expected else 'document_not_found')


@pytest.mark.parametrize('title', ['Harbor Safety Notice', 'ประกาศความปลอดภัยท่าเรือ'])
@pytest.mark.parametrize('stale', [False, True])
def test_composite_reference_requires_active_identity_and_bounded_filename(title, stale):
    document = _document('doc-a', 'xnway-harbor.pdf' if not stale else 'nwa-harbor.pdf', title)
    if stale:
        from dataclasses import replace
        document = replace(document, title_identities=(_identity(title, run_id='retired'),))
    reference = title + ' NWA'
    assert matching_document_ids('According to ' + reference + ', describe inspection.',
                                 (document,), reference_text=reference) == ()


@pytest.mark.parametrize('year,edition,expected', [('2031', '4', ('doc-a',)),
                                                 ('2032', '4', ()), ('2031', '5', ())])
def test_composite_identity_keeps_year_and_edition_conjunctive(year, edition, expected):
    document = _document('doc-a', 'nwa-harbor-2031-edition-4.pdf', 'Harbor Safety Notice')
    reference = f'Harbor Safety Notice NWA year {year} edition {edition}'
    assert matching_document_ids('According to ' + reference + ', describe inspection.',
                                 (document,), reference_text=reference) == expected


@pytest.mark.parametrize('title', ['Harbor Safety Notice', 'ประกาศความปลอดภัยท่าเรือ'])
def test_composite_acronym_requires_uppercase_in_raw_query(title):
    document = _document('doc-a', 'nwa-harbor.pdf', title)
    assert matching_document_ids(f'According to {title} nwa, describe inspection.',
                                 (document,), reference_text=title + ' NWA') == ()


@pytest.mark.parametrize('title', ['Harbor Safety Notice', 'ประกาศความปลอดภัยท่าเรือ'])
@pytest.mark.parametrize('year,edition,expected', [('2031', '4', ('doc-a',)),
                                                 ('2032', '4', ()), ('2031', '5', ())])
def test_composite_surrounding_periods_are_conjunctive(title, year, edition, expected):
    document = _document('doc-a', 'nwa-harbor-2031-edition-4.pdf', title)
    reference = title + ' NWA'
    query = f'According to {year} {reference} edition {edition}, describe inspection.'
    assert matching_document_ids(query, (document,), reference_text=reference) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize('title', ['Harbor Safety Notice', 'ประกาศความปลอดภัยท่าเรือ'])
@pytest.mark.parametrize('scope_key', ['document', 'document_name', 'file', 'file_name'])
async def test_composite_scope_without_reference_text_is_normalized(title, scope_key):
    documents = (_document('doc-a', 'nwa-harbor.pdf', title),
                 _document('doc-b', 'sbp-harbor.pdf', title, run_id='run-2'))
    reference = title + ' NWA'
    query = f'According to {reference}, describe inspection.'

    async def planner(**kwargs):
        return SemanticDecision(intent='fact_qa', operation='extract', answer_shape='scalar',
            cardinality='one', evidence_domains=('document_content',), retrieval_query=query,
            standalone_query=query, requested_fields=(PlannedField('inspection', 'inspection'),),
            document_reference_kind='named', document_reference_text=None,
            subject=reference, scope={scope_key: reference, 'subject': reference}, confidence=.98)

    plan = await build_semantic_query_plan(query, organization_id='org-a', bot_id='bot-a',
        authorized_documents=documents, semantic_plan_fn=planner)
    assert tuple(d.id for d in plan.resolved_documents) == ('doc-a',)
    assert plan.clarification_reason is None
    assert plan.answer_spec.scope['document'] == title
    assert plan.answer_spec.scope['document_edition_reference'] == reference
    assert 'subject' not in plan.answer_spec.scope


@pytest.mark.parametrize('title', ['Harbor Safety Notice', 'ประกาศความปลอดภัยท่าเรือ'])
@pytest.mark.parametrize('prefix', [False, True])
def test_composite_acronym_case_is_bound_to_reference_occurrence(title, prefix):
    doc = _document('target', 'nwa-harbor.pdf', title)
    ref = f'NWA {title}' if prefix else f'{title} NWA'
    written = f'nwa {title}' if prefix else f'{title} nwa'
    query = f'According to {written}, compare the NWA organization.'
    assert matching_document_ids(query, (doc,), reference_text=ref) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize('title', ['Harbor Safety Notice', 'ประกาศความปลอดภัยท่าเรือ'])
@pytest.mark.parametrize('edition,expected', [('4', ()), ('5', ('nwa',))])
async def test_scope_only_composite_preserves_surrounding_year_and_edition(title, edition, expected):
    ref = title + ' NWA'
    query = f'According to 2031 {ref} edition 5, describe inspection.'
    documents = (_document('nwa', f'nwa-harbor-2031-edition-{edition}.pdf', title),
                 _document('sbp', f'sbp-harbor-2031-edition-{edition}.pdf', title, run_id='run-2'))
    async def planner(**kwargs):
        return SemanticDecision(intent='fact_qa', operation='extract', answer_shape='scalar',
            cardinality='one', evidence_domains=('document_content',), retrieval_query=query,
            standalone_query=query, requested_fields=(PlannedField('inspection', 'inspection'),),
            document_reference_kind='none', document_reference_text=None,
            scope={'document': ref, 'subject': ref}, subject=ref, confidence=.98)
    from app.services.title_identity import document_edition_reference_in_query
    edition_request = document_edition_reference_in_query(query, documents, reference_text=ref)
    assert edition_request and set(edition_request[1]) == {('year', '2031'), ('edition', '5')}
    plan = await build_semantic_query_plan(query, organization_id='org', bot_id='bot',
        authorized_documents=documents, semantic_plan_fn=planner)
    assert tuple(d.id for d in plan.resolved_documents) == expected
    if expected:
        assert plan.clarification_reason is None
        assert plan.answer_spec.scope['document'] == title
        assert 'subject' not in plan.answer_spec.scope
        assert ref in plan.answer_spec.scope['document_edition_reference']
    else:
        assert plan.clarification_reason == 'document_not_found'


def test_parenthesized_title_and_decimal_filename_resolves_without_bogus_year_mismatch():
    doc = _document('doc-harbor', '1804.09215v3.pdf', 'Harbor Operations Manual')
    other = _document('doc-other', 'orchard-guide.pdf', 'Orchard Operations Manual', run_id='run-2')
    reference = "'Harbor Operations Manual' (1804.09215v3.pdf)"
    query = f"In {reference}, which valve sequence is specified?"

    assert matching_document_ids(query, (doc, other), reference_text=reference) == ('doc-harbor',)
    from app.services.title_identity import document_edition_reference_in_query
    assert document_edition_reference_in_query(query, (doc, other), reference_text=reference) is None


def test_parenthesized_wrong_extension_is_rejected():
    doc = _document('doc-harbor', '1804.09215v3.pdf', 'Harbor Operations Manual')
    reference = "'Harbor Operations Manual' (1804.09215v3.docx)"
    query = f"In {reference}, which valve sequence is specified?"
    assert matching_document_ids(query, (doc,), reference_text=reference) == ()


@pytest.mark.parametrize('inner,expected', [
    ('HP Catalog', ('doc-th',)),
    ('HSN', ('doc-th',)),
    ('ZX Unknown', ()),
])
def test_parenthesized_subtitle_or_acronym_requires_same_document_ownership(inner, expected):
    from dataclasses import replace

    doc = _document('doc-th', 'hp_catalog_guide.pdf', 'คู่มือระบบบัญชีท่าเรือ')
    doc = replace(
        doc,
        title_identities=(
            _identity('คู่มือระบบบัญชีท่าเรือ'),
            _identity('Harbor Service Network'),
        ),
    )
    reference = f"คู่มือระบบบัญชีท่าเรือ ({inner})"
    query = f"ตาม{reference} มีขั้นตอนตรวจรับอย่างไร"
    assert matching_document_ids(query, (doc,), reference_text=reference) == expected


def test_parenthesized_conflicting_outer_and_inner_document_is_rejected():
    doc_a = _document('doc-a', '1804.09215v3.pdf', 'Harbor Operations Manual')
    doc_b = _document('doc-b', 'orchard-guide.pdf', 'Orchard Operations Manual', run_id='run-2')
    reference = "'Orchard Operations Manual' (1804.09215v3.pdf)"
    query = f"In {reference}, which valve sequence is specified?"
    assert matching_document_ids(query, (doc_a, doc_b), reference_text=reference) == ()


@pytest.mark.parametrize('active_title,ref_title,query', [
    (
        'พระราชบัญญัติคุ้มครองท่าเรือ พ.ศ. 2565',
        'พ.ร.บ. คุ้มครองท่าเรือ พ.ศ. ๒๕๖๕',
        'ตามพ.ร.บ.คุ้มครองท่าเรือ พ.ศ. 2565 กำหนดหน้าที่ไว้อย่างไร',
    ),
    (
        'พระราชกำหนดการเดินเรือพาณิชย์ พ.ศ. 2564',
        'พ.ร.ก. การเดินเรือพาณิชย์ พ.ศ. 2564',
        'พ.ร.ก. การเดินเรือพาณิชย์ พ.ศ. 2564 ใช้บังคับกับเรือประเภทใด',
    ),
    (
        'พระราชกฤษฎีกาจัดตั้งนิคมท่าเรือ พ.ศ. 2563',
        'พ.ร.ฎ. จัดตั้งนิคมท่าเรือ พ.ศ. ๒๕๖๓',
        'ตามพ.ร.ฎ. จัดตั้งนิคมท่าเรือ พ.ศ. ๒๕๖๓ มีคณะกรรมการกี่คน',
    ),
])
def test_thai_statutory_abbreviations_and_digit_scripts_match_active_titles(active_title, ref_title, query):
    doc = _document('doc-law', 'harbor-statute.pdf', active_title)
    assert matching_document_ids(query, (doc,), reference_text=ref_title) == ('doc-law',)


def test_thai_statutory_abbreviation_still_enforces_edition_year():
    doc = _document('doc-law', 'harbor-statute.pdf', 'พระราชบัญญัติคุ้มครองท่าเรือ พ.ศ. 2565')
    ref = 'พ.ร.บ. คุ้มครองท่าเรือ พ.ศ. 2566'
    query = f'ตาม{ref} กำหนดหน้าที่ไว้อย่างไร'
    assert matching_document_ids(query, (doc,), reference_text=ref) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize('query,ref_text,expected_id,expected_reason', [
    (
        "In 'Harbor Operations Manual' (1804.09215v3.pdf), which valve sequence is specified?",
        "'Harbor Operations Manual' (1804.09215v3.pdf)",
        'doc-harbor',
        None,
    ),
    (
        "In 'Harbor Operations Manual' (1804.09215v3.docx), which valve sequence is specified?",
        "'Harbor Operations Manual' (1804.09215v3.docx)",
        None,
        'document_not_found',
    ),
    (
        'ตามพ.ร.บ. คุ้มครองท่าเรือ พ.ศ. 2565 กำหนดหน้าที่ไว้อย่างไร',
        'พ.ร.บ. คุ้มครองท่าเรือ พ.ศ. 2565',
        'doc-law',
        None,
    ),
    (
        'ตามพ.ร.บ. คุ้มครองท่าเรือ พ.ศ. 2566 กำหนดหน้าที่ไว้อย่างไร',
        'พ.ร.บ. คุ้มครองท่าเรือ พ.ศ. 2566',
        None,
        'document_not_found',
    ),
])
async def test_query_orchestrator_end_to_end_mixed_parenthesized_and_thai_statutory(
    query, ref_text, expected_id, expected_reason,
):
    documents = (
        _document('doc-harbor', '1804.09215v3.pdf', 'Harbor Operations Manual'),
        _document('doc-law', 'harbor-statute.pdf', 'พระราชบัญญัติคุ้มครองท่าเรือ พ.ศ. 2565', run_id='run-2'),
    )

    async def planner(**kwargs):
        return SemanticDecision(
            intent='fact_qa',
            operation='extract',
            answer_shape='scalar',
            cardinality='one',
            evidence_domains=('document_content',),
            retrieval_query=query,
            standalone_query=query,
            requested_fields=(PlannedField('rule', 'Requested rule'),),
            document_reference_kind='named',
            document_reference_text=ref_text,
            subject='rule',
            scope={'document': ref_text},
            confidence=0.98,
        )

    plan = await build_semantic_query_plan(
        query,
        organization_id='org-a',
        bot_id='bot-a',
        authorized_documents=documents,
        semantic_plan_fn=planner,
    )
    if expected_id:
        assert tuple(d.id for d in plan.resolved_documents) == (expected_id,)
        assert plan.clarification_reason is None
    else:
        assert plan.resolved_documents == ()
        assert plan.clarification_reason == expected_reason


def _cross_lingual_synthetic_inventory() -> tuple[AuthorizedDocument, ...]:
    return (
        _document('d-ver', '2.-คู่มือการปฏิบัติงาน-v.06.pdf', 'คู่มือการปฏิบัติงาน'),
        _document('d-date', '20260324-harbor-report-2025-th.pdf', 'รายงานประจำปี 2568', run_id='run-2'),
        _document('d-form', '56-1_One_Report_2567.pdf', 'แบบ 56-1 One Report ประจำปี 2567', run_id='run-3'),
        _document('d-code', 'T_0052.pdf', 'มาตรฐานการท่าเรือ', run_id='run-4'),
        _document('d-iso', '2026-03-24-orchard-report-2025-th.pdf', 'รายงานสวนผลไม้ 2568', run_id='run-5'),
        _document('d-paren', 'Harbor Policy (Revised).pdf', 'นโยบายท่าเรือปรับปรุง', run_id='run-6'),
        _document('d-plain', 'harbor_charter.pdf', 'ข้อบังคับท่าเรือ', run_id='run-7'),
    )


@pytest.mark.parametrize(('query', 'ref_text', 'expected'), [
    (
        'In the Harbor Annual Report 2025 (20260324-harbor-report-2025-th.pdf), what was cargo?',
        'Harbor Annual Report 2025 (20260324-harbor-report-2025-th.pdf)',
        ('d-date',),
    ),
    (
        'In Form 56-1 One Report 2024 (56-1_One_Report_2567.pdf), who is director?',
        'Form 56-1 One Report 2024 (56-1_One_Report_2567.pdf)',
        ('d-form',),
    ),
    (
        'In the Orchard Report 2025 (2026-03-24-orchard-report-2025-th.pdf), what is yield?',
        'Orchard Report 2025 (2026-03-24-orchard-report-2025-th.pdf)',
        ('d-iso',),
    ),
    (
        'According to the file T_0052.pdf, what is clearance?',
        'the file T_0052.pdf',
        ('d-code',),
    ),
    (
        'According to T_0052.pdf file, what is clearance?',
        'T_0052.pdf file',
        ('d-code',),
    ),
    (
        'In Harbor Standard: T_0052.pdf, what is clearance?',
        'Harbor Standard: T_0052.pdf',
        ('d-code',),
    ),
    (
        'In Harbor Standard - T_0052.pdf, what is clearance?',
        'Harbor Standard - T_0052.pdf',
        ('d-code',),
    ),
    (
        'In Harbor Policy (Harbor Policy (Revised).pdf), what is rule 1?',
        'Harbor Policy (Harbor Policy (Revised).pdf)',
        ('d-paren',),
    ),
    (
        'In the Operations Manual (2.-คู่มือการปฏิบัติงาน-v.06.pdf), what is step 1?',
        'Operations Manual',
        ('d-ver',),
    ),
    (
        'In the Harbor Standard (filename: T_0052.pdf), what is clearance?',
        'Harbor Standard',
        ('d-code',),
    ),
    (
        'In 2025, T_0052.pdf states what rule?',
        'T_0052.pdf',
        ('d-code',),
    ),
    (
        'According to T_0052.pdf, 2025 targets are what?',
        'T_0052.pdf',
        ('d-code',),
    ),
])
def test_cross_lingual_explicit_filename_positive_controls(query, ref_text, expected):
    assert matching_document_ids(query, _cross_lingual_synthetic_inventory(), reference_text=ref_text) == expected


@pytest.mark.parametrize(('query', 'ref_text'), [
    (
        'In the Harbor Annual Report 2026 (20260324-harbor-report-2025-th.pdf), what was cargo?',
        'Harbor Annual Report 2026 (20260324-harbor-report-2025-th.pdf)',
    ),
    (
        'In the Orchard Report 2026 (2026-03-24-orchard-report-2025-th.pdf), what is yield?',
        'Orchard Report 2026 (2026-03-24-orchard-report-2025-th.pdf)',
    ),
    (
        'In the Operations Manual Version 7 (2.-คู่มือการปฏิบัติงาน-v.06.pdf), what is step 1?',
        'Operations Manual Version 7 (2.-คู่มือการปฏิบัติงาน-v.06.pdf)',
    ),
    (
        'In the Operations Manual (2.-คู่มือการปฏิบัติงาน-v.06.docx), what is step 1?',
        'Operations Manual (2.-คู่มือการปฏิบัติงาน-v.06.docx)',
    ),
    (
        'In missing_harbor.pdf, what is rule 1?',
        'missing_harbor.pdf',
    ),
    (
        'In นโยบายท่าเรือปรับปรุง (T_0052.pdf), what is clearance?',
        'นโยบายท่าเรือปรับปรุง (T_0052.pdf)',
    ),
    (
        'Summarize Harbor Emergency Guide, not T_0052.pdf.',
        'Harbor Emergency Guide, not T_0052.pdf',
    ),
    (
        'According to the 2025 harbor_charter.pdf, what is rule 3?',
        'harbor_charter.pdf',
    ),
])
def test_cross_lingual_explicit_filename_negative_controls(query, ref_text):
    assert matching_document_ids(query, _cross_lingual_synthetic_inventory(), reference_text=ref_text) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(('query', 'ref_text', 'scope', 'expected_id', 'expected_reason'), [
    (
        'In the Operations Manual (2.-คู่มือการปฏิบัติงาน-v.06.pdf), what is step 1?',
        'Operations Manual',
        {},
        'd-ver',
        None,
    ),
    (
        'In the Harbor Standard, specifically T_0052.pdf, what is voltage?',
        'Harbor Standard',
        {'document': 'T_0052.pdf'},
        'd-code',
        None,
    ),
    (
        'In Form 56-1 One Report 2024 (56-1_One_Report_2567.pdf), who is director?',
        'Form 56-1 One Report 2024 (56-1_One_Report_2567.pdf)',
        {'document': 'Form 56-1 One Report 2024 (56-1_One_Report_2567.pdf)'},
        'd-form',
        None,
    ),
    (
        'In the Harbor Annual Report 2026 (20260324-harbor-report-2025-th.pdf), what was cargo?',
        'Harbor Annual Report 2026 (20260324-harbor-report-2025-th.pdf)',
        {'document': 'Harbor Annual Report 2026 (20260324-harbor-report-2025-th.pdf)'},
        None,
        'document_not_found',
    ),
    (
        'In Operations Manual (2.-คู่มือการปฏิบัติงาน-v.06.docx), what is step 1?',
        'Operations Manual (2.-คู่มือการปฏิบัติงาน-v.06.docx)',
        {'document': 'Operations Manual (2.-คู่มือการปฏิบัติงาน-v.06.docx)'},
        None,
        'document_not_found',
    ),
])
async def test_query_orchestrator_cross_lingual_explicit_filename_routing(
    query, ref_text, scope, expected_id, expected_reason,
):
    documents = _cross_lingual_synthetic_inventory()

    async def planner(**kwargs):
        return SemanticDecision(
            intent='fact_qa',
            operation='extract',
            answer_shape='scalar',
            cardinality='one',
            evidence_domains=('document_content',),
            retrieval_query=query,
            standalone_query='What is step 1 in Operations Manual?',
            requested_fields=(PlannedField('rule', 'Requested rule'),),
            document_reference_kind='named',
            document_reference_text=ref_text,
            subject='rule',
            scope=scope,
            confidence=0.98,
        )

    plan = await build_semantic_query_plan(
        query,
        organization_id='org-a',
        bot_id='bot-a',
        authorized_documents=documents,
        semantic_plan_fn=planner,
    )
    if expected_id:
        assert tuple(d.id for d in plan.resolved_documents) == (expected_id,)
        assert plan.verified_document_ids == (expected_id,)
        assert plan.clarification_reason is None
    else:
        assert plan.resolved_documents == ()
        assert plan.clarification_reason == expected_reason


@pytest.mark.asyncio
async def test_narrow_locator_by_ownership_preserves_verified_document_ids_when_standalone_drops_filename():
    from app.services.answer_spec import AnswerShape, AnswerSpecification
    from app.services.lean_retrieval import _narrow_locator_by_ownership
    from app.services.locator_resolver import resolve_locator_plan_against_parents
    from app.services.query_orchestrator import QueryPlan
    from app.services.vector_search import RetrievedParentChunk
    from app.utils.document_structure import build_locator_plan
    from app.utils.query_intent import QueryClassification, QueryIntent

    doc = _document('d-ver', '2.-คู่มือการปฏิบัติงาน-v.06.pdf', 'คู่มือการปฏิบัติงาน')
    other = _document('d-other', 'other.pdf', 'Other Guide', run_id='run-2')
    p_ver = RetrievedParentChunk(
        id='p-v1',
        document_id='d-ver',
        document_name='2.-คู่มือการปฏิบัติงาน-v.06.pdf',
        ingestion_run_id='run-1',
        chunk_index=0,
        page_start=1,
        text='Section 2 Safety\nCheck harbor valves before sailing.',
    )
    p_other = RetrievedParentChunk(
        id='p-o1',
        document_id='d-other',
        document_name='other.pdf',
        ingestion_run_id='run-2',
        chunk_index=0,
        page_start=1,
        text='Section 2 Safety\nUnrelated other guide.',
    )
    standalone = 'According to Operations Manual, what does Section 2 state?'
    locator = resolve_locator_plan_against_parents(build_locator_plan(standalone), [p_ver, p_other])
    plan = QueryPlan(
        original_query='According to Operations Manual (2.-คู่มือการปฏิบัติงาน-v.06.pdf), what does Section 2 state?',
        standalone_query=standalone,
        classification=QueryClassification(intent=QueryIntent.SECTION_LOOKUP, confidence=0.95, reason='test'),
        effective_classification=QueryClassification(intent=QueryIntent.SECTION_LOOKUP, confidence=0.95, reason='test'),
        answer_spec=AnswerSpecification(AnswerShape.RECORD, scope={'document': 'Operations Manual'}),
        resolved_documents=(doc, other),
        verified_document_ids=('d-ver',),
    )
    trace: dict = {'candidate_decisions': []}
    proofs: dict = {}
    narrowed = await _narrow_locator_by_ownership(
        locator=locator,
        parents=[p_ver, p_other],
        plan=plan,
        authorized_document_ids=('d-ver', 'd-other'),
        trace=trace,
        proof_context=proofs,
        organization_id='org-a',
        bot_id='bot-a',
        supabase=None,
    )
    assert narrowed is not None
    assert [a.document_id for a in narrowed.resolutions[0].selected] == ['d-ver']


@pytest.mark.asyncio
async def test_thai_preposition_locator_boundaries_and_planner_wrapped_reference_recovery():
    """Valid Thai prepositions, locator suffixes, attached filename prefixes, and planner wrappers resolve cleanly."""
    doc_orchard = _document("doc-orchard", "orchard-reg.pdf", "ระเบียบสวนผลไม้")
    doc_harbor = _document("doc-harbor", "harbor-safety.pdf", "คู่มือความปลอดภัยท่าเรือ")
    doc_beacon = _document("doc-beacon", "Beacon_Std_2025.pdf", "มาตรฐานหอสัญญาณ")
    doc_harbor_file = _document("doc-harbor-file", "Harbor_Std_402.pdf", "Harbor Standard 402")
    inventory = (doc_orchard, doc_harbor, doc_beacon, doc_harbor_file)

    # Positive 1 (Orchard): joined Thai preposition "ภายใต้" + trailing locator "มาตรา 12".
    assert matching_document_ids("ภายใต้ระเบียบสวนผลไม้มาตรา 12 กำหนดอย่างไร", inventory) == ("doc-orchard",)

    # Positive 2 (Harbor): planner wrapped "ตาม... ข้อ 4.2" in document_reference_text.
    q_harbor = "ตามคู่มือความปลอดภัยท่าเรือ ข้อ 4.2 ต้องตรวจอะไร"

    async def harbor_planner(**kwargs):
        return SemanticDecision(
            intent="fact_qa",
            operation="extract",
            answer_shape="scalar",
            cardinality="one",
            evidence_domains=("document_content",),
            retrieval_query=q_harbor,
            standalone_query=q_harbor,
            requested_fields=(PlannedField("inspection", "Inspection rule"),),
            document_reference_kind="named",
            document_reference_text="ตามคู่มือความปลอดภัยท่าเรือ ข้อ 4.2",
            scope={"document": "ตามคู่มือความปลอดภัยท่าเรือ ข้อ 4.2"},
            confidence=0.95,
        )

    harbor_plan = await build_semantic_query_plan(
        q_harbor,
        organization_id="org-a",
        bot_id="bot-a",
        authorized_documents=inventory,
        semantic_plan_fn=harbor_planner,
    )
    assert tuple(d.id for d in harbor_plan.resolved_documents) == ("doc-harbor",)
    assert harbor_plan.verified_document_ids == ("doc-harbor",)
    assert harbor_plan.clarification_reason is None

    # Positive 3 (Beacon): query proves "มาตรฐานหอสัญญาณ 2568" while planner copies inventory filename wrapper.
    q_beacon = "จากมาตรฐานหอสัญญาณ 2568 ต้องรายงานภายในกี่วัน"

    async def beacon_planner(**kwargs):
        return SemanticDecision(
            intent="fact_qa",
            operation="extract",
            answer_shape="scalar",
            cardinality="one",
            evidence_domains=("document_content",),
            retrieval_query=q_beacon,
            standalone_query=q_beacon,
            requested_fields=(PlannedField("deadline", "Reporting deadline"),),
            document_reference_kind="named",
            document_reference_text="มาตรฐานหอสัญญาณ (Beacon_Std_2025.pdf)",
            scope={"document": "มาตรฐานหอสัญญาณ (Beacon_Std_2025.pdf)"},
            confidence=0.95,
        )

    beacon_plan = await build_semantic_query_plan(
        q_beacon,
        organization_id="org-a",
        bot_id="bot-a",
        authorized_documents=inventory,
        semantic_plan_fn=beacon_planner,
    )
    assert tuple(d.id for d in beacon_plan.resolved_documents) == ("doc-beacon",)
    assert beacon_plan.verified_document_ids == ("doc-beacon",)
    assert beacon_plan.clarification_reason is None

    # Positive 4: joined Thai artifact prefix before explicit filename ("ตามไฟล์Harbor_Std_402.pdf").
    q_file = "ตามไฟล์Harbor_Std_402.pdf ต้องตรวจอะไร"
    assert matching_document_ids(q_file, inventory, reference_text="ตามไฟล์Harbor_Std_402.pdf") == ("doc-harbor-file",)
    assert matching_document_ids(q_file, inventory) == ("doc-harbor-file",)


@pytest.mark.asyncio
async def test_planner_reference_recovery_preserves_wrong_edition_missing_doc_and_ambiguity():
    """Wrong edition/year, missing filename, conflicting literal reference, and non-boundary substrings stay fail-closed."""
    doc_orchard = _document("doc-orchard", "orchard-reg.pdf", "ระเบียบสวนผลไม้")
    doc_harbor = _document("doc-harbor", "harbor-safety.pdf", "คู่มือความปลอดภัยท่าเรือ")
    doc_beacon = _document("doc-beacon", "Beacon_Std_2025.pdf", "มาตรฐานหอสัญญาณ")
    doc_short = _document("doc-short", "short-manual.pdf", "คู่มือความปลอดภัย")
    doc_harbor_file = _document("doc-harbor-file", "Harbor_Std_402.pdf", "Harbor Standard 402")
    inventory = (doc_orchard, doc_beacon, doc_harbor_file)

    async def run_plan(query: str, ref_text: str, docs=inventory):
        async def planner(**kwargs):
            return SemanticDecision(
                intent="fact_qa",
                operation="extract",
                answer_shape="scalar",
                cardinality="one",
                evidence_domains=("document_content",),
                retrieval_query=query,
                standalone_query=query,
                requested_fields=(PlannedField("rule", "Rule detail"),),
                document_reference_kind="named",
                document_reference_text=ref_text,
                scope={"document": ref_text},
                confidence=0.95,
            )

        return await build_semantic_query_plan(
            query,
            organization_id="org-a",
            bot_id="bot-a",
            authorized_documents=docs,
            semantic_plan_fn=planner,
        )

    # Adversarial 1: wrong BE year (2572 vs corpus 2025/2568) stays document_not_found.
    wrong_yr = await run_plan("ตามมาตรฐานหอสัญญาณ พ.ศ. 2572", "มาตรฐานหอสัญญาณ พ.ศ. 2572")
    assert wrong_yr.clarification_reason == "document_not_found" and wrong_yr.resolved_documents == ()

    # Adversarial 2: missing filename stays document_not_found even when query also mentions valid title/year.
    missing_file = await run_plan("จากมาตรฐานหอสัญญาณ 2568 ต้องรายงานภายในกี่วัน", "Missing_File_999.pdf")
    assert missing_file.clarification_reason == "document_not_found" and missing_file.resolved_documents == ()

    # Adversarial 3: literal missing reference in query alongside valid title stays document_not_found.
    conflict_ref = await run_plan(
        "ตาม Missing Charter และคู่มือความปลอดภัยท่าเรือ ต้องตรวจอะไร",
        "Missing Charter",
        docs=(doc_harbor, doc_beacon),
    )
    assert conflict_ref.clarification_reason == "document_not_found" and conflict_ref.resolved_documents == ()

    # Adversarial 4: embedded non-boundary prefixes and "ข้อมูล" right-boundary must NOT match.
    assert matching_document_ids("ภายในระเบียบสวนผลไม้", (doc_orchard,)) == ()
    assert matching_document_ids("ติดตามคู่มือความปลอดภัยท่าเรือ", (doc_harbor,)) == ()
    assert matching_document_ids("ติดตามHarbor_Std_402.pdf", (doc_harbor_file,)) == ()
    assert matching_document_ids("ตามคู่มือความปลอดภัยข้อมูลพนักงาน", (doc_short,)) == ()


def test_thai_unicode_nfkc_preserves_prefix_and_annual_period_title_matching():
    """THAI_UNICODE_NFKC: สำหรับ prefix, ประจำปี period token, decomposed sara-am, and เเ->แ match identically."""
    from app.services.title_identity import split_title_period, title_phrase_in_query

    title_harbor = "คู่มือปฏิบัติงานท่าเรือ"
    assert title_phrase_in_query(title_harbor, "สำหรับคู่มือปฏิบัติงานท่าเรือ ประจำปี 2568") is True
    assert title_phrase_in_query(title_harbor, "ส\u0e4d\u0e32หรับคู่มือปฏิบัติงานท่าเรือประจ\u0e4d\u0e32ปี 2568") is True
    assert title_phrase_in_query("แบบฟอร์มตรวจรับท่าเรือ", "เเบบฟอร์มตรวจรับท่าเรือประจ\u0e4d\u0e32ปี 2568") is True
    assert title_phrase_in_query(title_harbor, "ติดตามคู่มือปฏิบัติงานท่าเรือ") is False

    base_clean, quals_clean = split_title_period("คู่มือปฏิบัติงานท่าเรือ ประจำปี 2568")
    base_decomp, quals_decomp = split_title_period("คู่มือปฏิบัติงานท่าเรือ ประจ\u0e4d\u0e32ปี 2568")
    assert base_clean == title_harbor and quals_clean == (("year", "2568"),)
    assert base_decomp == title_harbor and quals_decomp == (("year", "2568"),)


@pytest.mark.asyncio
async def test_anchored_named_titles_thai_predicate_boundaries_and_cross_lingual_bridge():
    """Verify unspaced Thai predicate right-boundaries, shortened monolingual titles, cross-lingual natural titles, and strict fail-closed controls."""
    from app.services.evidence_ownership import assess_evidence_ownership
    from app.services.title_identity import anchored_named_document_ids

    doc_orchard = _document("doc-orchard", "orchard-reg.pdf", "ระเบียบสวนผลไม้")
    doc_harbor = _document("doc-harbor", "harbor-safety.pdf", "คู่มือความปลอดภัยท่าเรือ")
    doc_short = _document("doc-short", "short-manual.pdf", "คู่มือความปลอดภัย")
    doc_env = _document("doc-env", "env-act-2565.pdf", "พระราชบัญญัติคุ้มครองสิ่งแวดล้อมแห่งชาติ พ.ศ. 2565")
    doc_infosec = _document("doc-infosec", "infosec-sts.pdf", "คู่มือการปฏิบัติงานระบบสารสนเทศสำหรับเจ้าหน้าที่ สทส.")
    doc_annual = _document("doc-annual", "annual-report-2567.pdf", "รายงานประจำปี กฟท. 2567")
    inventory = (doc_orchard, doc_harbor, doc_env, doc_infosec, doc_annual)

    # 1. Unspaced Thai clause-predicate right boundaries resolve cleanly; noun suffixes still fail closed.
    assert matching_document_ids("ตามคู่มือความปลอดภัยท่าเรือกำหนดว่าต้องตรวจประจำวัน", (doc_harbor,)) == ("doc-harbor",)
    assert matching_document_ids("ระเบียบสวนผลไม้ระบุข้อยกเว้นอะไรบ้าง", (doc_orchard,)) == ("doc-orchard",)
    assert matching_document_ids("ตามคู่มือความปลอดภัยข้อมูลพนักงาน", (doc_short,)) == ()

    async def run_plan(query: str, ref_text: str, *, doc_ids: tuple[str, ...] = (), docs=inventory, confidence: float = 0.95):
        async def planner(**kwargs):
            return SemanticDecision(
                intent="fact_qa",
                operation="extract",
                answer_shape="scalar",
                cardinality="one",
                evidence_domains=("document_content",),
                retrieval_query=query,
                standalone_query=query,
                requested_fields=(PlannedField("rule", "Requested rule"),),
                document_reference_kind="named",
                document_reference_text=ref_text,
                scope={"document": ref_text},
                document_ids=doc_ids,
                confidence=confidence,
            )

        return await build_semantic_query_plan(
            query,
            organization_id="org-a",
            bot_id="bot-a",
            authorized_documents=docs,
            semantic_plan_fn=planner,
        )

    # 2. Shortened / preposition-variant monolingual Thai natural titles resolve to the unique target doc.
    env_plan = await run_plan("ตาม พ.ร.บ. คุ้มครองสิ่งแวดล้อม กำหนดเกณฑ์อะไร", "พ.ร.บ. คุ้มครองสิ่งแวดล้อม")
    assert tuple(d.id for d in env_plan.resolved_documents) == ("doc-env",)
    assert env_plan.verified_document_ids == ("doc-env",)
    assert env_plan.clarification_reason is None

    sts_plan = await run_plan("ในคู่มือระบบสารสนเทศของ สทส. มีขั้นตอนใดบ้าง", "คู่มือระบบสารสนเทศของ สทส.")
    assert tuple(d.id for d in sts_plan.resolved_documents) == ("doc-infosec",)
    assert sts_plan.verified_document_ids == ("doc-infosec",)
    assert sts_plan.clarification_reason is None

    # 3. Cross-lingual natural-title anchor resolution succeeds and passes downstream ownership checks.
    x_plan = await run_plan(
        "Under the Environmental Protection Act 2022, what are the emission limits?",
        "Environmental Protection Act 2022",
        doc_ids=("doc-env",),
    )
    assert tuple(d.id for d in x_plan.resolved_documents) == ("doc-env",)
    assert x_plan.verified_document_ids == ("doc-env",)
    assert x_plan.clarification_reason is None
    own = assess_evidence_ownership(
        scope=x_plan.answer_spec.scope,
        document_id="doc-env",
        document_name=doc_env.name,
        verified_document_titles=[i.title for i in doc_env.active_title_identities],
        query_text=x_plan.standalone_query,
        resolved_document_ids=[d.id for d in x_plan.resolved_documents],
        verified_document_ids=x_plan.verified_document_ids,
    )
    assert own.accepted is True and own.document_owned is True

    # 4. Adversarial wrong edition/year, missing filename, nonexistent foreign title, generic-only, and 2-doc ambiguity stay fail-closed.
    wrong_yr_x = await run_plan(
        "Under the Environmental Protection Act 2020, what are the emission limits?",
        "Environmental Protection Act 2020",
        doc_ids=("doc-env",),
    )
    assert wrong_yr_x.clarification_reason == "document_not_found" and wrong_yr_x.resolved_documents == ()

    wrong_yr_th = await run_plan("ตาม พ.ร.บ. คุ้มครองสิ่งแวดล้อม พ.ศ. 2560", "พ.ร.บ. คุ้มครองสิ่งแวดล้อม พ.ศ. 2560")
    assert wrong_yr_th.clarification_reason == "document_not_found" and wrong_yr_th.resolved_documents == ()

    missing_ext = await run_plan("From Missing_999.pdf, summarize limits", "Missing_999.pdf", doc_ids=("doc-env",))
    assert missing_ext.clarification_reason == "document_not_found" and missing_ext.resolved_documents == ()

    nonexistent_th = await run_plan("ตาม พ.ร.บ. ลิขสิทธิ์ กำหนดไว้อย่างไร", "พ.ร.บ. ลิขสิทธิ์")
    assert nonexistent_th.clarification_reason == "document_not_found" and nonexistent_th.resolved_documents == ()

    fictional_x = await run_plan(
        "Under the Fictional EU AI Act 2022, what applies?",
        "Fictional EU AI Act 2022",
        doc_ids=("doc-env",),
    )
    assert fictional_x.clarification_reason == "document_not_found" and fictional_x.resolved_documents == ()

    generic_only = await run_plan("ในรายงานประจำปีระบุอะไรไว้บ้าง", "รายงานประจำปี")
    assert generic_only.clarification_reason == "document_not_found" and generic_only.resolved_documents == ()
    assert anchored_named_document_ids("ในรายงานประจำปีระบุอะไรไว้บ้าง", inventory, reference_text="รายงานประจำปี") == ()

    # Ambiguous 2-doc partial match returns () instead of guessing one document.
    doc_harbor_a = _document("doc-ha", "harbor-a.pdf", "คู่มือความปลอดภัยท่าเรือสินค้า")
    doc_harbor_b = _document("doc-hb", "harbor-b.pdf", "คู่มือความปลอดภัยท่าเรือโดยสาร")
    assert anchored_named_document_ids(
        "ตามคู่มือความปลอดภัยท่าเรือ",
        (doc_harbor_a, doc_harbor_b),
        reference_text="คู่มือความปลอดภัยท่าเรือ",
    ) == ()


@pytest.mark.asyncio
async def test_wrapped_parenthetical_section_and_filename_apposition_recovery():
    doc_harbor = _document("doc-harbor", "harbor_ops_2025.pdf", "คู่มือปฏิบัติการท่าเรือ")
    doc_coldroom = _document("doc-coldroom", "coldroom_rules.pdf", "ระเบียบการจัดการคลังเย็น")
    doc_orchard = _document("doc-orchard", "orchard_guide.pdf", "Orchard Inspection Guide")
    inventory = (doc_harbor, doc_coldroom, doc_orchard)

    async def run_plan(query: str, ref_text: str):
        async def planner(**kwargs):
            return SemanticDecision(
                intent="fact_qa",
                operation="extract",
                answer_shape="scalar",
                cardinality="one",
                evidence_domains=("document_content",),
                retrieval_query=query,
                standalone_query=query,
                requested_fields=(PlannedField("steps", "ขั้นตอนการปฏิบัติ", required=True),),
                document_ids=(),
                document_reference_kind="named",
                document_reference_text=ref_text,
                scope={"document": ref_text},
                allow_partial=True,
                confidence=0.95,
                response_language="th",
            )

        return await build_semantic_query_plan(
            query,
            organization_id="org-a",
            bot_id="bot-a",
            authorized_documents=inventory,
            semantic_plan_fn=planner,
        )

    # Positive 1: verbatim filename in query + parenthesized section/clarifier -> recovers cand_doc
    pos1 = await run_plan(
        "จากไฟล์ harbor_ops_2025.pdf ตามคู่มือปฏิบัติการท่าเรือ (ส่วนการตรวจรับ) ต้องตรวจอะไรบ้าง",
        "คู่มือปฏิบัติการท่าเรือ (ส่วนการตรวจรับ)",
    )
    assert tuple(d.id for d in pos1.resolved_documents) == ("doc-harbor",)
    assert pos1.clarification_reason is None
    assert pos1.verified_document_ids == ("doc-harbor",)

    # Positive 2: structural locator inside parenthetical even without filename in query -> recovers cand_doc
    pos2 = await run_plan(
        "ตามระเบียบการจัดการคลังเย็น (หมวด 2 การควบคุมอุณหภูมิ) กำหนดไว้อย่างไร",
        "ระเบียบการจัดการคลังเย็น (หมวด 2 การควบคุมอุณหภูมิ)",
    )
    assert tuple(d.id for d in pos2.resolved_documents) == ("doc-coldroom",)
    assert pos2.clarification_reason is None

    # Adversarial 1: filename absent AND non-locator arbitrary/fictional inner note stays fail-closed
    adv1 = await run_plan(
        "ตามคู่มือปฏิบัติการท่าเรือ (ZX Unknown) มีขั้นตอนใด",
        "คู่มือปฏิบัติการท่าเรือ (ZX Unknown)",
    )
    assert adv1.clarification_reason == "document_not_found" and adv1.resolved_documents == ()

    # Adversarial 2: inner parenthetical names another corpus document -> stays fail-closed
    adv2 = await run_plan(
        "จากไฟล์ harbor_ops_2025.pdf ตามคู่มือปฏิบัติการท่าเรือ (Orchard Guide) ระบุอะไร",
        "คู่มือปฏิบัติการท่าเรือ (Orchard Guide)",
    )
    assert adv2.clarification_reason == "document_not_found" and adv2.resolved_documents == ()

    # Adversarial 3: inner parenthetical year conflicts with document's observed year -> stays fail-closed
    adv3 = await run_plan(
        "จากไฟล์ harbor_ops_2025.pdf ตามคู่มือปฏิบัติการท่าเรือ (2029) มีขั้นตอนใด",
        "คู่มือปฏิบัติการท่าเรือ (2029)",
    )
    assert adv3.clarification_reason == "document_not_found" and adv3.resolved_documents == ()



