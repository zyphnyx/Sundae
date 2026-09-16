"""Complete source ownership for selected application categories."""

from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.evidence_slots import application_collection_source_spans
from app.services.grounded_answer import finalize_generated_answer
from app.services.query_orchestrator import (
    PlannedRetrieval,
    _materialize_application_collection_ownership,
    build_query_plan,
    plan_and_retrieve,
)
from app.services.query_transformer import fallback_transformed_query
from app.services.rag_pipeline import RerankedResult, annotate_result_with_slot_plan
from app.services.vector_search import RetrievedParentChunk


def _parent(index: int, text: str, *, document: str = "doc", run: str = "run"):
    return RetrievedParentChunk(
        id=f"p{index}",
        document_id=document,
        ingestion_run_id=run,
        chunk_index=index,
        text=text,
    )


def _materialize(query: str, parents: list[RetrievedParentChunk]):
    plan = build_query_plan(query)
    result = RerankedResult(
        parent_chunks=parents,
        surviving_texts=[parent.text for parent in parents],
        retrieval_count=len(parents),
        evidence_count=len(parents),
    )
    plan, result, failure = _materialize_application_collection_ownership(
        plan, result
    )
    if failure is None:
        result = annotate_result_with_slot_plan(result, plan.evidence_slot_plan)
    return plan, result, failure


ELIGIBILITY = """2. Applicant qualifications
2.1 Must be at least 18 years old
2.2 Must not be under suspension
2.3 Prior certification is required only for returning applicants
3. Application period
Applications close on Friday.
"""


def test_complete_eligibility_list_has_exact_item_offsets():
    plan, result, failure = _materialize(
        "What qualifications are required to apply?", [_parent(4, ELIGIBILITY)]
    )
    assert failure is None
    assert plan.evidence_slot_plan.expected_result_count == 3
    bindings = result.parent_chunks[0].slot_evidence_bindings
    assert [binding.raw_surface for binding in bindings] == [
        "Must be at least 18 years old",
        "Must not be under suspension",
        "Prior certification is required only for returning applicants",
    ]
    assert "only for returning applicants" in bindings[-1].raw_surface
    for binding in bindings:
        assert (
            result.parent_chunks[0].text[binding.start_offset : binding.end_offset]
            == binding.raw_surface
        )


@pytest.mark.parametrize(
    "source",
    [
        ELIGIBILITY.replace("3. Application period\n", ""),
        ELIGIBILITY.replace("2.2", "2.4"),
        "2. Applicant qualifications\n2.1 Must be an adult\nNote: more rules follow\n3. Period",
    ],
)
def test_incomplete_or_malformed_eligibility_list_abstains(source):
    _plan, result, failure = _materialize(
        "What qualifications are required to apply?", [_parent(4, source)]
    )
    assert failure == "application_collection_incomplete"
    assert result.parent_chunks == []


DOCUMENT_TABLE = """4. Application documents
[Table column 1]
Order
1
2
3
[/Table column 1]
[Table column 2]
Documents
Identity card copy
Name-change certificate (if applicable)
Signed consent form
[/Table column 2]
[Table column 3]
File type
PDF
PDF
PDF
[/Table column 3]
5. Submission method
Upload the files online.
"""


DOCUMENT_ROW_TABLE = """4. Application documents
[Table header p2.t1]
Order | Documents | File type | Quantity
[/Table header p2.t1]
[Table row p2.t1.r2]
Order: 1
Documents: Identity card copy
File type: PDF
Quantity: 1 set
[/Table row p2.t1.r2]
[Table row p2.t1.r3]
Order: 2
Documents: Name-change certificate (if applicable)
File type: PDF
Quantity: 1 set
[/Table row p2.t1.r3]
[Table row p2.t1.r4]
Order: 3
Documents: English test result (if available)
File type: PDF
Quantity: 1 set
[/Table row p2.t1.r4]
5. Submission method
Upload the files online.
"""


def test_aligned_split_column_document_table_is_complete_without_joining_facets():
    plan, result, failure = _materialize(
        "Which documents are required to apply?", [_parent(8, DOCUMENT_TABLE)]
    )
    assert failure is None
    assert plan.evidence_slot_plan.expected_result_count == 3
    surfaces = [
        binding.raw_surface
        for parent in result.parent_chunks
        for binding in parent.slot_evidence_bindings
    ]
    assert surfaces == [
        "Identity card copy",
        "Name-change certificate (if applicable)",
        "Signed consent form",
    ]
    assert all("PDF" not in surface for surface in surfaces)


def test_row_owned_document_table_preserves_conditions_and_exact_offsets():
    plan, result, failure = _materialize(
        "Which documents are required to apply?", [_parent(8, DOCUMENT_ROW_TABLE)]
    )

    assert failure is None
    assert plan.evidence_slot_plan.expected_result_count == 3
    bindings = result.parent_chunks[0].slot_evidence_bindings
    assert [binding.raw_surface for binding in bindings] == [
        "Identity card copy",
        "Name-change certificate (if applicable)",
        "English test result (if available)",
    ]
    assert [binding.entity_key for binding in bindings] == [
        "documents:1",
        "documents:2",
        "documents:3",
    ]
    for binding in bindings:
        assert DOCUMENT_ROW_TABLE[binding.start_offset : binding.end_offset] == binding.raw_surface


def test_row_owned_document_table_accepts_multiline_thai_labels_and_digits():
    source = """4. ขั้นตอนการสมัคร เอกสาร หลักฐาน และวิธีการสมัคร
[Table header p2.t2]
ลำดับ\nที่ | ประเภทเอกสาร | ประเภท\nไฟล์ | จำนวน
[/Table header p2.t2]
[Table row p2.t2.r2]
ลำดับ / ที่: ๑
ประเภทเอกสาร: รูปถ่ายหน้าตรง\nโดยถ่ายไม่เกิน ๖ เดือน
ประเภท / ไฟล์: GIF/JPEG
จำนวน: ๑ รูป
[/Table row p2.t2.r2]
[Table row p2.t2.r3]
ลำดับ / ที่: ๒
ประเภทเอกสาร: สำเนาผลภาษาอังกฤษ (ถ้ามี)
ประเภท / ไฟล์: PDF
จำนวน: ๑ ชุด
[/Table row p2.t2.r3]
5. ผู้สมัครไม่ต้องเสียค่าธรรมเนียมการสมัครสอบ
"""

    plan, result, failure = _materialize(
        "สมัครต้องใช้เอกสารอะไรบ้าง", [_parent(8, source)]
    )

    assert failure is None
    assert plan.evidence_slot_plan.expected_result_count == 2
    assert [
        binding.raw_surface for binding in result.parent_chunks[0].slot_evidence_bindings
    ] == [
        "รูปถ่ายหน้าตรง\nโดยถ่ายไม่เกิน ๖ เดือน",
        "สำเนาผลภาษาอังกฤษ (ถ้ามี)",
    ]


def test_invalid_row_owned_table_cannot_fall_back_to_injected_columns():
    invalid_rows = DOCUMENT_ROW_TABLE.replace("Order: 2", "Order: 4")
    injected = invalid_rows.replace(
        "5. Submission method",
        DOCUMENT_TABLE.split("4. Application documents\n", 1)[1].split(
            "5. Submission method", 1
        )[0]
        + "5. Submission method",
    )

    _plan, result, failure = _materialize(
        "Which documents are required to apply?", [_parent(8, injected)]
    )

    assert failure == "application_collection_incomplete"
    assert result.parent_chunks == []


def test_row_owned_document_table_continues_only_across_verified_parents():
    split_at = DOCUMENT_ROW_TABLE.index("[Table row p2.t1.r4]")
    first_text = DOCUMENT_ROW_TABLE[:split_at]
    second_text = DOCUMENT_ROW_TABLE[split_at:]
    first = _parent(8, first_text)
    second = _parent(9, second_text)

    plan, result, failure = _materialize(
        "Which documents are required to apply?", [first, second]
    )
    assert failure is None
    assert plan.evidence_slot_plan.expected_result_count == 3
    assert [
        binding.entity_key
        for parent in result.parent_chunks
        for binding in parent.slot_evidence_bindings
    ] == ["documents:1", "documents:2", "documents:3"]

    for mutation in (
        replace(second, chunk_index=10),
        replace(second, ingestion_run_id="other-run"),
        replace(second, document_id="other-doc"),
    ):
        _plan, rejected, rejected_reason = _materialize(
            "Which documents are required to apply?", [first, mutation]
        )
        assert rejected_reason == "application_collection_incomplete"
        assert rejected.parent_chunks == []


def test_row_collection_retains_unbound_heading_parent_for_final_acceptance():
    heading = _parent(7, "4. Application documents\nPreparation notes")
    rows = _parent(
        8,
        """[Table header p2.t8]
Order | Documents | File type
[/Table header p2.t8]
[Table row p2.t8.r2]
Order: 1
Documents: Identity card copy
File type: PDF
[/Table row p2.t8.r2]
[Table row p2.t8.r3]
Order: 2
Documents: Transcript (if available)
File type: PDF
[/Table row p2.t8.r3]""",
    )
    boundary = _parent(9, "5. Submission method\nUpload online.")
    query = "Which documents are required to apply?"
    plan, result, failure = _materialize(query, [heading, rows, boundary])

    assert failure is None
    assert not heading.slot_evidence_bindings
    assert result.parent_chunks[0].evidence_slot_ids == (
        plan.evidence_slot_plan.required_slots[0].slot_id,
    )

    result = annotate_result_with_slot_plan(result, plan.evidence_slot_plan)
    assert [parent.chunk_index for parent in result.parent_chunks] == [7, 8, 9]
    finalized = finalize_generated_answer(
        "Identity card copy [2]",
        PlannedRetrieval(
            plan=plan,
            query_embedding=[],
            rag_result=result,
            transformed_query=fallback_transformed_query(query, "offline"),
        ),
    )
    assert finalized.parent_chunks
    assert "Identity card copy" in finalized.answer
    assert "Transcript (if available)" in finalized.answer


@pytest.mark.parametrize(
    "source",
    [
        DOCUMENT_TABLE.replace("Signed consent form\n", ""),
        DOCUMENT_TABLE.replace("PDF\nPDF\nPDF", "PDF\nPDF"),
        DOCUMENT_TABLE.replace("5. Submission method\n", ""),
    ],
)
def test_unaligned_or_unclosed_document_table_abstains(source):
    _plan, result, failure = _materialize(
        "Which documents are required to apply?", [_parent(8, source)]
    )
    assert failure == "application_collection_incomplete"
    assert result.parent_chunks == []


def test_procedure_can_continue_across_verified_adjacent_parents():
    first = _parent(
        10,
        """4. Application procedure
4.1 Create an account in the portal
4.2 Upload every required file and
""",
    )
    second = _parent(
        11,
        """confirm that the declaration is accurate
5. Fees
There is no application fee.
""",
    )
    plan, result, failure = _materialize(
        "What are the steps to apply?", [first, second]
    )
    assert failure is None
    assert plan.evidence_slot_plan.expected_result_count == 2
    bindings = [
        binding
        for parent in result.parent_chunks
        for binding in parent.slot_evidence_bindings
    ]
    assert [binding.entity_key for binding in bindings] == [
        "procedure:4.1",
        "procedure:4.2",
        "procedure:4.2",
    ]
    assert bindings[-1].raw_surface == "confirm that the declaration is accurate"


@pytest.mark.parametrize("mutation", ["gap", "run", "document"])
def test_cross_parent_procedure_requires_same_document_run_and_contiguity(mutation):
    first = _parent(
        10,
        "4. Application procedure\n4.1 Register online\n4.2 Upload files and",
    )
    second = _parent(
        11,
        "confirm the declaration\n5. Fees\nNone.",
    )
    if mutation == "gap":
        second = replace(second, chunk_index=12)
    elif mutation == "run":
        second = replace(second, ingestion_run_id="other-run")
    else:
        second = replace(second, document_id="other-doc")
    _plan, result, failure = _materialize(
        "What are the steps to apply?", [first, second]
    )
    assert failure == "application_collection_incomplete"
    assert result.parent_chunks == []


def test_canonical_answer_rebuilds_every_item_and_rejects_binding_subset():
    query = "What qualifications are required to apply?"
    plan, result, failure = _materialize(query, [_parent(4, ELIGIBILITY)])
    assert failure is None
    planned = PlannedRetrieval(
        plan=plan,
        query_embedding=[],
        rag_result=result,
        transformed_query=fallback_transformed_query(query, "offline"),
    )
    final = finalize_generated_answer("Must be at least 18 years old [1]", planned)
    assert final.parent_chunks
    assert all(
        phrase in final.answer
        for phrase in (
            "Must be at least 18 years old",
            "Must not be under suspension",
            "only for returning applicants",
        )
    )
    assert len(final.answer.splitlines()) == 3

    poisoned_parent = replace(
        result.parent_chunks[0],
        slot_evidence_bindings=result.parent_chunks[0].slot_evidence_bindings[:1],
    )
    poisoned = replace(
        planned,
        rag_result=replace(
            result,
            parent_chunks=[poisoned_parent],
            surviving_texts=[poisoned_parent.text],
        ),
    )
    rejected = finalize_generated_answer(
        "Must be at least 18 years old [1]", poisoned
    )
    assert not rejected.parent_chunks


def test_parser_does_not_borrow_an_adjacent_unrelated_section():
    source = DOCUMENT_TABLE.replace(
        "5. Submission method",
        "Additional materials\nBackground check\n5. Submission method",
    )
    _plan, result, failure = _materialize(
        "Which documents are required to apply?", [_parent(8, source)]
    )
    assert failure is None
    assert all(
        "Background check" not in binding.raw_surface
        for binding in result.parent_chunks[0].slot_evidence_bindings
    )


def test_pure_proof_requires_metadata_and_uses_specification_scope():
    slot = build_query_plan(
        "Which documents are required to apply?"
    ).evidence_slot_plan.required_slots[0]
    assert application_collection_source_spans(
        slot, ((DOCUMENT_TABLE, "doc", "run", 1),)
    )
    assert application_collection_source_spans(
        slot, ((DOCUMENT_TABLE, "doc", None, 1),)
    ) == ()


@pytest.mark.parametrize(
    "query",
    [
        "Which documents are required to apply except the consent form?",
        "สมัครต้องใช้เอกสารอะไรบ้างเฉพาะผู้เปลี่ยนชื่อ",
        "If I am under 20, what qualifications are required to apply?",
        "List the application steps and explain the fees.",
    ],
)
def test_unhandled_application_qualifications_fail_closed(query):
    source = (
        ELIGIBILITY
        if "qualification" in query.casefold() or "คุณสมบัติ" in query
        else DOCUMENT_TABLE
        if "document" in query.casefold() or "เอกสาร" in query
        else "4. Application procedure\n4.1 Register\n4.2 Upload files\n5. Fees"
    )
    _plan, result, failure = _materialize(query, [_parent(4, source)])
    assert failure == "application_collection_incomplete"
    assert result.parent_chunks == []


@pytest.mark.asyncio
async def test_production_orchestrator_materializes_before_final_slot_gate():
    parent = _parent(4, ELIGIBILITY)
    retrieve = AsyncMock(
        return_value=RerankedResult(
            parent_chunks=[parent],
            surviving_texts=[parent.text],
            retrieval_count=1,
            evidence_count=1,
        )
    )
    embedder = MagicMock()
    embedder.embed_query = AsyncMock(return_value=[0.1, 0.2])

    planned = await plan_and_retrieve(
        user_query="What qualifications are required to apply?",
        organization_id="org",
        bot_id="bot",
        load_history=False,
        transform_fn=AsyncMock(
            return_value=fallback_transformed_query(
                "What qualifications are required to apply?", "offline"
            )
        ),
        embedding_service_factory=lambda: embedder,
        retrieve_fn=retrieve,
    )

    assert planned.rag_result.parent_chunks
    assert planned.rag_result.decision != "required_slot_unavailable"
    assert planned.plan.evidence_slot_plan.expected_result_count == 3
