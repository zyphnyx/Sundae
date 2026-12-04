"""Synthetic Argon-compliant tests for PLANNER_CONSTRAINT_REPAIR_REASON_AND_KIND_DRIFT."""
from __future__ import annotations

import json

import pytest

from app.services import semantic_query_planner as planner
from tests.test_planner_and_cross_lingual_fixes import _mock_planner_transport
from tests.test_semantic_query_planner import READY_DOCUMENT, _planner_wire_payload


@pytest.mark.asyncio
async def test_constraint_repair_tolerates_reason_rewording_and_missing_kind_completion(
    monkeypatch,
) -> None:
    incomplete_qualifier = {
        "kind": "",
        "key": "loop_mode",
        "value": "standby",
        "description": "โหมดสำรองการทำงาน",
        "excluded": False,
    }
    completed_qualifier = {
        "kind": "mode",
        "key": "loop_mode",
        "value": "standby",
        "description": "backup operating mode",
        "excluded": False,
    }
    original = {
        **_planner_wire_payload(qualifiers=[incomplete_qualifier]),
        "reason": "semantic-v1:fact_qa",
    }
    repaired = {
        **_planner_wire_payload(qualifiers=[completed_qualifier]),
        "reason": "semantic-v1:fact_qa:repaired_qualifier_kind",
    }
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(original)}},
            {"message": {"content": json.dumps(repaired)}},
        ],
    )

    decision = await planner.plan_semantic_query(
        user_query="ความดันในโหมดสำรองการทำงานมีค่าเท่าไร",
        previous_query=None,
        authorized_documents=(READY_DOCUMENT,),
    )

    assert len(requests) == 2
    assert decision.planner_retry is not None
    assert decision.planner_retry["recovered"] is True
    assert [(q.kind, q.key, q.value) for q in decision.qualifiers] == [
        ("mode", "loop_mode", "standby")
    ]


@pytest.mark.asyncio
async def test_constraint_repair_with_reason_drift_still_blocks_scope_and_handle_changes(
    monkeypatch,
) -> None:
    incomplete_qualifier = {
        "kind": "",
        "key": "loop_mode",
        "value": "standby",
        "description": "โหมดสำรองการทำงาน",
        "excluded": False,
    }
    completed_qualifier = {
        "kind": "mode",
        "key": "loop_mode",
        "value": "standby",
        "description": "โหมดสำรองการทำงาน",
        "excluded": False,
    }
    original = {
        **_planner_wire_payload(
            qualifiers=[incomplete_qualifier],
            scope={"unit": "Turbine-A"},
        ),
        "reason": "semantic-v1:fact_qa",
    }
    repaired_tampered = {
        **_planner_wire_payload(
            qualifiers=[completed_qualifier],
            scope={"unit": "Turbine-B"},
        ),
        "reason": "semantic-v1:fact_qa:repaired",
    }
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(original)}},
            {"message": {"content": json.dumps(repaired_tampered)}},
        ],
    )

    with pytest.raises(
        planner.SemanticPlannerError,
        match="constraint_repair_changed_existing_data",
    ):
        await planner.plan_semantic_query(
            user_query="ความดันในโหมดสำรองการทำงานมีค่าเท่าไร",
            previous_query=None,
            authorized_documents=(READY_DOCUMENT,),
        )

    assert len(requests) == 2


@pytest.mark.asyncio
async def test_constraint_repair_allows_stub_key_kind_refinement_and_cosmetic_field_desc_drift(
    monkeypatch,
) -> None:
    empty_stub = {
        "kind": "scope",
        "key": "year",
        "value": "",
        "description": "operating fiscal year",
        "excluded": False,
    }
    refined = {
        "kind": "temporal",
        "key": "fiscal_year",
        "value": "2024",
        "description": "fiscal year 2024",
        "excluded": False,
    }
    original = {
        **_planner_wire_payload(qualifiers=[empty_stub]),
        "requested_fields": [{"key": "pressure", "description": "Standby pressure", "required": True}],
    }
    repaired = {
        **_planner_wire_payload(qualifiers=[refined]),
        "requested_fields": [{"key": "pressure", "description": "Standby pressure level", "required": True}],
    }
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(original)}},
            {"message": {"content": json.dumps(repaired)}},
        ],
    )

    decision = await planner.plan_semantic_query(
        user_query="ความดันใช้งานปี 2024 มีค่าเท่าไร",
        previous_query=None,
        authorized_documents=(READY_DOCUMENT,),
    )

    assert len(requests) == 2
    assert decision.planner_retry is not None
    assert decision.planner_retry["recovered"] is True
    assert [(q.kind, q.key, q.value) for q in decision.qualifiers] == [
        ("temporal", "fiscal_year", "2024")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_field_change", ["key", "required"])
async def test_constraint_repair_still_blocks_requested_field_key_or_required_mutation(
    monkeypatch, bad_field_change: str
) -> None:
    empty_stub = {
        "kind": "scope",
        "key": "year",
        "value": "",
        "description": "operating fiscal year",
        "excluded": False,
    }
    refined = {
        "kind": "temporal",
        "key": "fiscal_year",
        "value": "2024",
        "description": "fiscal year 2024",
        "excluded": False,
    }
    original = {
        **_planner_wire_payload(qualifiers=[empty_stub]),
        "requested_fields": [{"key": "pressure", "description": "Standby pressure", "required": True}],
    }
    tampered_field = (
        {"key": "flow_rate", "description": "Standby pressure", "required": True}
        if bad_field_change == "key"
        else {"key": "pressure", "description": "Standby pressure", "required": False}
    )
    repaired_tampered = {
        **_planner_wire_payload(qualifiers=[refined]),
        "requested_fields": [tampered_field],
    }
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(original)}},
            {"message": {"content": json.dumps(repaired_tampered)}},
        ],
    )

    with pytest.raises(
        planner.SemanticPlannerError,
        match="constraint_repair_changed_existing_data",
    ):
        await planner.plan_semantic_query(
            user_query="ความดันใช้งานปี 2024 มีค่าเท่าไร",
            previous_query=None,
            authorized_documents=(READY_DOCUMENT,),
        )

    assert len(requests) == 2


@pytest.mark.asyncio
async def test_constraint_repair_fills_missing_kind_and_key_for_populated_non_excluded_qualifier(
    monkeypatch,
) -> None:
    populated_blank_meta = {
        "kind": "",
        "key": "",
        "value": "high-pressure",
        "description": "โหมดแรงดันสูง",
        "excluded": False,
    }
    original = _planner_wire_payload(qualifiers=[populated_blank_meta])
    repaired = _planner_wire_payload(qualifiers=[populated_blank_meta])
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(original)}},
            {"message": {"content": json.dumps(repaired)}},
        ],
    )

    decision = await planner.plan_semantic_query(
        user_query="ค่าความดันในโหมดแรงดันสูงคือเท่าไร",
        previous_query=None,
        authorized_documents=(READY_DOCUMENT,),
    )

    assert len(requests) == 2
    assert decision.planner_retry is not None
    assert decision.planner_retry["recovered"] is True
    assert [(q.kind, q.key, q.value) for q in decision.qualifiers] == [
        ("qualifier", "condition", "high-pressure")
    ]


@pytest.mark.asyncio
async def test_constraint_repair_allows_benign_retrieval_query_rewording_and_preserves_original(
    monkeypatch,
) -> None:
    empty_stub = {
        "kind": "scope",
        "key": "year",
        "value": "",
        "description": "operating fiscal year",
        "excluded": False,
    }
    fixed_qualifier = {
        "kind": "temporal",
        "key": "fiscal_year",
        "value": "2024",
        "description": "fiscal year 2024",
        "excluded": False,
    }
    original = {
        **_planner_wire_payload(qualifiers=[empty_stub]),
        "retrieval_query": "ความดันใช้งานโหมดสำรอง 2024",
    }
    repaired = {
        **_planner_wire_payload(qualifiers=[fixed_qualifier]),
        "retrieval_query": "ความดันโหมดสำรองปี 2024",
    }
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(original)}},
            {"message": {"content": json.dumps(repaired)}},
        ],
    )

    decision = await planner.plan_semantic_query(
        user_query="ความดันใช้งานปี 2024 มีค่าเท่าไร",
        previous_query=None,
        authorized_documents=(READY_DOCUMENT,),
    )

    assert len(requests) == 2
    assert decision.planner_retry is not None
    assert decision.planner_retry["recovered"] is True
    assert decision.retrieval_query == "ความดันใช้งานโหมดสำรอง 2024"


@pytest.mark.asyncio
async def test_constraint_repair_still_fails_closed_for_excluded_constraint_with_blank_value(
    monkeypatch,
) -> None:
    excluded_blank_value = {
        "kind": "",
        "key": "",
        "value": "",
        "description": "exclude standby mode",
        "excluded": True,
    }
    original = _planner_wire_payload(qualifiers=[excluded_blank_value])
    repaired = _planner_wire_payload(qualifiers=[excluded_blank_value])
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(original)}},
            {"message": {"content": json.dumps(repaired)}},
        ],
    )

    with pytest.raises(
        planner.SemanticPlannerError,
        match="incomplete_qualifiers_constraint",
    ):
        await planner.plan_semantic_query(
            user_query="ความดันใช้งานที่ไม่รวมโหมดสำรองคือเท่าไร",
            previous_query=None,
            authorized_documents=(READY_DOCUMENT,),
        )

    assert len(requests) == 2


@pytest.mark.asyncio
async def test_structure_repair_downgrades_empty_named_document_reference_to_none_on_content_query(
    monkeypatch,
) -> None:
    empty_named_ref = {"kind": "named", "text": None}
    original = {
        **_planner_wire_payload(),
        "document_reference": empty_named_ref,
    }
    repaired = {
        **_planner_wire_payload(),
        "document_reference": empty_named_ref,
    }
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(original)}},
            {"message": {"content": json.dumps(repaired)}},
        ],
    )

    decision = await planner.plan_semantic_query(
        user_query="ความดันใช้งานในโหมดสำรองมีค่าเท่าไร",
        previous_query=None,
        authorized_documents=(READY_DOCUMENT,),
    )

    assert len(requests) == 2
    assert "set document_reference.kind to 'topical'" in requests[1]["messages"][-1]["content"]
    assert decision.planner_retry is not None
    assert decision.planner_retry["recovered"] is True
    assert decision.document_reference_kind == "none"
    assert decision.document_reference_text is None
    assert decision.document_ids == ()


@pytest.mark.asyncio
async def test_structure_repair_downgrades_empty_named_document_reference_to_topical_on_overview(
    monkeypatch,
) -> None:
    empty_named_ref = {"kind": "named", "text": ""}
    original = {
        **_planner_wire_payload(
            intent="document_overview",
            operation="summarize",
            answer_shape="summary",
        ),
        "document_reference": empty_named_ref,
    }
    repaired = {
        **_planner_wire_payload(
            intent="document_overview",
            operation="summarize",
            answer_shape="summary",
        ),
        "document_reference": empty_named_ref,
    }
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(original)}},
            {"message": {"content": json.dumps(repaired)}},
        ],
    )

    decision = await planner.plan_semantic_query(
        user_query="สรุปภาพรวมมาตรการบำรุงรักษาประจำปี",
        previous_query=None,
        authorized_documents=(READY_DOCUMENT,),
    )

    assert len(requests) == 2
    assert decision.planner_retry is not None
    assert decision.planner_retry["recovered"] is True
    assert decision.document_reference_kind == "topical"
    assert decision.document_reference_text is None
    assert decision.document_ids == ()


@pytest.mark.asyncio
async def test_structure_repair_preserves_literal_named_reference_when_model_fills_text(
    monkeypatch,
) -> None:
    orchard_doc = planner.AuthorizedDocument(
        id="doc-orchard",
        name="Orchard Safety Manual.pdf",
        status="ready",
        active_ingestion_run_id="run-1",
    )
    original = {
        **_planner_wire_payload(
            authorized_documents=(orchard_doc,),
            document_ids=["doc-orchard"],
            intent="document_overview",
            operation="summarize",
            answer_shape="summary",
        ),
        "document_reference": {"kind": "named", "text": None},
    }
    repaired = {
        **_planner_wire_payload(
            authorized_documents=(orchard_doc,),
            document_ids=["doc-orchard"],
            intent="document_overview",
            operation="summarize",
            answer_shape="summary",
        ),
        "document_reference": {"kind": "named", "text": "Orchard Safety Manual"},
    }
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(original)}},
            {"message": {"content": json.dumps(repaired)}},
        ],
    )

    decision = await planner.plan_semantic_query(
        user_query='สรุปข้อมูลจาก "Orchard Safety Manual"',
        previous_query=None,
        authorized_documents=(orchard_doc,),
    )

    assert len(requests) == 2
    assert decision.planner_retry is not None
    assert decision.planner_retry["recovered"] is True
    assert decision.document_reference_kind == "named"
    assert decision.document_reference_text == "Orchard Safety Manual"


@pytest.mark.asyncio
async def test_structure_repair_trims_excess_comparison_terms_for_comparison_intent(
    monkeypatch,
) -> None:
    terms = ["Valve A", "Valve B", "Valve C", "Valve D"]
    original = _planner_wire_payload(
        intent="comparison",
        operation="compare",
        answer_shape="comparison",
        comparison_terms=terms,
    )
    repaired = _planner_wire_payload(
        intent="comparison",
        operation="compare",
        answer_shape="comparison",
        comparison_terms=terms,
    )
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(original)}},
            {"message": {"content": json.dumps(repaired)}},
        ],
    )

    decision = await planner.plan_semantic_query(
        user_query="เปรียบเทียบแรงดันระหว่าง Valve A, Valve B, Valve C และ Valve D",
        previous_query=None,
        authorized_documents=(READY_DOCUMENT,),
    )

    assert len(requests) == 2
    assert "2 to 3 comparison_terms" in requests[1]["messages"][-1]["content"]
    assert decision.planner_retry is not None
    assert decision.planner_retry["recovered"] is True
    assert decision.comparison_terms == ("Valve A", "Valve B", "Valve C")


@pytest.mark.asyncio
async def test_structure_repair_clears_excess_comparison_terms_for_non_comparison_intent(
    monkeypatch,
) -> None:
    terms = ["Valve A", "Valve B", "Valve C", "Valve D"]
    original = _planner_wire_payload(intent="fact_qa", comparison_terms=terms)
    repaired = _planner_wire_payload(intent="fact_qa", comparison_terms=terms)
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(original)}},
            {"message": {"content": json.dumps(repaired)}},
        ],
    )

    decision = await planner.plan_semantic_query(
        user_query="สรุปค่าแรงดันใช้งานของวาล์วในระบบ",
        previous_query=None,
        authorized_documents=(READY_DOCUMENT,),
    )

    assert len(requests) == 2
    assert decision.planner_retry is not None
    assert decision.planner_retry["recovered"] is True
    assert decision.comparison_terms == ()


@pytest.mark.asyncio
async def test_structure_repair_still_fails_closed_for_non_list_comparison_terms(
    monkeypatch,
) -> None:
    original = _planner_wire_payload(
        intent="comparison",
        operation="compare",
        answer_shape="comparison",
        comparison_terms="Valve A vs Valve B",
    )
    repaired = _planner_wire_payload(
        intent="comparison",
        operation="compare",
        answer_shape="comparison",
        comparison_terms="Valve A vs Valve B",
    )
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(original)}},
            {"message": {"content": json.dumps(repaired)}},
        ],
    )

    with pytest.raises(
        planner.SemanticPlannerError,
        match="invalid_comparison_terms",
    ):
        await planner.plan_semantic_query(
            user_query="เปรียบเทียบ Valve A และ Valve B",
            previous_query=None,
            authorized_documents=(READY_DOCUMENT,),
        )

    assert len(requests) == 2
