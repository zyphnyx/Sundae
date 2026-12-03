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
