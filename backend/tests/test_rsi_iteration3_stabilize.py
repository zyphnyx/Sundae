"""Synthetic unit and E2E tests for RSI Iteration 3 stabilization:
- MONOLINGUAL_THAI_TAIL_PRUNING_RECALL_REGRESSION
- PLANNER_DUAL_CONSTRAINT_REPAIR_AND_PROMPT_GUIDANCE
"""
from __future__ import annotations

import json

import pytest

from app.services import semantic_query_planner as planner
from app.services.evidence_slots import EvidenceSlot, SlotRequirement
from app.services.lean_retrieval import _prune_low_score_tail_chunks
from tests.test_planner_and_cross_lingual_fixes import _chunk, _mock_planner_transport
from tests.test_semantic_query_planner import READY_DOCUMENT, _planner_wire_payload


@pytest.mark.asyncio
async def test_dual_constraint_repair_fixes_qualifiers_and_relations_in_one_turn(
    monkeypatch,
) -> None:
    incomplete_qualifier = {
        "kind": "period",
        "key": "",
        "value": "",
        "description": "ช่วงซ่อมบำรุง",
        "excluded": False,
    }
    incomplete_relation = {
        "kind": "target",
        "key": "substation",
        "value": "",
        "description": "สถานีจ่ายไฟย่อย",
        "excluded": False,
    }
    fixed_qualifier = {
        "kind": "period",
        "key": "window",
        "value": "maintenance",
        "description": "ช่วงซ่อมบำรุง",
        "excluded": False,
    }
    fixed_relation = {
        "kind": "target",
        "key": "substation",
        "value": "Substation B",
        "description": "สถานีจ่ายไฟย่อย",
        "excluded": False,
    }
    original = _planner_wire_payload(
        standalone_query="แผนซ่อมบำรุงสถานีจ่ายไฟย่อยมีขั้นตอนใดบ้าง",
        retrieval_query="substation maintenance steps",
        qualifiers=[incomplete_qualifier],
        relations=[incomplete_relation],
    )
    repaired = _planner_wire_payload(
        standalone_query="แผนซ่อมบำรุงสถานีจ่ายไฟย่อยมีขั้นตอนใดบ้าง",
        retrieval_query="substation maintenance steps",
        qualifiers=[fixed_qualifier],
        relations=[fixed_relation],
    )
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(original)}},
            {"message": {"content": json.dumps(repaired)}},
        ],
    )

    decision = await planner.plan_semantic_query(
        user_query="แผนซ่อมบำรุงสถานีจ่ายไฟย่อยมีขั้นตอนใดบ้าง",
        previous_query=None,
        authorized_documents=(READY_DOCUMENT,),
    )

    assert len(requests) == 2
    assert "Keep all other fields identical to your previous JSON" in requests[1]["messages"][-1]["content"]
    assert decision.planner_retry is not None
    assert decision.planner_retry["recovered"] is True
    assert [(q.key, q.value) for q in decision.qualifiers] == [("window", "maintenance")]
    assert [(r.key, r.value) for r in decision.relations] == [("substation", "Substation B")]


def test_dual_constraint_repair_still_blocks_handle_drift_and_excluded_relation_drop() -> None:
    q_orig = {
        "kind": "period",
        "key": "shift",
        "value": "",
        "description": "morning shift",
        "excluded": False,
    }
    r_excl = {
        "kind": "target",
        "key": "archive",
        "value": "old log",
        "description": "exclude old log",
        "excluded": True,
    }
    original = _planner_wire_payload(qualifiers=[q_orig], relations=[r_excl])

    # Changing document_handles during dual repair must stay blocked.
    with pytest.raises(planner.SemanticPlannerError, match="constraint_repair_changed_existing_data"):
        planner._validate_constraint_repair(
            original,
            {
                **_planner_wire_payload(
                    qualifiers=[{**q_orig, "value": "morning"}],
                    relations=[r_excl],
                ),
                "document_handles": ["D99"],
            },
            label="qualifiers",
            repairable_labels=("qualifiers", "relations"),
        )

    # Dropping an excluded relation while repairing qualifiers must stay blocked.
    with pytest.raises(planner.SemanticPlannerError, match="constraint_repair_changed_existing_data"):
        planner._validate_constraint_repair(
            original,
            _planner_wire_payload(
                qualifiers=[{**q_orig, "value": "morning"}],
                relations=[],
            ),
            label="qualifiers",
            repairable_labels=("qualifiers", "relations"),
        )


def test_restored_tail_pruner_preserves_monolingual_top4_and_sole_carrier() -> None:
    slot = EvidenceSlot(
        slot_id="slot-thai",
        subject=None,
        property="steps",
        request_text="ขั้นตอนตรวจสอบ",
        retrieval_query="inspection steps",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
    )
    selected = [
        _chunk(1, 0.85),
        _chunk(2, 0.74),
        _chunk(3, 0.62),
        _chunk(4, 0.11),  # Must survive via restored min_keep=4 and >= 0.08 floor
        _chunk(5, 0.04, slot_id="slot-thai"),  # Sole slot carrier preserved
        _chunk(6, 0.05),  # Extreme noise (< 0.08) pruned
    ]
    trace: dict = {}
    pruned = _prune_low_score_tail_chunks(
        selected,
        required_slots=(slot,),
        overview=False,
        is_toc_query=False,
        trace=trace,
    )
    assert [c.id for c in pruned] == ["chunk-1", "chunk-2", "chunk-3", "chunk-4", "chunk-5"]
    assert trace["lean_tail_noise_pruned_count"] == 1
