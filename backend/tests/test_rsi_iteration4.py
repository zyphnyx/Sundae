"""Synthetic tests for RSI Iteration 4 improvements:
- LEAN_TOPIC_STRIPPED_CLAIM_RELEVANCY_DRIFT
- PLANNER_UNFILLABLE_NON_EXCLUDED_STUB_POST_REPAIR
"""
from __future__ import annotations

import json

import pytest

from app.services import lean_answer as lean
from app.services import semantic_query_planner as planner
from tests.test_lean_answer import planned
from tests.test_planner_and_cross_lingual_fixes import _mock_planner_transport
from tests.test_semantic_query_planner import READY_DOCUMENT, _planner_wire_payload


def test_generation_prompt_encourages_direct_question_anchored_claims() -> None:
    p = planned(
        "Auxiliary Coolant Loop Manual\n\nPrimary valve standby pressure is 18 bar.",
        query="What is the primary valve standby pressure?",
    )
    prompt = lean._generation_prompt(p)
    assert "Lead with a direct, self-contained answer to the user's question" in prompt
    assert "explicitly names the asked subject and requested property/aspect" in prompt


@pytest.mark.asyncio
async def test_post_repair_strips_remaining_unfillable_non_excluded_stub_only(
    monkeypatch,
) -> None:
    kept = {
        "kind": "threshold",
        "key": "relief_pressure",
        "value": "25 bar",
        "description": "maximum relief pressure",
        "excluded": False,
    }
    echoed_stub = {
        "kind": "period",
        "key": "shift",
        "value": "",
        "description": "operating shift",
        "excluded": False,
    }
    original = _planner_wire_payload(qualifiers=[kept, echoed_stub])
    repaired_still_echoing_stub = _planner_wire_payload(qualifiers=[kept, echoed_stub])
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(original)}},
            {"message": {"content": json.dumps(repaired_still_echoing_stub)}},
        ],
    )

    decision = await planner.plan_semantic_query(
        user_query="What is the maximum relief pressure?",
        previous_query=None,
        authorized_documents=(READY_DOCUMENT,),
    )

    assert len(requests) == 2
    assert decision.planner_retry is not None
    assert decision.planner_retry["recovered"] is True
    assert [(q.key, q.value) for q in decision.qualifiers] == [("relief_pressure", "25 bar")]


@pytest.mark.asyncio
async def test_post_repair_never_strips_excluded_empty_constraint(
    monkeypatch,
) -> None:
    excluded_incomplete = {
        "kind": "period",
        "key": "night_shift",
        "value": "",
        "description": "exclude night shift",
        "excluded": True,
    }
    original = _planner_wire_payload(qualifiers=[excluded_incomplete])
    repaired = _planner_wire_payload(qualifiers=[excluded_incomplete])
    requests = _mock_planner_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(original)}},
            {"message": {"content": json.dumps(repaired)}},
        ],
    )

    with pytest.raises(planner.SemanticPlannerError, match="incomplete_qualifiers_constraint"):
        await planner.plan_semantic_query(
            user_query="Exclude night shift readings",
            previous_query=None,
            authorized_documents=(READY_DOCUMENT,),
        )

    assert len(requests) == 2
