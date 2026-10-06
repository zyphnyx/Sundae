"""Exercise actual benchmark timing custody without live model calls."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.services.answer_acceptance import AnswerAcceptanceStatus
from app.services.citation_utils import GroundedAnswerStrategy
from app.services.grounded_answer import GroundedAnswerTimings
from app.services.query_orchestrator import QueryTimings
from evaluation import run_archetype_benchmark as runner
from tests.test_lean_answer import planned


SUCCESS_DOMAINS = [
    pytest.param(
        "Harbor permit is valid for 14 days.",
        "What is the harbor permit period?",
        id="english-harbor",
    ),
    pytest.param(
        "สวนมะม่วงเปิดรับผลผลิตเวลา 06:30 น.",
        "สวนมะม่วงเปิดรับผลผลิตเวลาใด?",
        id="thai-orchard",
    ),
]


def _clock(*values: float) -> Mock:
    """Return a strict clock; an unexpected extra timing read fails the test."""

    return Mock(side_effect=values)


def _turn(
    source: str,
    question: str,
    *,
    grounded_timings: GroundedAnswerTimings | None,
    query_timings: QueryTimings | None,
    legacy_shape: bool = False,
):
    base = planned(source, query=question)
    if legacy_shape:
        # Old benchmark mocks predate both optional timing projections.
        planned_value = SimpleNamespace(plan=base.plan, rag_result=base.rag_result)
    else:
        planned_value = replace(base, timings=query_timings)

    values = dict(
        answer=f"{source} [1]",
        raw_answer="synthetic raw answer",
        answer_strategy=GroundedAnswerStrategy.VALIDATED_MODEL,
        answer_rejection_reason=None,
        surviving_texts=base.rag_result.surviving_texts,
        parent_chunks=tuple(base.rag_result.parent_chunks),
        planned=planned_value,
        answer_acceptance=SimpleNamespace(status=AnswerAcceptanceStatus.PASS),
        claim_answer=None,
        generation_trace={"answer_path": "lean"},
        repair_trace=None,
        canonical_draft=None,
        outcome=None,
    )
    if not legacy_shape:
        values["timings"] = grounded_timings
    return SimpleNamespace(**values)


def _case(source: str, question: str) -> dict:
    return {
        "id": "synthetic-stage-timing",
        "query": question,
        "archetype": "synthetic",
        "key_factual_anchors": [],
        "answerable": True,
        "ground_truth_answer": source,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("source,question", SUCCESS_DOMAINS)
async def test_run_bot_query_persists_nonoverlapping_outer_and_existing_stage_timings(
    monkeypatch, source, question,
):
    query = QueryTimings(
        history_seconds=0.1,
        classification_seconds=0.2,
        locator_resolution_seconds=0.3,
        structural_navigation_seconds=0.4,
        transform_seconds=0.5,
        embedding_seconds=0.6,
        retrieval_seconds=0.7,
        total_seconds=3.0,
    )
    grounded = GroundedAnswerTimings(
        planning_seconds=3.0,
        generation_seconds=3.0,
        finalization_seconds=1.0,
        total_seconds=7.0,
    )
    turn = _turn(source, question, grounded_timings=grounded, query_timings=query)
    clock = _clock(100.0, 101.0, 103.25, 112.0)
    planner = AsyncMock(return_value=turn.planned.plan)
    execute = AsyncMock(return_value=turn)
    monkeypatch.setattr(runner.time, "perf_counter", clock)
    monkeypatch.setattr(runner, "build_semantic_query_plan", planner)
    monkeypatch.setattr(runner, "execute_grounded_turn", execute)

    result = await runner.run_bot_query(_case(source, question), None, answer_path="lean")

    assert result["stage_timings_seconds"] == {
        "semantic_planning_seconds": 2.25,
        "grounded_turn": {
            "planning_seconds": 3.0,
            "generation_seconds": 3.0,
            "finalization_seconds": 1.0,
            "total_seconds": 7.0,
        },
        "query_pipeline": query.as_dict(),
        # QueryTimings is nested inside grounded planning and is not subtracted again.
        "outer_overhead_seconds": 2.75,
        "total_seconds": 12.0,
    }
    assert result["latency_sec"] == 12.0
    assert clock.call_count == 4
    planner.assert_awaited_once()
    execute.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("source,question", SUCCESS_DOMAINS)
async def test_semantic_planner_failure_retains_outer_and_planner_duration(
    monkeypatch, source, question,
):
    clock = _clock(200.0, 201.0, 204.5, 206.0)
    planner = AsyncMock(side_effect=RuntimeError("synthetic semantic planner failure"))
    execute = AsyncMock()
    monkeypatch.setattr(runner.time, "perf_counter", clock)
    monkeypatch.setattr(runner, "build_semantic_query_plan", planner)
    monkeypatch.setattr(runner, "execute_grounded_turn", execute)

    result = await runner.run_bot_query(_case(source, question), None, answer_path="lean")

    assert result["system_error"] is True
    assert result["stage_timings_seconds"] == {
        "semantic_planning_seconds": 3.5,
        "grounded_turn": None,
        "query_pipeline": None,
        "outer_overhead_seconds": None,
        "total_seconds": 6.0,
    }
    assert result["latency_sec"] == 6.0
    assert clock.call_count == 4
    planner.assert_awaited_once()
    execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_old_success_mock_without_optional_timings_remains_compatible(monkeypatch):
    source = "สวนลำไยรับตะกร้าผลผลิตที่ประตูเหนือ"
    question = "สวนลำไยรับตะกร้าผลผลิตที่ใด?"
    turn = _turn(
        source,
        question,
        grounded_timings=None,
        query_timings=None,
        legacy_shape=True,
    )
    clock = _clock(300.0, 301.0, 302.0, 304.0)
    monkeypatch.setattr(runner.time, "perf_counter", clock)
    monkeypatch.setattr(
        runner, "build_semantic_query_plan", AsyncMock(return_value=turn.planned.plan),
    )
    monkeypatch.setattr(runner, "execute_grounded_turn", AsyncMock(return_value=turn))

    result = await runner.run_bot_query(_case(source, question), None, answer_path="lean")

    assert result["error"] is None
    assert result["stage_timings_seconds"] == {
        "semantic_planning_seconds": 1.0,
        "grounded_turn": None,
        "query_pipeline": None,
        "outer_overhead_seconds": None,
        "total_seconds": 4.0,
    }
    assert clock.call_count == 4


@pytest.mark.asyncio
async def test_grounded_turn_failure_keeps_planner_and_total_but_has_no_residual(monkeypatch):
    source = "สวนส้มตรวจประตูน้ำทุกวันศุกร์"
    question = "สวนส้มตรวจประตูน้ำวันใด?"
    base = planned(source, query=question)
    clock = _clock(400.0, 401.0, 402.5, 409.0)
    planner = AsyncMock(return_value=base.plan)
    execute = AsyncMock(side_effect=RuntimeError("synthetic grounded turn failure"))
    monkeypatch.setattr(runner.time, "perf_counter", clock)
    monkeypatch.setattr(runner, "build_semantic_query_plan", planner)
    monkeypatch.setattr(runner, "execute_grounded_turn", execute)

    result = await runner.run_bot_query(_case(source, question), None, answer_path="lean")

    assert result["system_error"] is True
    assert result["stage_timings_seconds"] == {
        "semantic_planning_seconds": 1.5,
        "grounded_turn": None,
        "query_pipeline": None,
        "outer_overhead_seconds": None,
        "total_seconds": 9.0,
    }
    assert clock.call_count == 4
    planner.assert_awaited_once()
    execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_inconsistent_observed_totals_preserve_negative_residual(monkeypatch):
    source = "Harbor crane inspection is scheduled weekly."
    question = "How often is the harbor crane inspected?"
    grounded = GroundedAnswerTimings(
        planning_seconds=2.0,
        generation_seconds=3.0,
        finalization_seconds=1.0,
        total_seconds=6.0,
    )
    query = QueryTimings(total_seconds=2.0)
    turn = _turn(source, question, grounded_timings=grounded, query_timings=query)
    # Outer total=5, while semantic planning + grounded total=8. Preserve -3 as
    # evidence of inconsistent instrumentation instead of clamping it to zero.
    clock = _clock(20.0, 20.5, 22.5, 25.0)
    monkeypatch.setattr(runner.time, "perf_counter", clock)
    monkeypatch.setattr(
        runner, "build_semantic_query_plan", AsyncMock(return_value=turn.planned.plan),
    )
    monkeypatch.setattr(runner, "execute_grounded_turn", AsyncMock(return_value=turn))

    result = await runner.run_bot_query(_case(source, question), None, answer_path="lean")

    timings = result["stage_timings_seconds"]
    assert timings["semantic_planning_seconds"] == 2.0
    assert timings["grounded_turn"]["total_seconds"] == 6.0
    assert timings["query_pipeline"]["total_seconds"] == 2.0
    assert timings["outer_overhead_seconds"] == -3.0
    assert timings["total_seconds"] == 5.0
    assert clock.call_count == 4
