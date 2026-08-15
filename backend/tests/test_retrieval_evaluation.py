from __future__ import annotations

from types import SimpleNamespace

from app.services.retrieval_evaluation import (
    RetrievalEvaluationCase,
    build_retrieval_report,
    evaluate_retrieval_case,
)
from app.services.retrieval_rollout import choose_retrieval_rollout, RetrievalRolloutTrace
from app.services.rag_pipeline import RerankedResult
from app.services.vector_search import MatchedChildChunk, RetrievedParentChunk
from app.utils.document_structure import (
    LocatorResolution,
    LocatorResolutionStatus,
    StructuralAnchor,
    build_locator_plan,
)


def _parent(parent_id: str, *, page: int, text: str, child_id: str) -> RetrievedParentChunk:
    return RetrievedParentChunk(
        id=parent_id,
        document_id="doc-1",
        chunk_index=int(parent_id[1:]),
        text=text,
        page_start=page,
        page_end=page,
        matched_children=[
            MatchedChildChunk(
                id=child_id,
                parent_id=parent_id,
                document_id="doc-1",
                chunk_index=int(parent_id[1:]),
                text=text,
            )
        ],
    )


def _planned(parents: tuple[RetrievedParentChunk, ...]) -> SimpleNamespace:
    decision = choose_retrieval_rollout(
        organization_id="org-1",
        bot_id="bot-1",
        mode="candidate",
        percentage=100,
    )
    return SimpleNamespace(
        rag_result=RerankedResult(
            parent_chunks=list(parents),
            surviving_texts=[parent.text for parent in parents],
            retrieval_count=7,
            evidence_count=len(parents),
        ),
        locator_plan=build_locator_plan("สรุปหมวดที่ 2"),
        structural_navigation=None,
        timings=SimpleNamespace(total_seconds=0.12),
        rollout_trace=RetrievalRolloutTrace.from_decision(decision),
    )


def test_evaluation_scores_parent_child_page_and_fragment_coverage() -> None:
    parent = _parent("p1", page=4, text="หมวดที่ 2 การออกหุ้น", child_id="c1")
    case = RetrievalEvaluationCase(
        case_id="case-1",
        question="สรุปหมวดที่ 2",
        expected_parent_ids=("p1",),
        expected_child_ids=("c1",),
        expected_pages=(4,),
        expected_text_fragments=("การออกหุ้น",),
    )

    result = evaluate_retrieval_case(case, _planned((parent,)))

    assert result.passed is True
    assert result.relevant_parent_recall == 1.0
    assert result.relevant_child_recall == 1.0
    assert result.final_evidence_coverage == 1.0
    assert result.parent_diversity == 1.0


def test_evaluation_accepts_expected_locator_resolution_and_navigation() -> None:
    parent = _parent("p1", page=4, text="หมวดที่ 2 การออกหุ้น", child_id="c1")
    planned = _planned((parent,))
    plan = build_locator_plan("สรุปหมวดที่ 2")
    anchor = StructuralAnchor(
        document_id="doc-1",
        ingestion_run_id="run-1",
        parent_id="p1",
        chunk_index=1,
        raw_heading="หมวดที่ 2 การออกหุ้น",
        kind="section",
        ordinal="2",
        page_start=4,
        page_end=4,
    )
    resolution = LocatorResolution(
        mention=plan.mentions[0],
        status=LocatorResolutionStatus.RESOLVED,
        selected=(anchor,),
    )
    planned.locator_plan = plan.with_resolutions((resolution,))
    planned.structural_navigation = SimpleNamespace(
        status=SimpleNamespace(value="sufficient")
    )

    case = RetrievalEvaluationCase(
        case_id="locator-1",
        question="สรุปหมวดที่ 2",
        expected_locators=(("section", "2"),),
        expected_pages=(4,),
    )
    result = evaluate_retrieval_case(case, planned)

    assert result.passed is True
    assert result.locator_resolution_accuracy == 1.0
    assert result.structural_coverage == 1.0


def test_negative_case_can_require_empty_evidence_and_locator_status() -> None:
    planned = _planned(())
    planned.locator_plan = SimpleNamespace(
        status=SimpleNamespace(value="not_found"),
        resolutions=(),
    )
    case = RetrievalEvaluationCase(
        case_id="negative-1",
        question="อธิบายหมวดที่ 999",
        expected_locator_status="not_found",
        expect_no_evidence=True,
    )

    result = evaluate_retrieval_case(case, planned)

    assert result.passed is True
    assert result.checks["expected_no_evidence"] is True


def test_report_aggregates_cases_and_fails_if_one_case_fails() -> None:
    passing = evaluate_retrieval_case(
        RetrievalEvaluationCase(
            case_id="pass",
            question="q",
            expected_parent_ids=("p1",),
        ),
        _planned((_parent("p1", page=1, text="evidence", child_id="c1"),)),
    )
    failing = evaluate_retrieval_case(
        RetrievalEvaluationCase(
            case_id="fail",
            question="q",
            expected_parent_ids=("missing",),
        ),
        _planned((_parent("p1", page=1, text="evidence", child_id="c1"),)),
    )

    report = build_retrieval_report(
        suite_name="suite",
        suite_version="1",
        mode="smoke",
        cases=(passing, failing),
    )

    assert report.passed is False
    assert report.metrics["total_cases"] == 2
    assert report.metrics["passed_cases"] == 1
