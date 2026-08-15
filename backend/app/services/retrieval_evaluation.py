"""Read-only retrieval evaluation contracts for rollout decisions.

This module evaluates the evidence selected by the already-running production
planner.  It never creates an expected answer, changes retrieval parameters,
or writes results to the database.  Expected evidence belongs in an evaluation
manifest, not in production routing code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from app.utils.document_structure import LocatorResolutionStatus


@dataclass(frozen=True)
class RetrievalEvaluationCase:
    """One query plus evidence expectations supplied by an eval corpus."""

    case_id: str
    question: str
    expected_parent_ids: tuple[str, ...] = ()
    expected_child_ids: tuple[str, ...] = ()
    expected_pages: tuple[int, ...] = ()
    expected_text_fragments: tuple[str, ...] = ()
    expected_locators: tuple[tuple[str, str], ...] = ()
    expected_locator_status: str | None = None
    expect_no_evidence: bool = False
    smoke: bool = False


@dataclass(frozen=True)
class RetrievalCaseMetrics:
    case_id: str
    passed: bool
    relevant_child_recall: float | None
    relevant_parent_recall: float | None
    candidate_relevant_parent_recall: float | None
    parent_diversity: float
    locator_resolution_accuracy: float | None
    structural_coverage: float | None
    final_evidence_coverage: float | None
    candidate_final_evidence_coverage: float | None
    latency_seconds: float
    candidate_count: int
    selected_parent_count: int
    returned_path: str | None
    shadow_parent_overlap: float | None
    checks: dict[str, bool | float | int | str | None] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "passed": self.passed,
            "relevant_child_recall": self.relevant_child_recall,
            "relevant_parent_recall": self.relevant_parent_recall,
            "candidate_relevant_parent_recall": self.candidate_relevant_parent_recall,
            "parent_diversity": self.parent_diversity,
            "locator_resolution_accuracy": self.locator_resolution_accuracy,
            "structural_coverage": self.structural_coverage,
            "final_evidence_coverage": self.final_evidence_coverage,
            "candidate_final_evidence_coverage": self.candidate_final_evidence_coverage,
            "latency_seconds": self.latency_seconds,
            "candidate_count": self.candidate_count,
            "selected_parent_count": self.selected_parent_count,
            "returned_path": self.returned_path,
            "shadow_parent_overlap": self.shadow_parent_overlap,
            "checks": dict(self.checks),
        }


@dataclass(frozen=True)
class RetrievalEvaluationReport:
    """Aggregate, serializable report for one local or isolated eval run."""

    suite_name: str
    suite_version: str
    mode: str
    passed: bool
    cases: tuple[RetrievalCaseMetrics, ...]

    @property
    def metrics(self) -> dict[str, float | int]:
        total = len(self.cases)
        passed = sum(1 for case in self.cases if case.passed)
        return {
            "total_cases": total,
            "passed_cases": passed,
            "pass_rate": passed / total if total else 0.0,
            "mean_relevant_child_recall": _mean(
                case.relevant_child_recall for case in self.cases
            ),
            "mean_relevant_parent_recall": _mean(
                case.relevant_parent_recall for case in self.cases
            ),
            "mean_candidate_relevant_parent_recall": _mean(
                case.candidate_relevant_parent_recall for case in self.cases
            ),
            "mean_parent_diversity": _mean(
                case.parent_diversity for case in self.cases
            ),
            "mean_locator_resolution_accuracy": _mean(
                case.locator_resolution_accuracy for case in self.cases
            ),
            "mean_structural_coverage": _mean(
                case.structural_coverage for case in self.cases
            ),
            "mean_final_evidence_coverage": _mean(
                case.final_evidence_coverage for case in self.cases
            ),
            "mean_candidate_final_evidence_coverage": _mean(
                case.candidate_final_evidence_coverage for case in self.cases
            ),
            "p50_latency_seconds": _percentile(
                [case.latency_seconds for case in self.cases], 0.50
            ),
            "p95_latency_seconds": _percentile(
                [case.latency_seconds for case in self.cases], 0.95
            ),
            "mean_candidate_count": _mean(
                float(case.candidate_count) for case in self.cases
            ),
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1",
            "suite_name": self.suite_name,
            "suite_version": self.suite_version,
            "mode": self.mode,
            "passed": self.passed,
            "metrics": self.metrics,
            "cases": [case.as_dict() for case in self.cases],
        }


def _mean(values: Iterable[float | None]) -> float:
    observed = [float(value) for value in values if value is not None]
    return sum(observed) / len(observed) if observed else 0.0


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _page_set(parent: Any) -> set[int]:
    start = getattr(parent, "page_start", None)
    end = getattr(parent, "page_end", None)
    if start is None and end is None:
        return set()
    start = int(start if start is not None else end)
    end = int(end if end is not None else start)
    return set(range(min(start, end), max(start, end) + 1))


def _parent_ids(parents: Sequence[Any]) -> set[str]:
    return {str(parent.id) for parent in parents if getattr(parent, "id", None)}


def _child_ids(parents: Sequence[Any]) -> set[str]:
    return {
        str(child.id)
        for parent in parents
        for child in (getattr(parent, "matched_children", None) or ())
        if getattr(child, "id", None)
    }


def _fraction(expected: Iterable[Any], observed: set[Any]) -> float | None:
    required = {item for item in expected if item is not None}
    if not required:
        return None
    return len(required & observed) / len(required)


def _locator_accuracy(case: RetrievalEvaluationCase, planned: Any) -> float | None:
    if not case.expected_locators:
        return None
    resolutions = getattr(getattr(planned, "locator_plan", None), "resolutions", ())
    covered = 0
    for kind, ordinal in case.expected_locators:
        if any(
            resolution.status is LocatorResolutionStatus.RESOLVED
            and any(
                anchor.kind == kind and str(anchor.ordinal or "") == str(ordinal)
                for anchor in resolution.selected
            )
            for resolution in resolutions
        ):
            covered += 1
    return covered / len(case.expected_locators)


def evaluate_retrieval_case(
    case: RetrievalEvaluationCase,
    planned: Any,
) -> RetrievalCaseMetrics:
    """Score evidence coverage without judging the generated answer."""

    result = planned.rag_result
    selected = tuple(result.parent_chunks or ())
    selected_parent_ids = _parent_ids(selected)
    selected_child_ids = _child_ids(selected)
    selected_pages = set().union(*(_page_set(parent) for parent in selected))
    selected_text = "\n".join(str(parent.text or "") for parent in selected)
    rollout_trace = getattr(planned, "rollout_trace", None)
    candidate_evaluated = bool(
        getattr(rollout_trace, "candidate_evaluated", False)
    )
    candidate_parent_ids = set(
        getattr(rollout_trace, "candidate_parent_ids", ()) or ()
    )
    if (
        candidate_evaluated
        and not candidate_parent_ids
        and getattr(rollout_trace, "returned_path", None) == "candidate"
    ):
        candidate_parent_ids = set(selected_parent_ids)
    navigation = getattr(planned, "structural_navigation", None)
    navigation_parents = tuple(getattr(navigation, "parent_chunks", ()) or ())
    candidate_parents = navigation_parents or (
        selected if candidate_parent_ids == selected_parent_ids else ()
    )
    candidate_pages = set().union(*(_page_set(parent) for parent in candidate_parents))
    candidate_text = "\n".join(
        str(parent.text or "") for parent in candidate_parents
    )

    parent_recall = _fraction(case.expected_parent_ids, selected_parent_ids)
    candidate_parent_recall = (
        _fraction(case.expected_parent_ids, candidate_parent_ids)
        if candidate_evaluated
        else None
    )
    child_recall = _fraction(case.expected_child_ids, selected_child_ids)
    page_recall = _fraction(case.expected_pages, selected_pages)
    fragment_recall = _fraction(
        case.expected_text_fragments,
        {
            fragment
            for fragment in case.expected_text_fragments
            if fragment and fragment.casefold() in selected_text.casefold()
        },
    )
    candidate_page_recall = (
        _fraction(case.expected_pages, candidate_pages)
        if candidate_evaluated
        else None
    )
    candidate_fragment_recall = (
        _fraction(
            case.expected_text_fragments,
            {
                fragment
                for fragment in case.expected_text_fragments
                if fragment and fragment.casefold() in candidate_text.casefold()
            },
        )
        if candidate_evaluated
        else None
    )
    locator_accuracy = _locator_accuracy(case, planned)
    actual_locator_status = getattr(
        getattr(planned, "locator_plan", None),
        "status",
        None,
    )
    actual_locator_status = getattr(
        actual_locator_status,
        "value",
        actual_locator_status,
    )
    locator_status_matches = (
        case.expected_locator_status is None
        or actual_locator_status == case.expected_locator_status
    )
    structural_coverage = None
    if case.expected_locators:
        structural_coverage = (
            1.0
            if getattr(getattr(navigation, "status", None), "value", None)
            == "sufficient"
            else 0.0
        )

    coverage_parts = [
        value
        for value in (parent_recall, child_recall, page_recall, fragment_recall)
        if value is not None
    ]
    final_coverage = (
        sum(coverage_parts) / len(coverage_parts) if coverage_parts else None
    )
    candidate_coverage_parts = [
        value
        for value in (
            candidate_parent_recall,
            candidate_page_recall,
            candidate_fragment_recall,
        )
        if value is not None
    ]
    candidate_coverage = (
        sum(candidate_coverage_parts) / len(candidate_coverage_parts)
        if candidate_coverage_parts
        else None
    )

    selected_count = len(selected)
    unique_count = len(selected_parent_ids)
    parent_diversity = unique_count / selected_count if selected_count else 1.0
    timings = getattr(planned, "timings", None)
    latency = float(getattr(timings, "total_seconds", 0.0) or 0.0)

    required_checks = [
        value
        for value in (
            parent_recall,
            child_recall,
            page_recall,
            fragment_recall,
            locator_accuracy,
            structural_coverage,
            candidate_coverage if candidate_evaluated else None,
        )
        if value is not None
    ]
    passed = all(value >= 1.0 for value in required_checks) if required_checks else bool(selected)
    if case.expected_locator_status is not None:
        passed = passed and locator_status_matches
    if case.expect_no_evidence:
        passed = not selected and locator_status_matches
    return RetrievalCaseMetrics(
        case_id=case.case_id,
        passed=passed,
        relevant_child_recall=child_recall,
        relevant_parent_recall=parent_recall,
        candidate_relevant_parent_recall=candidate_parent_recall,
        parent_diversity=parent_diversity,
        locator_resolution_accuracy=locator_accuracy,
        structural_coverage=structural_coverage,
        final_evidence_coverage=final_coverage,
        candidate_final_evidence_coverage=candidate_coverage,
        latency_seconds=latency,
        candidate_count=int(getattr(result, "retrieval_count", 0) or 0),
        selected_parent_count=selected_count,
        returned_path=getattr(rollout_trace, "returned_path", None),
        shadow_parent_overlap=getattr(rollout_trace, "parent_overlap", None),
        checks={
            "has_evidence": bool(selected),
            "parent_ids_unique": unique_count == selected_count,
            "locator_requirements_met": (
                locator_accuracy is None or locator_accuracy >= 1.0
            ),
            "locator_status_matches": locator_status_matches,
            "expected_no_evidence": (
                not selected if case.expect_no_evidence else True
            ),
        },
    )


def build_retrieval_report(
    *,
    suite_name: str,
    suite_version: str,
    mode: str,
    cases: Sequence[RetrievalCaseMetrics],
) -> RetrievalEvaluationReport:
    """Build an aggregate report and fail if any case fails."""

    case_tuple = tuple(cases)
    return RetrievalEvaluationReport(
        suite_name=suite_name,
        suite_version=suite_version,
        mode=mode,
        passed=bool(case_tuple) and all(case.passed for case in case_tuple),
        cases=case_tuple,
    )
