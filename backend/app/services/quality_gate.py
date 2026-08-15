"""Deterministic Quality Gate v1 contracts and scoring.

The gate deliberately avoids an LLM judge.  It checks query policy, retrieved
document/page evidence, required facts, forbidden claims, citations, and
fail-closed behavior from the same canonical turn used by production.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from app.services.answer_acceptance import AnswerAcceptanceStatus
from app.services.citation_utils import GroundedAnswerStrategy
from app.services.grounded_answer import GroundedTurnResult
from app.services.llm_generator import NO_EVIDENCE_MESSAGE
from app.utils.query_intent import AnswerContract, QueryIntent


class ExpectedBehavior(str, Enum):
    ANSWER = "answer"
    REFUSE = "refuse"
    CLARIFY = "clarify"


class FailureCode(str, Enum):
    CORPUS_INVALID = "CORPUS_INVALID"
    CLASSIFICATION_MISMATCH = "CLASSIFICATION_MISMATCH"
    REWRITE_LOSS = "REWRITE_LOSS"
    RETRIEVAL_MISS = "RETRIEVAL_MISS"
    EVIDENCE_GATE_REJECTED = "EVIDENCE_GATE_REJECTED"
    GENERATION_MISS = "GENERATION_MISS"
    FINALIZER_REJECTED = "FINALIZER_REJECTED"
    ANSWER_QUALITY_REJECTED = "ANSWER_QUALITY_REJECTED"
    SOURCE_QUALITY_DEGRADED = "SOURCE_QUALITY_DEGRADED"
    CITATION_MISMATCH = "CITATION_MISMATCH"
    REFUSAL_MISMATCH = "REFUSAL_MISMATCH"
    INFRA_FAILURE = "INFRA_FAILURE"


class CorpusDocument(BaseModel):
    alias: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    filename: str = Field(min_length=1)
    expected_pages: int | None = Field(default=None, ge=1)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    required: bool = True


class EvidenceTarget(BaseModel):
    document_alias: str = Field(min_length=1)
    pages: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_pages(self) -> "EvidenceTarget":
        if any(page < 1 for page in self.pages):
            raise ValueError("evidence target pages must be positive")
        if len(self.pages) != len(set(self.pages)):
            raise ValueError("evidence target pages must be unique")
        return self


class QualityCase(BaseModel):
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    previous_query: str | None = None
    behavior: ExpectedBehavior
    expected_intent: QueryIntent | None = None
    expected_answer_contract: AnswerContract | None = None
    evidence_targets: list[EvidenceTarget] = Field(default_factory=list)
    required_keywords: list[str] = Field(default_factory=list)
    forbidden_keywords: list[str] = Field(default_factory=list)
    exact_identifiers: list[str] = Field(default_factory=list)
    min_citations: int = Field(default=0, ge=0)
    critical: bool = False
    smoke: bool = False
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_expectations(self) -> "QualityCase":
        if self.behavior is ExpectedBehavior.ANSWER:
            if not self.evidence_targets:
                raise ValueError("answer cases require at least one evidence target")
            if self.min_citations < 1:
                raise ValueError("answer cases require at least one citation")
        elif self.min_citations:
            raise ValueError("refuse/clarify cases cannot require citations")
        return self


class QualityThresholds(BaseModel):
    critical_pass_rate: float = Field(default=1.0, ge=0, le=1)
    intent_accuracy: float = Field(default=0.95, ge=0, le=1)
    page_recall_at_5: float = Field(default=0.95, ge=0, le=1)
    answer_accuracy: float = Field(default=0.95, ge=0, le=1)
    refusal_accuracy: float = Field(default=0.95, ge=0, le=1)
    citation_validity: float = Field(default=1.0, ge=0, le=1)
    exact_identifier_accuracy: float = Field(default=0.99, ge=0, le=1)
    max_forbidden_keyword_violations: int = Field(default=0, ge=0)
    max_finalizer_recovery_rate: float = Field(default=0.1, ge=0, le=1)
    ocr_success_rate: float = Field(default=1.0, ge=0, le=1)
    ocr_page_coverage: float = Field(default=1.0, ge=0, le=1)
    ocr_max_weighted_cer: float = Field(default=0.2, ge=0)
    ocr_baseline_weighted_cer: float | None = Field(default=None, ge=0)
    ocr_max_cer_regression: float = Field(default=0.01, ge=0)


class QualityManifest(BaseModel):
    schema_version: Literal["1"] = "1"
    suite_name: str = Field(min_length=1)
    suite_version: str = Field(min_length=1)
    holdout: bool = False
    corpus: list[CorpusDocument] = Field(min_length=1)
    cases: list[QualityCase] = Field(min_length=1)
    thresholds: QualityThresholds = Field(default_factory=QualityThresholds)
    ocr_manifest: str | None = None

    @model_validator(mode="after")
    def validate_references(self) -> "QualityManifest":
        aliases = [document.alias for document in self.corpus]
        case_ids = [case.id for case in self.cases]
        filenames = [document.filename.casefold() for document in self.corpus]
        if len(aliases) != len(set(aliases)):
            raise ValueError("corpus aliases must be unique")
        if len(filenames) != len(set(filenames)):
            raise ValueError("corpus filenames must be unique")
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("quality case IDs must be unique")
        known = set(aliases)
        for case in self.cases:
            unknown = {
                target.document_alias
                for target in case.evidence_targets
                if target.document_alias not in known
            }
            if unknown:
                raise ValueError(
                    f"case {case.id} references unknown corpus aliases: {sorted(unknown)}"
                )
        return self

    def cases_for_mode(self, mode: Literal["smoke", "full"]) -> list[QualityCase]:
        if mode == "smoke":
            selected = [case for case in self.cases if case.smoke]
            if not selected:
                raise ValueError("smoke mode requested but the manifest has no smoke cases")
            return selected
        return list(self.cases)


class QualitySuiteLock(BaseModel):
    """Content-addressed freeze record for a versioned quality suite."""

    schema_version: Literal["1"] = "1"
    suite_name: str = Field(min_length=1)
    suite_version: str = Field(min_length=1)
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    files: dict[str, str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_files(self) -> "QualitySuiteLock":
        for relative_path, digest in self.files.items():
            path = Path(relative_path)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"suite lock path escapes suite root: {relative_path}")
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"suite lock has invalid sha256: {relative_path}")
        if "manifest.json" not in self.files:
            raise ValueError("suite lock must pin manifest.json")
        return self


class CorpusBinding(BaseModel):
    alias: str
    document_id: str
    filename: str
    page_count: int | None = None
    status: str


class CaseResult(BaseModel):
    id: str
    passed: bool
    critical: bool
    behavior: ExpectedBehavior
    failure_codes: list[FailureCode] = Field(default_factory=list)
    question: str
    standalone_query: str
    answer: str
    actual_intent: str
    actual_answer_contract: str
    answer_strategy: str
    answer_rejection_reason: str | None = None
    answer_acceptance: dict[str, Any] | None = None
    retrieved_sources: list[dict[str, Any]] = Field(default_factory=list)
    checks: dict[str, bool | int | float | str | list[str]] = Field(default_factory=dict)
    timings: dict[str, float] = Field(default_factory=dict)


class QualityMetrics(BaseModel):
    total_cases: int
    passed_cases: int
    overall_pass_rate: float
    critical_pass_rate: float
    intent_accuracy: float
    page_recall_at_5: float
    answer_accuracy: float
    refusal_accuracy: float
    citation_validity: float
    exact_identifier_accuracy: float
    forbidden_keyword_violations: int
    finalizer_recovery_rate: float


class QualityReport(BaseModel):
    schema_version: Literal["1"] = "1"
    suite_name: str
    suite_version: str
    mode: Literal["smoke", "full"]
    passed: bool
    violations: list[str]
    corpus: list[CorpusBinding]
    metrics: QualityMetrics
    results: list[CaseResult]
    ocr_summary: dict[str, Any] | None = None
    configuration: dict[str, Any] = Field(default_factory=dict)


def load_quality_manifest(path: str | Path) -> QualityManifest:
    return QualityManifest.model_validate_json(Path(path).read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_quality_suite_lock(
    manifest_path: str | Path,
    lock_path: str | Path | None = None,
) -> QualitySuiteLock:
    """Verify every frozen suite asset before executing a quality run.

    The lock is intentionally separate from the manifest so editing a test
    case, expected page, OCR label, or corpus file cannot silently change the
    meaning of a historical v1.0.1 result. A new suite version must be used
    for any intentional fixture change.
    """

    manifest_file = Path(manifest_path).resolve()
    suite_root = manifest_file.parent
    lock_file = (suite_root / "SUITE.lock.json") if lock_path is None else Path(lock_path).resolve()
    try:
        lock = QualitySuiteLock.model_validate_json(
            lock_file.read_text(encoding="utf-8")
        )
    except OSError as exc:
        raise ValueError(f"quality suite lock is missing: {lock_file}") from exc
    except (ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"quality suite lock is invalid: {lock_file}") from exc

    manifest = load_quality_manifest(manifest_file)
    if lock.suite_name != manifest.suite_name:
        raise ValueError(
            "quality suite lock name mismatch: "
            f"lock={lock.suite_name!r}, manifest={manifest.suite_name!r}"
        )
    if lock.suite_version != manifest.suite_version:
        raise ValueError(
            "quality suite lock version mismatch: "
            f"lock={lock.suite_version!r}, manifest={manifest.suite_version!r}"
        )

    actual_manifest_hash = _sha256_file(manifest_file)
    if actual_manifest_hash != lock.manifest_sha256:
        raise ValueError(
            "quality suite manifest hash mismatch: "
            f"expected={lock.manifest_sha256}, got={actual_manifest_hash}"
        )

    for relative_path, expected_hash in lock.files.items():
        asset = (suite_root / relative_path).resolve()
        try:
            asset.relative_to(suite_root)
        except ValueError as exc:
            raise ValueError(
                f"quality suite lock path escapes suite root: {relative_path}"
            ) from exc
        if not asset.is_file():
            raise ValueError(f"quality suite asset is missing: {relative_path}")
        actual_hash = _sha256_file(asset)
        if actual_hash != expected_hash:
            raise ValueError(
                f"quality suite asset hash mismatch: {relative_path} "
                f"expected={expected_hash}, got={actual_hash}"
            )

    return lock


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _contains(text: str, needle: str) -> bool:
    if any(character.isdigit() for character in needle):
        return _contains_identifier(text, needle)
    return _normalize(needle) in _normalize(text)


def _contains_identifier(text: str, identifier: str) -> bool:
    normalized_text = _normalize(text)
    normalized_identifier = _normalize(identifier)
    if any(character.isdigit() for character in normalized_identifier):
        # PDF/OCR extraction may add or remove spacing around an otherwise
        # exact number, unit, amount, or code. Preserve every glyph while
        # treating that layout-only difference as equivalent.
        normalized_text = re.sub(r"\s+", "", normalized_text)
        normalized_identifier = re.sub(r"\s+", "", normalized_identifier)
        return bool(
            re.search(
                rf"(?<!\d){re.escape(normalized_identifier)}(?!\d)",
                normalized_text,
            )
        )
    return normalized_identifier in normalized_text


def _citation_numbers(answer: str) -> list[int]:
    return [int(value) for value in re.findall(r"\[(\d+)\]", answer)]


def _looks_like_clarification(answer: str) -> bool:
    normalized = _normalize(answer)
    markers = (
        "หมายถึง",
        "โปรดระบุ",
        "กรุณาระบุ",
        "ขอรายละเอียด",
        "เอกสารใด",
        "which document",
        "could you clarify",
        "please specify",
    )
    return "?" in answer or "？" in answer or any(marker in normalized for marker in markers)


def _target_units(case: QualityCase, bindings: dict[str, CorpusBinding]) -> list[tuple[str, int | None]]:
    units: list[tuple[str, int | None]] = []
    for target in case.evidence_targets:
        binding = bindings[target.document_alias]
        if target.pages:
            units.extend((binding.document_id, page) for page in target.pages)
        else:
            units.append((binding.document_id, None))
    return units


def _source_hits_unit(source: Any, unit: tuple[str, int | None]) -> bool:
    document_id, page = unit
    if source.document_id != document_id:
        return False
    if page is None:
        return True
    start = source.page_start or source.page_end
    end = source.page_end or source.page_start
    return start is not None and end is not None and start <= page <= end


def evaluate_quality_case(
    case: QualityCase,
    turn: GroundedTurnResult,
    bindings: dict[str, CorpusBinding],
) -> CaseResult:
    plan = turn.planned.plan
    raw_sources = turn.planned.rag_result.parent_chunks[:5]
    answer = turn.answer
    failures: list[FailureCode] = []

    intent_ok = case.expected_intent is None or plan.effective_intent is case.expected_intent
    contract_ok = (
        case.expected_answer_contract is None
        or plan.answer_contract is case.expected_answer_contract
    )
    if not intent_ok or not contract_ok:
        failures.append(FailureCode.CLASSIFICATION_MISMATCH)

    rewritten_identifiers = [
        identifier
        for identifier in case.exact_identifiers
        if _contains_identifier(case.question, identifier)
        and not _contains_identifier(plan.standalone_query, identifier)
    ]
    rewrite_ok = not rewritten_identifiers
    if not rewrite_ok:
        failures.append(FailureCode.REWRITE_LOSS)

    units = _target_units(case, bindings)
    unit_hits = [any(_source_hits_unit(source, unit) for source in raw_sources) for unit in units]
    evidence_hits = sum(unit_hits)
    retrieval_ok = not units or all(unit_hits)
    if case.behavior is ExpectedBehavior.ANSWER and not retrieval_ok:
        failures.append(FailureCode.RETRIEVAL_MISS)

    rag = turn.planned.rag_result
    if (
        case.behavior is ExpectedBehavior.ANSWER
        and rag.retrieval_count > 0
        and not rag.parent_chunks
    ):
        failures.append(FailureCode.EVIDENCE_GATE_REJECTED)

    required_missing = [word for word in case.required_keywords if not _contains(answer, word)]
    forbidden_found = [word for word in case.forbidden_keywords if _contains(answer, word)]
    identifiers_missing = [
        identifier
        for identifier in case.exact_identifiers
        if not _contains_identifier(answer, identifier)
    ]
    facts_ok = not required_missing and not forbidden_found and not identifiers_missing
    if case.behavior is ExpectedBehavior.ANSWER and not facts_ok:
        failures.append(FailureCode.GENERATION_MISS)

    citations = _citation_numbers(answer)
    valid_citations = bool(citations) and all(
        1 <= citation <= len(turn.parent_chunks) for citation in citations
    )
    citation_ok = (
        case.min_citations == 0
        or (len(set(citations)) >= case.min_citations and valid_citations)
    )
    if not citation_ok:
        failures.append(FailureCode.CITATION_MISMATCH)

    is_refusal = answer == NO_EVIDENCE_MESSAGE
    if case.behavior is ExpectedBehavior.ANSWER:
        behavior_ok = not is_refusal
    elif case.behavior is ExpectedBehavior.REFUSE:
        behavior_ok = is_refusal and not turn.parent_chunks
    else:
        behavior_ok = not is_refusal and _looks_like_clarification(answer)
    if not behavior_ok:
        failures.append(FailureCode.REFUSAL_MISMATCH)

    finalizer_recovered = bool(
        turn.answer_rejection_reason
        and turn.answer_strategy is GroundedAnswerStrategy.EXTRACTIVE_FALLBACK
        and turn.answer_acceptance is not None
        and turn.answer_acceptance.status is AnswerAcceptanceStatus.PASS
        and retrieval_ok
        and facts_ok
        and citation_ok
        and behavior_ok
    )
    # A safe, correct fallback is an intentional production recovery path.
    # Keep critical cases strict and expose non-critical recoveries through a
    # suite-level rate instead of misreporting the delivered answer as wrong.
    if turn.answer_rejection_reason and (case.critical or not finalizer_recovered):
        failures.append(FailureCode.FINALIZER_REJECTED)

    acceptance = turn.answer_acceptance
    acceptance_ok = True
    if case.behavior is ExpectedBehavior.ANSWER:
        acceptance_ok = bool(
            acceptance is not None
            and acceptance.status is AnswerAcceptanceStatus.PASS
        )
        if acceptance is None or acceptance.status is AnswerAcceptanceStatus.FAIL:
            failures.append(FailureCode.ANSWER_QUALITY_REJECTED)
        elif acceptance.status is AnswerAcceptanceStatus.DEGRADED:
            failures.append(FailureCode.SOURCE_QUALITY_DEGRADED)

    # Stable order with no duplicate taxonomy entries.
    failures = list(dict.fromkeys(failures))
    passed = not failures
    return CaseResult(
        id=case.id,
        passed=passed,
        critical=case.critical,
        behavior=case.behavior,
        failure_codes=failures,
        question=case.question,
        standalone_query=plan.standalone_query,
        answer=answer,
        actual_intent=plan.effective_intent.value,
        actual_answer_contract=plan.answer_contract.value,
        answer_strategy=turn.answer_strategy.value,
        answer_rejection_reason=turn.answer_rejection_reason,
        answer_acceptance=(
            turn.answer_acceptance.to_dict()
            if turn.answer_acceptance is not None
            else None
        ),
        retrieved_sources=[
            {
                "document_id": source.document_id,
                "document_name": source.document_name,
                "page_start": source.page_start,
                "page_end": source.page_end,
                "score": round(source.best_child_similarity, 6),
            }
            for source in raw_sources
        ],
        checks={
            "intent_ok": intent_ok,
            "answer_contract_ok": contract_ok,
            "rewrite_ok": rewrite_ok,
            "rewritten_identifiers": rewritten_identifiers,
            "evidence_units": len(units),
            "evidence_hits": evidence_hits,
            "retrieval_ok": retrieval_ok,
            "behavior_ok": behavior_ok,
            "required_missing": required_missing,
            "forbidden_found": forbidden_found,
            "identifiers_missing": identifiers_missing,
            "facts_ok": facts_ok,
            "citation_count": len(set(citations)),
            "citation_ok": citation_ok,
            "finalizer_recovered": finalizer_recovered,
            "answer_acceptance_ok": acceptance_ok,
            "grounded": acceptance.grounded if acceptance is not None else False,
            "query_satisfied": (
                acceptance.query_satisfied if acceptance is not None else False
            ),
            "scope_covered": (
                acceptance.scope_covered if acceptance is not None else False
            ),
            "answer_coherent": (
                acceptance.answer_coherent if acceptance is not None else False
            ),
            "source_quality": (
                acceptance.source_quality.value
                if acceptance is not None
                else "unknown"
            ),
        },
        timings={
            "planning_seconds": turn.timings.planning_seconds,
            "generation_seconds": turn.timings.generation_seconds,
            "finalization_seconds": turn.timings.finalization_seconds,
            "total_seconds": turn.timings.total_seconds,
        },
    )


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 1.0


def build_quality_report(
    *,
    manifest: QualityManifest,
    mode: Literal["smoke", "full"],
    corpus: list[CorpusBinding],
    results: list[CaseResult],
    ocr_summary: dict[str, Any] | None = None,
    configuration: dict[str, Any] | None = None,
) -> QualityReport:
    selected_cases = {case.id: case for case in manifest.cases_for_mode(mode)}
    critical = [result for result in results if result.critical]
    intent_results = [
        result
        for result in results
        if selected_cases[result.id].expected_intent is not None
        or selected_cases[result.id].expected_answer_contract is not None
    ]
    answer_results = [result for result in results if result.behavior is ExpectedBehavior.ANSWER]
    refusal_results = [result for result in results if result.behavior is not ExpectedBehavior.ANSWER]
    citation_results = [
        result for result in results if selected_cases[result.id].min_citations > 0
    ]
    identifier_results = [
        result for result in results if selected_cases[result.id].exact_identifiers
    ]
    evidence_total = sum(int(result.checks["evidence_units"]) for result in answer_results)
    evidence_hits = sum(int(result.checks["evidence_hits"]) for result in answer_results)
    forbidden_count = sum(
        len(result.checks["forbidden_found"])  # type: ignore[arg-type]
        for result in results
    )
    recovered_count = sum(
        bool(result.checks.get("finalizer_recovered"))
        for result in answer_results
    )

    metrics = QualityMetrics(
        total_cases=len(results),
        passed_cases=sum(result.passed for result in results),
        overall_pass_rate=_ratio(sum(result.passed for result in results), len(results)),
        critical_pass_rate=_ratio(sum(result.passed for result in critical), len(critical)),
        intent_accuracy=_ratio(
            sum(
                bool(result.checks["intent_ok"])
                and bool(result.checks["answer_contract_ok"])
                for result in intent_results
            ),
            len(intent_results),
        ),
        page_recall_at_5=_ratio(evidence_hits, evidence_total),
        answer_accuracy=_ratio(
            sum(
                bool(result.checks["facts_ok"])
                and bool(result.checks["behavior_ok"])
                and bool(result.checks["citation_ok"])
                for result in answer_results
            ),
            len(answer_results),
        ),
        refusal_accuracy=_ratio(
            sum(bool(result.checks["behavior_ok"]) for result in refusal_results),
            len(refusal_results),
        ),
        citation_validity=_ratio(
            sum(bool(result.checks["citation_ok"]) for result in citation_results),
            len(citation_results),
        ),
        exact_identifier_accuracy=_ratio(
            sum(not result.checks["identifiers_missing"] for result in identifier_results),
            len(identifier_results),
        ),
        forbidden_keyword_violations=forbidden_count,
        finalizer_recovery_rate=_ratio(recovered_count, len(answer_results)),
    )

    thresholds = manifest.thresholds
    comparisons = (
        ("critical_pass_rate", metrics.critical_pass_rate, thresholds.critical_pass_rate),
        ("intent_accuracy", metrics.intent_accuracy, thresholds.intent_accuracy),
        ("page_recall_at_5", metrics.page_recall_at_5, thresholds.page_recall_at_5),
        ("answer_accuracy", metrics.answer_accuracy, thresholds.answer_accuracy),
        ("refusal_accuracy", metrics.refusal_accuracy, thresholds.refusal_accuracy),
        ("citation_validity", metrics.citation_validity, thresholds.citation_validity),
        (
            "exact_identifier_accuracy",
            metrics.exact_identifier_accuracy,
            thresholds.exact_identifier_accuracy,
        ),
    )
    violations = [
        f"{name}={actual:.3f} is below {minimum:.3f}"
        for name, actual, minimum in comparisons
        if actual < minimum
    ]
    if metrics.forbidden_keyword_violations > thresholds.max_forbidden_keyword_violations:
        violations.append(
            "forbidden_keyword_violations="
            f"{metrics.forbidden_keyword_violations} exceeds "
            f"{thresholds.max_forbidden_keyword_violations}"
        )
    if metrics.finalizer_recovery_rate > thresholds.max_finalizer_recovery_rate:
        violations.append(
            "finalizer_recovery_rate="
            f"{metrics.finalizer_recovery_rate:.3f} exceeds "
            f"{thresholds.max_finalizer_recovery_rate:.3f}"
        )
    if ocr_summary is not None:
        success_rate = ocr_summary.get("success_rate")
        coverage = ocr_summary.get("coverage_ratio")
        weighted_cer = ocr_summary.get("weighted_cer")
        if success_rate is None or success_rate < thresholds.ocr_success_rate:
            violations.append(
                f"ocr_success_rate={success_rate!r} is below {thresholds.ocr_success_rate:.3f}"
            )
        if coverage is None or coverage < thresholds.ocr_page_coverage:
            violations.append(
                f"ocr_page_coverage={coverage!r} is below {thresholds.ocr_page_coverage:.3f}"
            )
        if weighted_cer is None or weighted_cer > thresholds.ocr_max_weighted_cer:
            violations.append(
                f"ocr_weighted_cer={weighted_cer!r} exceeds {thresholds.ocr_max_weighted_cer:.3f}"
            )
        baseline = thresholds.ocr_baseline_weighted_cer
        if (
            baseline is not None
            and weighted_cer is not None
            and weighted_cer - baseline > thresholds.ocr_max_cer_regression
        ):
            violations.append(
                f"ocr_cer_regression={weighted_cer - baseline:.3f} exceeds "
                f"{thresholds.ocr_max_cer_regression:.3f}"
            )

    return QualityReport(
        suite_name=manifest.suite_name,
        suite_version=manifest.suite_version,
        mode=mode,
        passed=not violations,
        violations=violations,
        corpus=corpus,
        metrics=metrics,
        results=results,
        ocr_summary=ocr_summary,
        configuration=configuration or {},
    )


def render_markdown_report(report: QualityReport) -> str:
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"# Sundae Quality Gate: {status}",
        "",
        f"Suite: `{report.suite_name}` v`{report.suite_version}` ({report.mode})",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Cases passed | {report.metrics.passed_cases}/{report.metrics.total_cases} |",
        f"| Critical pass rate | {report.metrics.critical_pass_rate:.1%} |",
        f"| Intent / contract accuracy | {report.metrics.intent_accuracy:.1%} |",
        f"| Page Recall@5 | {report.metrics.page_recall_at_5:.1%} |",
        f"| Answer accuracy | {report.metrics.answer_accuracy:.1%} |",
        f"| Refusal / clarify accuracy | {report.metrics.refusal_accuracy:.1%} |",
        f"| Citation validity | {report.metrics.citation_validity:.1%} |",
        f"| Exact identifier accuracy | {report.metrics.exact_identifier_accuracy:.1%} |",
        f"| Forbidden keyword violations | {report.metrics.forbidden_keyword_violations} |",
        f"| Finalizer recovery rate | {report.metrics.finalizer_recovery_rate:.1%} |",
    ]
    if report.violations:
        lines.extend(["", "## Gate violations", ""])
        lines.extend(f"- {violation}" for violation in report.violations)
    if report.ocr_summary is not None:
        lines.extend(
            [
                "",
                "## OCR corpus",
                "",
                f"- Success rate: {report.ocr_summary.get('success_rate')}",
                f"- Page coverage: {report.ocr_summary.get('coverage_ratio')}",
                f"- Weighted CER: {report.ocr_summary.get('weighted_cer')}",
            ]
        )
    failed = [result for result in report.results if not result.passed]
    if failed:
        lines.extend(["", "## Failed cases", ""])
        for result in failed:
            codes = ", ".join(code.value for code in result.failure_codes)
            # ASCII keeps the report readable through Windows ``type`` even
            # when the active console code page is not UTF-8.
            lines.append(f"- `{result.id}` - {codes}")
    return "\n".join(lines) + "\n"
