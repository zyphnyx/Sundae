"""Versioned, optional-field evaluation representation.

The models deliberately describe evidence and contracts without importing any
Sundae production service.  A parsing-only case can leave query and answer
fields empty; a semantic RAG case can leave structural fields empty.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


SCHEMA_VERSION = "1.1"


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        populate_by_name=True,
        validate_assignment=True,
    )


class OutcomeStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    DEGRADED = "degraded"
    SKIPPED = "skipped"
    UNAVAILABLE = "unavailable"


class ResultClassification(str, Enum):
    SOFTWARE_DEFECT = "software_defect"
    SOURCE_LIMITED = "source_limited"
    CONFIGURATION = "configuration"
    UNKNOWN = "unknown"


class DataOrigin(str, Enum):
    HUMAN = "human"
    REGRESSION = "regression"
    SYNTHETIC = "synthetic"
    EXTERNAL = "external"


class TextSource(str, Enum):
    CLEAN_NATIVE = "clean_native"
    DEGRADED_NATIVE = "degraded_native"
    SCANNED = "scanned"
    MIXED_NATIVE_SCANNED = "mixed_native_scanned"


class LanguageTag(str, Enum):
    THAI = "th"
    ENGLISH = "en"
    MULTILINGUAL = "mixed"
    UNKNOWN = "unknown"


class LayoutTag(str, Enum):
    SIMPLE_SINGLE_COLUMN = "simple_single_column"
    MULTI_COLUMN = "multi_column"
    COMPLEX_LAYOUT = "complex_layout"
    REPEATED_HEADERS_FOOTERS = "repeated_headers_footers"


class StructureTag(str, Enum):
    NO_RELIABLE_HIERARCHY = "no_reliable_hierarchy"
    FLAT_HEADINGS = "flat_headings"
    NUMBERED_HIERARCHY = "numbered_hierarchy"
    NESTED_HIERARCHY = "nested_hierarchy"
    REPEATED_OCR_HEADINGS = "repeated_ocr_headings"
    MALFORMED_HEADINGS = "malformed_headings"


class ContentTag(str, Enum):
    PROSE = "prose"
    TABLES = "tables"
    FORMULAS = "formulas"
    KEY_VALUE_FORMS = "key_value_forms"
    MIXED = "mixed"


class QualityTag(str, Enum):
    CLEAN = "clean"
    MINOR_OCR_NOISE = "minor_ocr_noise"
    MODERATE_DEGRADATION = "moderate_degradation"
    SEVERE_DEGRADATION = "severe_degradation"


class ScaleTag(str, Enum):
    SHORT = "short"
    LONG_DOCUMENT = "long_document"
    LONG_STRUCTURAL_SCOPE = "long_structural_scope"


class DocumentCapabilityMatrix(StrictModel):
    """Independent capability dimensions; values are intentionally lists."""

    text_source: list[TextSource] = Field(default_factory=list)
    language: list[LanguageTag] = Field(default_factory=list)
    layout: list[LayoutTag] = Field(default_factory=list)
    structure: list[StructureTag] = Field(default_factory=list)
    content: list[ContentTag] = Field(default_factory=list)
    quality: list[QualityTag] = Field(default_factory=list)
    scale: list[ScaleTag] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


DocumentProfile = DocumentCapabilityMatrix


class ProvenanceRecord(StrictModel):
    document_id: str | None = None
    document_name: str | None = None
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    span_start: int | None = Field(default=None, ge=0)
    span_end: int | None = Field(default=None, ge=0)
    ingestion_run_id: str | None = None
    parser: str | None = None
    extractor: str | None = None
    content_hash: str | None = None
    source_uri: str | None = None

    @model_validator(mode="after")
    def validate_ranges(self) -> "ProvenanceRecord":
        if (
            self.page_start is not None
            and self.page_end is not None
            and self.page_end < self.page_start
        ):
            raise ValueError("page_end must be greater than or equal to page_start")
        if (
            self.span_start is not None
            and self.span_end is not None
            and self.span_end < self.span_start
        ):
            raise ValueError("span_end must be greater than or equal to span_start")
        return self


class EvidenceRecord(StrictModel):
    evidence_id: str
    text: str = ""
    rank: int | None = Field(default=None, ge=1)
    score: float | None = None
    provenance: ProvenanceRecord = Field(default_factory=ProvenanceRecord)
    canonical_slice: str | None = None
    retrieval_source: str | None = None
    is_relevant: bool | None = None


class RankingRecord(StrictModel):
    evidence_id: str
    rank: int = Field(ge=1)
    score: float | None = None


class CitationRecord(StrictModel):
    citation_id: str
    evidence_ids: list[str] = Field(default_factory=list)
    document_id: str | None = None
    document_name: str | None = None
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    source_owned: bool | None = None


class StructuralTrace(StrictModel):
    scope_id: str | None = None
    heading: str | None = None
    kind: str | None = None
    ordinal: str | None = None
    boundary_complete: bool | None = None
    selected_pages: list[int] = Field(default_factory=list)
    selected_evidence_ids: list[str] = Field(default_factory=list)
    navigation_status: str | None = None
    trace: dict[str, Any] = Field(default_factory=dict)


class LatencyBreakdown(StrictModel):
    ingestion_seconds: float | None = Field(default=None, ge=0)
    retrieval_seconds: float | None = Field(default=None, ge=0)
    generation_seconds: float | None = Field(default=None, ge=0)
    evaluation_seconds: float | None = Field(default=None, ge=0)
    total_seconds: float | None = Field(default=None, ge=0)


class EvidenceExpectation(StrictModel):
    document_id: str | None = None
    document_name: str | None = None
    pages: list[int] = Field(default_factory=list)
    text_fragments: list[str] = Field(default_factory=list)
    span_ids: list[str] = Field(default_factory=list)


class StructuralExpectation(StrictModel):
    scope_id: str | None = None
    heading: str | None = None
    kind: str | None = None
    ordinal: str | None = None
    pages: list[int] = Field(default_factory=list)
    boundary_required: bool | None = None


class ExpectedBehavior(StrictModel):
    answer_contract: str | None = None
    expected_answer: str | None = None
    expected_facts: list[str] = Field(default_factory=list)
    expected_evidence: list[EvidenceExpectation] = Field(default_factory=list)
    expected_relevant_documents: list[str] = Field(default_factory=list)
    expected_structural_scope: StructuralExpectation | None = None
    required_behaviors: list[str] = Field(default_factory=list)
    forbidden_behaviors: list[str] = Field(default_factory=list)
    expected_abstention: bool | None = None
    expected_status: str | None = None
    active_ingestion_run_id: str | None = None


class ActualRun(StrictModel):
    run_id: str
    status: str | None = None
    reason: str | None = None
    retrieved_evidence: list[EvidenceRecord] = Field(default_factory=list)
    ranking: list[RankingRecord] = Field(default_factory=list)
    structural_trace: StructuralTrace | None = None
    canonical_evidence_slices: list[EvidenceRecord] = Field(default_factory=list)
    generated_answer: str | None = None
    citations: list[CitationRecord] = Field(default_factory=list)
    ingestion_run_id: str | None = None
    active_ingestion_run_id: str | None = None
    parser: str | None = None
    extractor: str | None = None
    evaluator_model: str | None = None
    raw_generated_answer: str | None = None
    generation_strategy: str | None = None
    reason_codes: list[str] = Field(default_factory=list)
    query_trace: dict[str, Any] = Field(default_factory=dict)
    latency: LatencyBreakdown = Field(default_factory=LatencyBreakdown)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvaluationCase(StrictModel):
    case_id: str
    dataset: str
    origin: DataOrigin = DataOrigin.REGRESSION
    document_ids: list[str] = Field(default_factory=list)
    query: str | None = None
    operation: str | None = None
    document_profile: DocumentCapabilityMatrix | None = None
    expected_behavior: ExpectedBehavior = Field(default_factory=ExpectedBehavior)
    metadata: dict[str, Any] = Field(default_factory=dict)


class MetricResult(StrictModel):
    metric_id: str
    owner: Literal["sundae", "deepeval", "ragchecker", "ragas", "docling-eval", "benchmark"]
    status: OutcomeStatus
    score: float | None = None
    threshold: float | None = None
    reason: str | None = None
    first_failing_layer: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvaluationOutcome(StrictModel):
    status: OutcomeStatus
    classification: ResultClassification = ResultClassification.UNKNOWN
    reason: str | None = None
    first_failing_layer: str | None = None
    metric_ids: list[str] = Field(default_factory=list)


class CaseResult(StrictModel):
    case: EvaluationCase
    actual_run: ActualRun | None = None
    metrics: list[MetricResult] = Field(default_factory=list)
    outcome: EvaluationOutcome


class BenchmarkManifest(StrictModel):
    name: str
    version: str
    upstream_source: str
    upstream_revision: str | None = None
    purpose: str
    supported_dimensions: list[str] = Field(default_factory=list)
    language_coverage: list[str] = Field(default_factory=list)
    license_usage_notes: str
    required_adapter: str
    required_optional_dependency_profile: str | None = None
    local_dataset_path_env: str | None = None
    ci_safe: bool = False
    manual_only: bool = True
    bundled: bool = False
    score_family: str | None = None


class ExternalEvaluation(StrictModel):
    adapter: str
    version: str | None = None
    status: OutcomeStatus
    metrics: list[MetricResult] = Field(default_factory=list)
    message: str | None = None
    duration_seconds: float | None = Field(default=None, ge=0)
    call_count: int | None = Field(default=None, ge=0)
    token_usage: dict[str, int | float | None] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    raw_output: dict[str, Any] | None = None


class RunMetadata(StrictModel):
    run_id: str
    schema_version: str = SCHEMA_VERSION
    started_at_utc: str
    git_commit: str | None = None
    worktree_status: str | None = None
    runner_version: str
    profile: str
    evaluator_dependencies: dict[str, str | None] = Field(default_factory=dict)
    evaluator_models: dict[str, str | None] = Field(default_factory=dict)
    production_identity: dict[str, Any] = Field(default_factory=dict)
    evaluator_identity: dict[str, Any] = Field(default_factory=dict)
    benchmark_versions: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AggregateOutcome(StrictModel):
    status: OutcomeStatus
    pass_count: int = Field(default=0, ge=0)
    fail_count: int = Field(default=0, ge=0)
    degraded_count: int = Field(default=0, ge=0)
    skipped_count: int = Field(default=0, ge=0)
    unavailable_count: int = Field(default=0, ge=0)
    reason: str | None = None


class CalibrationRecord(StrictModel):
    case_id: str
    language: str
    variant: str
    expected_order: int | None = Field(default=None, ge=1)
    observed_scores: dict[str, float | None] = Field(default_factory=dict)
    observed_rank: dict[str, int | None] = Field(default_factory=dict)
    directionally_correct: dict[str, bool | None] = Field(default_factory=dict)
    status: OutcomeStatus
    reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DisagreementRecord(StrictModel):
    case_id: str
    metric_id: str
    sundae_status: OutcomeStatus
    external_status: OutcomeStatus
    agreement: bool | None = None
    sundae_score: float | None = None
    external_score: float | None = None
    notes: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CoverageGap(StrictModel):
    dimension: str
    status: Literal["covered", "missing", "partial", "not_applicable"]
    observed_case_count: int = Field(default=0, ge=0)
    notes: str | None = None


class EvaluationArtifact(StrictModel):
    schema_version: str = SCHEMA_VERSION
    run: RunMetadata
    benchmark: BenchmarkManifest | None = None
    source_artifacts: list[str] = Field(default_factory=list)
    cases: list[CaseResult] = Field(default_factory=list)
    external_evaluations: list[ExternalEvaluation] = Field(default_factory=list)
    aggregate_metrics: dict[str, bool | float | int | str | None] = Field(default_factory=dict)
    outcome: AggregateOutcome
    performance: LatencyBreakdown = Field(default_factory=LatencyBreakdown)
    calibration: list[CalibrationRecord] = Field(default_factory=list)
    disagreements: list[DisagreementRecord] = Field(default_factory=list)
    coverage_gaps: list[CoverageGap] = Field(default_factory=list)


__all__ = [
    "SCHEMA_VERSION",
    "ActualRun",
    "AggregateOutcome",
    "BenchmarkManifest",
    "CaseResult",
    "CalibrationRecord",
    "CitationRecord",
    "ContentTag",
    "CoverageGap",
    "DataOrigin",
    "DisagreementRecord",
    "DocumentCapabilityMatrix",
    "DocumentProfile",
    "EvaluationArtifact",
    "EvaluationCase",
    "EvaluationOutcome",
    "EvidenceExpectation",
    "EvidenceRecord",
    "ExpectedBehavior",
    "ExternalEvaluation",
    "LanguageTag",
    "LayoutTag",
    "LatencyBreakdown",
    "MetricResult",
    "OutcomeStatus",
    "ProvenanceRecord",
    "QualityTag",
    "RankingRecord",
    "ResultClassification",
    "RunMetadata",
    "ScaleTag",
    "StructuralExpectation",
    "StructuralTrace",
    "StructureTag",
    "TextSource",
]
