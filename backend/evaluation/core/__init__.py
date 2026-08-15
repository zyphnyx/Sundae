"""Canonical evaluation contracts and serialization helpers."""

from .capabilities import DocumentCapabilityMatrix
from .io import dump_json, load_artifact, write_schema
from .models import (
    ActualRun,
    BenchmarkManifest,
    CalibrationRecord,
    CaseResult,
    CitationRecord,
    DocumentCapabilityMatrix as DocumentCapabilityMatrixModel,
    DocumentProfile,
    EvaluationArtifact,
    EvaluationCase,
    EvaluationOutcome,
    ExpectedBehavior,
    EvidenceExpectation,
    EvidenceRecord,
    ExternalEvaluation,
    CoverageGap,
    DisagreementRecord,
    MetricResult,
    ProvenanceRecord,
)

__all__ = [
    "ActualRun",
    "BenchmarkManifest",
    "CalibrationRecord",
    "CaseResult",
    "CitationRecord",
    "DocumentCapabilityMatrix",
    "DocumentCapabilityMatrixModel",
    "DocumentProfile",
    "CoverageGap",
    "DisagreementRecord",
    "EvaluationArtifact",
    "EvaluationCase",
    "EvaluationOutcome",
    "ExpectedBehavior",
    "EvidenceExpectation",
    "EvidenceRecord",
    "ExternalEvaluation",
    "MetricResult",
    "ProvenanceRecord",
    "dump_json",
    "load_artifact",
    "write_schema",
]
