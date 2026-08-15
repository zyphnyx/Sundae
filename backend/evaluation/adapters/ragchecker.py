"""Optional RAGChecker adapter for deep, claim-level diagnosis."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from evaluation.core.models import ActualRun, EvaluationCase, MetricResult, OutcomeStatus

from .base import AdapterResult, AdapterStatus, json_safe, module_available, package_version, skipped_result


EXPECTED_VERSION = "0.1.9"


class RAGCheckerAdapter:
    name = "ragchecker"
    distribution = "ragchecker"
    supported_languages = ("en",)

    def availability(self):
        return module_available("ragchecker", self.distribution)

    @staticmethod
    def to_payload(case: EvaluationCase, actual: ActualRun) -> dict[str, Any]:
        return {
            "query_id": case.case_id,
            "query": case.query or "",
            "gt_answer": case.expected_behavior.expected_answer or "",
            "response": actual.generated_answer or "",
            "retrieved_context": [
                {
                    "doc_id": evidence.provenance.document_id or evidence.provenance.document_name,
                    "text": evidence.text,
                }
                for evidence in actual.retrieved_evidence
                if evidence.text.strip()
            ],
        }

    @staticmethod
    def _metric_results(raw: Any) -> list[MetricResult]:
        output = getattr(raw, "metrics", raw)
        if hasattr(output, "model_dump"):
            output = output.model_dump()
        if not isinstance(output, dict):
            return []
        results: list[MetricResult] = []
        for group, values in output.items():
            if not isinstance(values, dict):
                continue
            for name, value in values.items():
                try:
                    score = float(value)
                except (TypeError, ValueError):
                    continue
                results.append(
                    MetricResult(
                        metric_id=f"ragchecker.{group}.{name}",
                        owner="ragchecker",
                        status=OutcomeStatus.PASS,
                        score=score,
                        metadata={"group": group, "language_policy": "stratify_by_language"},
                    )
                )
        return results

    def run(
        self,
        pairs: Iterable[tuple[EvaluationCase, ActualRun]],
        *,
        execute: bool = False,
        language: str = "en",
        extractor_model: str | None = None,
        checker_model: str | None = None,
    ) -> AdapterResult:
        availability = self.availability()
        if not availability.available:
            return skipped_result(self.name, availability, reason="RAGChecker is an isolated optional deep profile")
        pair_list = list(pairs)
        if not pair_list:
            return AdapterResult(
                adapter=self.name,
                status=AdapterStatus.SKIPPED,
                version=availability.version,
                message="no language-eligible canonical cases were supplied",
            )
        payload = {"results": [self.to_payload(case, actual) for case, actual in pair_list]}
        metadata = {
            "language": language,
            "supported_languages": list(self.supported_languages),
            "evaluator_model": checker_model or extractor_model,
            "language_stratified": True,
            "combined_with_other_evaluator_setup": False,
        }
        if language != "en" and not (extractor_model and checker_model):
            return AdapterResult(
                adapter=self.name,
                status=AdapterStatus.SKIPPED,
                version=availability.version,
                message="Thai/multilingual RAGChecker requires explicit evaluator models; scores are not assumed reliable",
                metadata=metadata,
                raw_output=payload,
            )
        if not execute:
            return AdapterResult(
                adapter=self.name,
                status=AdapterStatus.SKIPPED,
                version=availability.version,
                message="deep diagnostic execution is manual-only",
                metadata=metadata,
                raw_output=payload,
            )
        if not extractor_model or not checker_model:
            return AdapterResult(
                adapter=self.name,
                status=AdapterStatus.SKIPPED,
                version=availability.version,
                message="extractor and checker model names are required",
                metadata=metadata,
                raw_output=payload,
            )
        try:  # pragma: no cover - optional runtime
            from ragchecker import RAGChecker, RAGResults  # type: ignore[import-not-found]
            from ragchecker.metrics import all_metrics  # type: ignore[import-not-found]

            results = RAGResults.from_json(json.dumps(payload, ensure_ascii=False))
            evaluator = RAGChecker(
                extractor_name=extractor_model,
                checker_name=checker_model,
            )
            evaluator.evaluate(results, all_metrics)
            return AdapterResult(
                adapter=self.name,
                status=AdapterStatus.AVAILABLE,
                version=availability.version,
                metrics=self._metric_results(results),
                message="RAGChecker diagnostic completed",
                metadata=metadata,
                raw_output={"metrics": json_safe(getattr(results, "metrics", {}))},
            )
        except Exception as exc:
            return AdapterResult(
                adapter=self.name,
                status=AdapterStatus.FAILED,
                version=package_version(self.distribution),
                message=f"RAGChecker execution failed: {exc}",
                metadata=metadata,
            )


__all__ = ["EXPECTED_VERSION", "RAGCheckerAdapter"]
