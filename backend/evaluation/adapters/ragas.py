"""Optional Ragas second-opinion and candidate-testset bridge."""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any

from evaluation.core.models import ActualRun, DataOrigin, EvaluationCase, MetricResult, OutcomeStatus

from .base import AdapterResult, AdapterStatus, json_safe, module_available, package_version, skipped_result


EXPECTED_VERSION = "0.4.3"


class RagasAdapter:
    name = "ragas"
    distribution = "ragas"

    def availability(self):
        return module_available("ragas", self.distribution)

    @staticmethod
    def to_sample(case: EvaluationCase, actual: ActualRun) -> dict[str, Any]:
        """Use current Ragas field names and keep a legacy-compatible view."""

        sample = {
            "user_input": case.query or "",
            "response": actual.generated_answer or "",
            "retrieved_contexts": [
                evidence.text for evidence in actual.retrieved_evidence if evidence.text.strip()
            ],
            "reference": case.expected_behavior.expected_answer or "",
            "sundae_case_id": case.case_id,
            "sundae_origin": case.origin.value if hasattr(case.origin, "value") else str(case.origin),
        }
        sample["question"] = sample["user_input"]
        sample["answer"] = sample["response"]
        sample["contexts"] = sample["retrieved_contexts"]
        sample["ground_truth"] = sample["reference"]
        return sample

    @staticmethod
    def candidate_synthetic_metadata(case: EvaluationCase) -> dict[str, Any]:
        return {
            "origin": DataOrigin.SYNTHETIC.value,
            "self_certifying": False,
            "requires_human_or_independent_validation": True,
            "source_case_id": case.case_id,
        }

    def run(
        self,
        pairs: Iterable[tuple[EvaluationCase, ActualRun]],
        *,
        execute: bool = False,
    ) -> AdapterResult:
        availability = self.availability()
        if not availability.available:
            return skipped_result(self.name, availability)
        pair_list = list(pairs)
        rows = [self.to_sample(case, actual) for case, actual in pair_list]
        metadata = {
            "case_count": len(rows),
            "telemetry_opt_out_requested": os.getenv("SUNDAE_EVAL_ENABLE_TELEMETRY", "0") != "1",
            "synthetic_cases_self_certifying": False,
        }
        if metadata["telemetry_opt_out_requested"]:
            # Ragas documents this opt-out variable.  It is set only for the
            # isolated evaluator process, never in backend production startup.
            os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
        if not execute:
            return AdapterResult(
                adapter=self.name,
                status=AdapterStatus.SKIPPED,
                version=availability.version,
                message="Ragas conversion completed; evaluation is complementary and explicitly enabled",
                metadata=metadata,
                raw_output={"rows": rows},
            )
        try:  # pragma: no cover - optional runtime
            from ragas import evaluate  # type: ignore[import-not-found]

            dataset = None
            try:
                from ragas import EvaluationDataset  # type: ignore[import-not-found]

                dataset = EvaluationDataset.from_list(rows)
            except (ImportError, AttributeError):
                from datasets import Dataset  # type: ignore[import-not-found]

                dataset = Dataset.from_list(rows)

            metric_objects: list[Any] = []
            try:
                from ragas.metrics.collections import (  # type: ignore[import-not-found]
                    AnswerRelevancy,
                    ContextPrecisionWithReference,
                    ContextRecall,
                    Faithfulness,
                )

                metric_objects = [
                    AnswerRelevancy(),
                    Faithfulness(),
                    ContextPrecisionWithReference(),
                    ContextRecall(),
                ]
            except (ImportError, AttributeError):
                from ragas.metrics import (  # type: ignore[import-not-found]
                    answer_relevancy,
                    context_precision,
                    context_recall,
                    faithfulness,
                )

                metric_objects = [answer_relevancy, faithfulness, context_precision, context_recall]
            result = evaluate(dataset=dataset, metrics=metric_objects)
            raw = result.to_pandas().to_dict(orient="records") if hasattr(result, "to_pandas") else {}
            return AdapterResult(
                adapter=self.name,
                status=AdapterStatus.AVAILABLE,
                version=availability.version,
                message="Ragas evaluation completed",
                metadata=metadata,
                raw_output={"scores": json_safe(raw)},
            )
        except Exception as exc:
            return AdapterResult(
                adapter=self.name,
                status=AdapterStatus.FAILED,
                version=package_version(self.distribution),
                message=f"Ragas execution failed: {exc}",
                metadata=metadata,
            )


__all__ = ["EXPECTED_VERSION", "RagasAdapter"]
