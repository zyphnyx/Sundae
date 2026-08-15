"""DeepEval bridge for canonical Sundae RAG cases.

DeepEval remains optional and is never imported on module import.  The adapter
supports conversion-only smoke runs, which are deterministic and do not need
an API key or a Confident AI account, plus an explicit LLM execution mode.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Iterable, Sequence
from typing import Any

from evaluation.core.models import ActualRun, EvaluationCase, MetricResult, OutcomeStatus

from .base import AdapterResult, AdapterStatus, json_safe, module_available, package_version, skipped_result


EXPECTED_VERSION = "4.1.3"
PROFILE_METRICS = {
    "smoke": ("faithfulness", "answer_relevancy"),
    # Live smoke deliberately uses only metrics whose inputs are valid for
    # every fresh case, including abstentions and cases without references.
    "live": ("answer_relevancy", "faithfulness"),
    "full": (
        "contextual_precision",
        "contextual_recall",
        "contextual_relevancy",
        "answer_relevancy",
        "faithfulness",
    ),
}


class DeepEvalAdapter:
    name = "deepeval"
    distribution = "deepeval"

    def availability(self):
        return module_available("deepeval", self.distribution)

    @staticmethod
    def to_payload(case: EvaluationCase, actual: ActualRun) -> dict[str, Any]:
        """Return the stable fields accepted by DeepEval's LLMTestCase."""

        payload: dict[str, Any] = {
            "input": case.query or "",
            "actual_output": actual.generated_answer or "",
            "retrieval_context": [
                evidence.text
                for evidence in actual.retrieved_evidence
                if evidence.text.strip()
            ],
        }
        if case.expected_behavior.expected_answer is not None:
            payload["expected_output"] = case.expected_behavior.expected_answer
        return payload

    def to_test_case(self, case: EvaluationCase, actual: ActualRun) -> Any:
        """Create a real DeepEval ``LLMTestCase`` only when installed."""

        availability = self.availability()
        if not availability.available:
            raise RuntimeError(availability.reason or "DeepEval is unavailable")
        from deepeval.test_case import LLMTestCase  # type: ignore[import-not-found]

        return LLMTestCase(**self.to_payload(case, actual))

    @staticmethod
    def _metric_instance(
        name: str,
        *,
        model: Any | None = None,
        async_mode: bool = False,
    ) -> Any:
        from deepeval import metrics as deepeval_metrics  # type: ignore[import-not-found]

        class_names = {
            "contextual_precision": "ContextualPrecisionMetric",
            "contextual_recall": "ContextualRecallMetric",
            "contextual_relevancy": "ContextualRelevancyMetric",
            "answer_relevancy": "AnswerRelevancyMetric",
            "faithfulness": "FaithfulnessMetric",
        }
        metric_class = getattr(deepeval_metrics, class_names[name])
        kwargs = {"threshold": 0.0, "include_reason": True, "async_mode": async_mode}
        if model is not None:
            kwargs["model"] = model
        try:
            return metric_class(**kwargs)
        except TypeError:
            kwargs.pop("include_reason", None)
            try:
                return metric_class(**kwargs)
            except TypeError:
                kwargs.pop("async_mode", None)
                kwargs.pop("model", None)
                return metric_class(**kwargs)

    @staticmethod
    def _extract_scores(result: Any, metric_names: Sequence[str]) -> list[MetricResult]:
        values: dict[str, list[Any]] = {name: [] for name in metric_names}
        if hasattr(result, "test_results"):
            test_results = getattr(result, "test_results") or []
            for test_result in test_results:
                for metric_data in getattr(test_result, "metrics_data", ()) or ():
                    name = str(getattr(metric_data, "name", "")).strip().lower().replace(" ", "_")
                    if name in values:
                        values[name].append(getattr(metric_data, "score", None))
        if not any(values.values()) and isinstance(result, dict):
            values = {name: [result.get(name)] for name in metric_names}
        scores: list[MetricResult] = []
        for name in metric_names:
            numerics: list[float] = []
            for score in values.get(name, []):
                try:
                    if score is not None:
                        numerics.append(float(score))
                except (TypeError, ValueError):
                    continue
            numeric = sum(numerics) / len(numerics) if numerics else None
            observed_count = len(values.get(name, []))
            missing_count = max(0, observed_count - len(numerics))
            if numeric is None:
                metric_status = OutcomeStatus.DEGRADED
                metric_reason = "DeepEval returned no numeric score"
            elif missing_count:
                metric_status = OutcomeStatus.DEGRADED
                metric_reason = f"DeepEval returned numeric scores for {len(numerics)}/{observed_count} case(s)"
            else:
                metric_status = OutcomeStatus.PASS
                metric_reason = None
            scores.append(
                MetricResult(
                    metric_id=f"deepeval.{name}",
                    owner="deepeval",
                    status=metric_status,
                    score=numeric,
                    reason=metric_reason,
                    metadata={
                        "standard_metric": name,
                        "case_count": observed_count,
                        "numeric_case_count": len(numerics),
                        "missing_case_count": missing_count,
                    },
                )
            )
        return scores

    @staticmethod
    def _case_scores(
        result: Any,
        metric_names: Sequence[str],
        case_ids: Sequence[str],
    ) -> list[dict[str, Any]]:
        """Preserve per-case metric values for calibration and disagreement analysis."""

        output: list[dict[str, Any]] = []
        test_results = getattr(result, "test_results", None) if result is not None else None
        for index, test_result in enumerate(test_results or ()):
            row: dict[str, Any] = {
                "case_id": case_ids[index] if index < len(case_ids) else f"case-{index + 1}",
                "metrics": {},
            }
            for metric_data in getattr(test_result, "metrics_data", ()) or ():
                name = str(getattr(metric_data, "name", "")).strip().lower().replace(" ", "_")
                if name not in metric_names:
                    continue
                row["metrics"][name] = {
                    "score": getattr(metric_data, "score", None),
                    "reason": getattr(metric_data, "reason", None),
                    "success": getattr(metric_data, "success", None),
                    "threshold": getattr(metric_data, "threshold", None),
                }
            output.append(json_safe(row))
        return output

    @staticmethod
    def _compact_result(result: Any) -> dict[str, Any]:
        """Keep evaluator scores/reasons without duplicating full RAG prompts in the artifact."""

        safe = json_safe(result)
        if not isinstance(safe, dict):
            return {"result": safe}
        test_results = safe.get("test_results")
        if not isinstance(test_results, list):
            return {key: value for key, value in safe.items() if key in {"test_run_id", "confident_link"}}
        compact: list[dict[str, Any]] = []
        for row in test_results:
            if not isinstance(row, dict):
                continue
            metrics: list[dict[str, Any]] = []
            for metric in row.get("metrics_data") or []:
                if not isinstance(metric, dict):
                    continue
                metrics.append(
                    {
                        key: metric.get(key)
                        for key in (
                            "name",
                            "score",
                            "threshold",
                            "success",
                            "reason",
                            "error",
                            "evaluation_model",
                            "input_tokens",
                            "output_tokens",
                        )
                        if key in metric
                    }
                )
            compact.append(
                {
                    "name": row.get("name"),
                    "success": row.get("success"),
                    "metrics_data": metrics,
                }
            )
        return {
            "test_results": compact,
            "test_run_id": safe.get("test_run_id"),
            "confident_link": safe.get("confident_link"),
        }

    @staticmethod
    def _model_from_environment() -> tuple[Any | None, dict[str, Any], str | None]:
        """Build an explicitly configured local evaluator; never borrow production LLM settings."""

        provider = os.getenv("SUNDAE_EVAL_PROVIDER", "").strip().lower()
        model_name = os.getenv("SUNDAE_EVAL_MODEL", "").strip()
        base_url = os.getenv("SUNDAE_EVAL_BASE_URL", "http://localhost:11434").strip()
        temperature_raw = os.getenv("SUNDAE_EVAL_TEMPERATURE", "0").strip()
        independence = os.getenv("SUNDAE_EVAL_INDEPENDENCE", "").strip()
        if not provider or not model_name:
            return None, {
                "provider": provider or None,
                "model": model_name or None,
                "base_url": base_url,
                "temperature": temperature_raw,
                "saas_login_performed": False,
            }, "explicit SUNDAE_EVAL_PROVIDER and SUNDAE_EVAL_MODEL are required"
        if provider != "ollama":
            return None, {
                "provider": provider,
                "model": model_name,
                "base_url": base_url,
                "temperature": temperature_raw,
                "independence": independence or None,
                "saas_login_performed": False,
            }, f"unsupported local evaluator provider {provider!r}; only ollama is wired"
        try:
            temperature = float(temperature_raw)
        except ValueError:
            return None, {
                "provider": provider,
                "model": model_name,
                "base_url": base_url,
                "temperature": temperature_raw,
                "independence": independence or None,
                "saas_login_performed": False,
            }, "SUNDAE_EVAL_TEMPERATURE must be numeric"
        try:
            from deepeval.models import DeepEvalBaseLLM  # type: ignore[import-not-found]
            import ollama  # type: ignore[import-not-found]
        except Exception as exc:
            return None, {
                "provider": provider,
                "model": model_name,
                "base_url": base_url,
                "temperature": temperature,
                "independence": independence or None,
                "saas_login_performed": False,
            }, f"isolated evaluator dependencies are unavailable: {type(exc).__name__}: {exc}"

        generation_kwargs: dict[str, Any] = {}
        num_predict = os.getenv("SUNDAE_EVAL_NUM_PREDICT", "256").strip()
        try:
            generation_kwargs["num_predict"] = int(num_predict)
        except ValueError:
            return None, {
                "provider": provider,
                "model": model_name,
                "base_url": base_url,
                "temperature": temperature,
                "independence": independence or None,
                "saas_login_performed": False,
            }, "SUNDAE_EVAL_NUM_PREDICT must be an integer"

        identity = {
            "provider": provider,
            "runtime": "local_ollama",
            "model": model_name,
            "base_url": base_url,
            "temperature": temperature,
            "generation_kwargs": generation_kwargs,
            "async_mode": False,
            "independence": independence or None,
            "saas_login_performed": False,
        }
        class SundaeOllamaEvaluator(DeepEvalBaseLLM):
            """DeepEval local model bridge with Gemma thinking disabled.

            DeepEval's bundled OllamaModel does not expose Ollama's newer
            ``think`` request flag.  Gemma can otherwise put its reasoning in
            a separate field and return empty JSON to schema-based metrics.
            """

            def __init__(self) -> None:
                self.base_url = base_url.rstrip("/")
                self.temperature = temperature
                self.generation_kwargs = dict(generation_kwargs)
                super().__init__(model_name)

            def load_model(self) -> Any:
                return ollama.Client(host=self.base_url)

            @staticmethod
            def _messages(prompt: Any) -> list[dict[str, Any]]:
                return [{"role": "user", "content": str(prompt)}]

            def _result(self, response: Any, schema: Any | None) -> Any:
                content = str(getattr(getattr(response, "message", None), "content", "") or "")
                if schema is not None:
                    try:
                        return schema.model_validate_json(content)
                    except Exception:
                        return content
                return content

            def generate(self, prompt: Any, schema: Any | None = None) -> Any:
                response = self.model.chat(
                    model=self.name,
                    messages=self._messages(prompt),
                    think=False,
                    format=schema.model_json_schema() if schema is not None else None,
                    options={"temperature": self.temperature, **self.generation_kwargs},
                )
                return self._result(response, schema)

            async def a_generate(self, prompt: Any, schema: Any | None = None) -> Any:
                client = ollama.AsyncClient(host=self.base_url)
                response = await client.chat(
                    model=self.name,
                    messages=self._messages(prompt),
                    think=False,
                    format=schema.model_json_schema() if schema is not None else None,
                    options={"temperature": self.temperature, **self.generation_kwargs},
                )
                return self._result(response, schema)

            def get_model_name(self) -> str:
                return f"{self.name} (Ollama)"

            def supports_log_probs(self) -> bool:
                return False

            def supports_temperature(self) -> bool:
                return True

            def supports_structured_outputs(self) -> bool:
                return True

            def supports_json_mode(self) -> bool:
                return True

        return SundaeOllamaEvaluator(), identity, None

    def run(
        self,
        pairs: Iterable[tuple[EvaluationCase, ActualRun]],
        *,
        profile: str = "smoke",
        execute: bool = False,
        model: Any | None = None,
        metric_names: Sequence[str] | None = None,
    ) -> AdapterResult:
        availability = self.availability()
        if not availability.available:
            return skipped_result(self.name, availability)
        if profile not in PROFILE_METRICS:
            raise ValueError(f"unknown DeepEval profile: {profile}")
        pair_list = list(pairs)
        if not pair_list:
            return AdapterResult(
                adapter=self.name,
                status=AdapterStatus.SKIPPED,
                version=availability.version,
                message="no canonical RAG cases were supplied",
            )
        payloads = [self.to_payload(case, actual) for case, actual in pair_list]
        selected_metrics = tuple(metric_names or PROFILE_METRICS[profile])
        if not execute:
            return AdapterResult(
                adapter=self.name,
                status=AdapterStatus.SKIPPED,
                version=availability.version,
                message="conversion smoke completed; LLM execution requires explicit enablement",
                metadata={
                    "profile": profile,
                    "case_count": len(payloads),
                    "metric_names": list(selected_metrics),
                    "saas_login_performed": False,
                    "payloads_converted": len(payloads),
                },
                raw_output={"test_cases": payloads},
            )
        model_identity: dict[str, Any] = {}
        if model is None:
            model, model_identity, model_error = self._model_from_environment()
            if model_error:
                return AdapterResult(
                    adapter=self.name,
                    status=AdapterStatus.SKIPPED,
                    version=availability.version,
                    message=f"LLM execution requested but {model_error}",
                    metadata={
                        "profile": profile,
                        "saas_login_performed": False,
                        "evaluator_identity": model_identity,
                    },
                    raw_output={"test_cases": payloads},
                )

        # Avoid dotenv side effects and do not call ``deepeval login``.
        os.environ.setdefault("DEEPEVAL_DISABLE_DOTENV", "1")
        # DeepEval's local progress output contains Unicode glyphs.  The
        # Windows desktop process may otherwise expose a cp1252 stream and
        # fail before the evaluator makes its first request.
        for stream in (sys.stdout, sys.stderr):
            reconfigure = getattr(stream, "reconfigure", None)
            if callable(reconfigure):
                try:
                    reconfigure(encoding="utf-8", errors="replace")
                except Exception:
                    pass
        started = time.perf_counter()
        try:
            import deepeval  # type: ignore[import-not-found]

            test_cases = [self.to_test_case(case, actual) for case, actual in pair_list]
            metrics = [
                self._metric_instance(name, model=model, async_mode=False)
                for name in selected_metrics
            ]
            from deepeval.evaluate.configs import (  # type: ignore[import-not-found]
                AsyncConfig,
                CacheConfig,
                DisplayConfig,
                ErrorConfig,
            )

            result = deepeval.evaluate(
                test_cases=test_cases,
                metrics=metrics,
                async_config=AsyncConfig(run_async=False, max_concurrent=1),
                display_config=DisplayConfig(
                    show_indicator=False,
                    print_results=False,
                    inspect_after_run=False,
                ),
                cache_config=CacheConfig(write_cache=False, use_cache=False),
                error_config=ErrorConfig(ignore_errors=True, skip_on_missing_params=False),
            )
            safe_result = json_safe(result)
            case_ids = [case.case_id for case, _actual in pair_list]
            case_scores = self._case_scores(result, selected_metrics, case_ids)
            duration = time.perf_counter() - started
            return AdapterResult(
                adapter=self.name,
                status=AdapterStatus.AVAILABLE,
                version=availability.version,
                metrics=self._extract_scores(result, selected_metrics),
                message="DeepEval evaluation completed locally",
                metadata={
                    "profile": profile,
                    "case_count": len(test_cases),
                    "saas_login_performed": False,
                    "model_configured": True,
                    "evaluator_identity": model_identity or {
                        "provider": "explicit_model_object",
                        "model": getattr(model, "model", None),
                        "saas_login_performed": False,
                    },
                    "metric_names": list(selected_metrics),
                },
                duration_seconds=duration,
                call_count=len(test_cases) * len(selected_metrics),
                raw_output={
                    "case_scores": case_scores,
                    "result_type": type(result).__name__,
                    "result_summary": self._compact_result(result),
                },
            )
        except Exception as exc:  # pragma: no cover - optional runtime
            duration = time.perf_counter() - started
            return AdapterResult(
                adapter=self.name,
                status=AdapterStatus.FAILED,
                version=package_version(self.distribution),
                message=f"DeepEval execution failed: {exc}",
                duration_seconds=duration,
                call_count=len(pair_list) * len(selected_metrics),
                metadata={
                    "profile": profile,
                    "saas_login_performed": False,
                    "evaluator_identity": model_identity,
                    "metric_names": list(selected_metrics),
                },
            )


__all__ = ["DeepEvalAdapter", "EXPECTED_VERSION", "PROFILE_METRICS"]
