"""DeepEval bridge for canonical Sundae RAG cases.

DeepEval remains optional and is never imported on module import.  The adapter
supports conversion-only smoke runs, which are deterministic and do not need
an API key or a Confident AI account, plus an explicit LLM execution mode.
"""

from __future__ import annotations

import os
import re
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
    def _metric_name(metric_data: Any) -> str:
        return str(getattr(metric_data, "name", "")).strip().lower().replace(" ", "_")

    @staticmethod
    def _numeric(value: Any) -> float | None:
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _case_index(test_result: Any, fallback: int, case_count: int) -> int | None:
        name = str(getattr(test_result, "name", "") or "")
        match = re.search(r"(?:test[_-]?case|case)[_-]?(\d+)$", name, flags=re.IGNORECASE)
        if match:
            index = int(match.group(1))
            return index if 0 <= index < case_count else None
        return fallback if fallback < case_count else None

    @staticmethod
    def _metric_payload(metric_data: Any) -> dict[str, Any]:
        payload = {
            "score": getattr(metric_data, "score", None),
            "reason": getattr(metric_data, "reason", None),
            "success": getattr(metric_data, "success", None),
            "threshold": getattr(metric_data, "threshold", None),
        }
        error = getattr(metric_data, "error", None)
        if error is not None:
            payload["error"] = error
        return json_safe(payload)

    @classmethod
    def _normalize_case_scores(
        cls,
        result: Any,
        metric_names: Sequence[str],
        case_ids: Sequence[str],
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        """Map framework rows to one deterministic row per case and metric.

        DeepEval can emit duplicate metric entries for one test case and can
        return rows without a usable case name.  The original compact result
        remains untouched; this normalized view is the only one used for
        aggregate scores and cross-checks.
        """

        normalized_names = tuple(str(name).strip().lower().replace(" ", "_") for name in metric_names)
        rows: list[dict[str, Any]] = [
            {"case_id": str(case_id), "metrics": {}}
            for case_id in case_ids
        ]
        accounting: dict[str, dict[str, Any]] = {
            name: {
                "case_count": len(rows),
                "raw_metric_row_count": 0,
                "duplicate_metric_row_count": 0,
                "numeric_case_count": 0,
                "missing_case_count": 0,
                "error_case_count": 0,
                "missing_case_ids": [],
                "error_case_ids": [],
            }
            for name in normalized_names
        }
        test_results = getattr(result, "test_results", None) if result is not None else None
        test_results = list(test_results or [])
        for index, test_result in enumerate(test_results):
            case_index = cls._case_index(test_result, index, len(rows))
            if case_index is None:
                continue
            row = rows[case_index]
            for metric_data in getattr(test_result, "metrics_data", ()) or ():
                name = cls._metric_name(metric_data)
                if name not in accounting:
                    continue
                metric_accounting = accounting[name]
                metric_accounting["raw_metric_row_count"] += 1
                candidate = cls._metric_payload(metric_data)
                existing = row["metrics"].get(name)
                if existing is None:
                    row["metrics"][name] = candidate
                    continue
                metric_accounting["duplicate_metric_row_count"] += 1
                duplicate_count = int(existing.get("duplicate_count") or 0) + 1
                existing["duplicate_count"] = duplicate_count
                if candidate.get("error"):
                    existing.setdefault("duplicate_errors", []).append(candidate["error"])
                if cls._numeric(existing.get("score")) is None and cls._numeric(candidate.get("score")) is not None:
                    candidate["duplicate_count"] = duplicate_count
                    if existing.get("error"):
                        candidate["replaced_error"] = existing["error"]
                    row["metrics"][name] = candidate

        for row in rows:
            for name in normalized_names:
                metric_accounting = accounting[name]
                metric = row["metrics"].get(name)
                if metric is None:
                    metric = {
                        "score": None,
                        "reason": None,
                        "success": False,
                        "threshold": None,
                        "error": "metric result missing",
                        "result_status": "missing",
                    }
                    row["metrics"][name] = metric
                numeric = cls._numeric(metric.get("score"))
                if numeric is None:
                    metric_accounting["missing_case_count"] += 1
                    metric_accounting["missing_case_ids"].append(row["case_id"])
                else:
                    metric_accounting["numeric_case_count"] += 1
                if metric.get("error") or metric.get("replaced_error"):
                    metric_accounting["error_case_count"] += 1
                    metric_accounting["error_case_ids"].append(row["case_id"])

        return json_safe(rows), json_safe(accounting)

    @classmethod
    def _extract_scores(
        cls,
        result: Any,
        metric_names: Sequence[str],
        case_ids: Sequence[str] | None = None,
        normalized: tuple[list[dict[str, Any]], dict[str, dict[str, Any]]] | None = None,
    ) -> list[MetricResult]:
        if case_ids is None:
            test_results = getattr(result, "test_results", None) if result is not None else None
            count = len(list(test_results or [])) or 1
            case_ids = [f"case-{index + 1}" for index in range(count)]
        _case_scores, accounting = normalized or cls._normalize_case_scores(result, metric_names, case_ids)
        scores: list[MetricResult] = []
        for name in metric_names:
            metric_accounting = accounting.get(name, {})
            numeric_count = int(metric_accounting.get("numeric_case_count") or 0)
            case_count = int(metric_accounting.get("case_count") or len(case_ids))
            values = [
                cls._numeric(((row.get("metrics") or {}).get(name) or {}).get("score"))
                for row in _case_scores
            ]
            numerics = [value for value in values if value is not None]
            numeric = sum(numerics) / len(numerics) if numerics else None
            missing_count = int(metric_accounting.get("missing_case_count") or 0)
            duplicate_count = int(metric_accounting.get("duplicate_metric_row_count") or 0)
            if numeric is None:
                metric_status = OutcomeStatus.DEGRADED
                metric_reason = f"DeepEval returned no numeric score for {case_count} case(s)"
            elif missing_count:
                metric_status = OutcomeStatus.DEGRADED
                metric_reason = f"DeepEval returned numeric scores for {numeric_count}/{case_count} case(s)"
            elif duplicate_count:
                metric_status = OutcomeStatus.DEGRADED
                metric_reason = f"DeepEval returned {duplicate_count} duplicate metric row(s); normalized to one row per case"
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
                        "case_count": case_count,
                        "numeric_case_count": numeric_count,
                        "missing_case_count": missing_count,
                        "error_case_count": metric_accounting.get("error_case_count", 0),
                        "raw_metric_row_count": metric_accounting.get("raw_metric_row_count", 0),
                        "duplicate_metric_row_count": duplicate_count,
                        "missing_case_ids": metric_accounting.get("missing_case_ids", []),
                        "error_case_ids": metric_accounting.get("error_case_ids", []),
                    },
                )
            )
        return scores

    @classmethod
    def _case_scores(
        cls,
        result: Any,
        metric_names: Sequence[str],
        case_ids: Sequence[str],
    ) -> list[dict[str, Any]]:
        """Preserve exactly one normalized metric row per supplied case."""

        rows, _accounting = cls._normalize_case_scores(result, metric_names, case_ids)
        return rows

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
        telemetry_opt_out = os.getenv("DEEPEVAL_TELEMETRY_OPT_OUT", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        if not provider or not model_name:
            return None, {
                "provider": provider or None,
                "model": model_name or None,
                "base_url": base_url,
                "temperature": temperature_raw,
                "saas_login_performed": False,
            }, "explicit SUNDAE_EVAL_PROVIDER and SUNDAE_EVAL_MODEL are required"
        if provider not in ("ollama", "gemini", "google"):
            return None, {
                "provider": provider,
                "model": model_name,
                "base_url": base_url,
                "temperature": temperature_raw,
                "independence": independence or None,
                "saas_login_performed": False,
            }, f"unsupported local evaluator provider {provider!r}; only ollama and gemini are wired"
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
            if provider == "ollama":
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
        # Gemma can truncate schema-constrained Faithfulness JSON at 256
        # tokens.  Keep this evaluator-only default explicit and overridable.
        num_predict = os.getenv("SUNDAE_EVAL_NUM_PREDICT", "512").strip()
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

        if provider in ("gemini", "google"):
            gemini_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not gemini_api_key or not gemini_api_key.strip():
                return None, {
                    "provider": provider,
                    "model": model_name,
                    "base_url": base_url,
                    "temperature": temperature,
                    "independence": independence or None,
                    "saas_login_performed": False,
                }, "GEMINI_API_KEY or GOOGLE_API_KEY is required for Gemini provider"

            from openai import OpenAI, AsyncOpenAI

            identity = {
                "provider": provider,
                "runtime": "cloud_gemini",
                "model": model_name,
                "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
                "temperature": temperature,
                "generation_kwargs": generation_kwargs,
                "async_mode": False,
                "independence": independence or None,
                "telemetry_opt_out": telemetry_opt_out,
                "saas_login_performed": False,
            }

            class SundaeGeminiEvaluator(DeepEvalBaseLLM):
                def __init__(self) -> None:
                    self.base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
                    self.temperature = temperature
                    self.api_key = gemini_api_key.strip()
                    super().__init__(model_name)

                def load_model(self) -> Any:
                    return OpenAI(base_url=self.base_url, api_key=self.api_key)

                def generate(self, prompt: Any, schema: Any | None = None) -> Any:
                    messages = [{"role": "user", "content": str(prompt)}]
                    kwargs: dict[str, Any] = {
                        "model": self.name,
                        "messages": messages,
                        "temperature": self.temperature,
                    }
                    if schema is not None:
                        kwargs["response_format"] = {"type": "json_object"}
                    resp = self.model.chat.completions.create(**kwargs)
                    content = resp.choices[0].message.content or ""
                    if schema is not None:
                        try:
                            return schema.model_validate_json(content)
                        except Exception:
                            return content
                    return content

                async def a_generate(self, prompt: Any, schema: Any | None = None) -> Any:
                    client = AsyncOpenAI(base_url=self.base_url, api_key=self.api_key)
                    messages = [{"role": "user", "content": str(prompt)}]
                    kwargs: dict[str, Any] = {
                        "model": self.name,
                        "messages": messages,
                        "temperature": self.temperature,
                    }
                    if schema is not None:
                        kwargs["response_format"] = {"type": "json_object"}
                    resp = await client.chat.completions.create(**kwargs)
                    content = resp.choices[0].message.content or ""
                    if schema is not None:
                        try:
                            return schema.model_validate_json(content)
                        except Exception:
                            return content
                    return content

                def get_model_name(self) -> str:
                    return f"{self.name} (Gemini)"

                def supports_log_probs(self) -> bool:
                    return False

                def supports_temperature(self) -> bool:
                    return True

                def supports_structured_outputs(self) -> bool:
                    return True

                def supports_json_mode(self) -> bool:
                    return True

            return SundaeGeminiEvaluator(), identity, None

        identity = {
            "provider": provider,
            "runtime": "local_ollama",
            "model": model_name,
            "base_url": base_url,
            "temperature": temperature,
            "generation_kwargs": generation_kwargs,
            "async_mode": False,
            "independence": independence or None,
            "telemetry_opt_out": telemetry_opt_out,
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
            case_ids = [case.case_id for case, _actual in pair_list]
            normalized = self._normalize_case_scores(result, selected_metrics, case_ids)
            case_scores, metric_accounting = normalized
            duration = time.perf_counter() - started
            return AdapterResult(
                adapter=self.name,
                status=AdapterStatus.AVAILABLE,
                version=availability.version,
                metrics=self._extract_scores(
                    result,
                    selected_metrics,
                    case_ids,
                    normalized=normalized,
                ),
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
                    "metric_accounting": metric_accounting,
                },
                duration_seconds=duration,
                call_count=len(test_cases) * len(selected_metrics),
                raw_output={
                    "case_scores": case_scores,
                    "metric_accounting": metric_accounting,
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
