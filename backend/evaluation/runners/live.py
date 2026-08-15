"""Read-only activation runner for the live Sundae application path.

This module is deliberately separated from the ordinary offline runner.  It
invokes ``scripts.trace_question`` exactly as a diagnostic client would, then
maps the resulting trace into the framework-neutral evaluation contract.  It
does not import the live application at evaluation-package import time and it
does not write to Supabase, Ollama, or production source files.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

from evaluation import __version__
from evaluation.core.io import dump_json
from evaluation.core.models import (
    ActualRun,
    AggregateOutcome,
    CaseResult,
    CitationRecord,
    CoverageGap,
    DocumentCapabilityMatrix,
    EvaluationArtifact,
    EvaluationCase,
    EvidenceRecord,
    LatencyBreakdown,
    OutcomeStatus,
    ProvenanceRecord,
    RankingRecord,
    RunMetadata,
    StructuralTrace,
)
from evaluation.datasets.loader import load_case_bundle
from evaluation.metrics.deterministic import build_case_result

from .runner import _aggregate_outcome, _git_metadata, _installed_versions, _performance


DEFAULT_LIVE_MANIFEST = Path(__file__).resolve().parents[1] / "datasets" / "live_smoke.json"


def _number(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _page_pair(value: Any) -> tuple[int | None, int | None]:
    if isinstance(value, (list, tuple)):
        start = value[0] if len(value) > 0 else None
        end = value[1] if len(value) > 1 else start
    else:
        start = value
        end = value
    try:
        start = int(start) if start is not None else None
    except (TypeError, ValueError):
        start = None
    try:
        end = int(end) if end is not None else start
    except (TypeError, ValueError):
        end = start
    return start, end


def _config(case: EvaluationCase) -> dict[str, Any]:
    value = case.metadata.get("live") if isinstance(case.metadata, dict) else None
    if not isinstance(value, dict):
        raise ValueError(f"case {case.case_id} has no live execution configuration")
    required = ("document_id", "bot_id", "page")
    missing = [key for key in required if value.get(key) in (None, "")]
    if missing:
        raise ValueError(f"case {case.case_id} live configuration is missing {missing}")
    return value


def _trace_json(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    match = re.search(r"```json\s*(.*?)\s*```", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"live trace {path} has no JSON payload")
    payload = json.loads(match.group(1))
    if not isinstance(payload, dict):
        raise ValueError(f"live trace {path} JSON payload is not an object")
    return payload


def _extractor(trace: dict[str, Any]) -> str:
    source = trace.get("source_page") or {}
    preflight = source.get("preflight_batch") or {}
    if preflight.get("is_scanned") or preflight.get("force_full_page_ocr"):
        return "ocr"
    ocr_status = str((source.get("ocr_extraction") or {}).get("status") or "")
    if ocr_status in {"captured", "not_captured"}:
        return "ocr-routed"
    return "native"


def _production_identity(trace: dict[str, Any]) -> dict[str, Any]:
    request = ((trace.get("llm") or {}).get("request") or {})
    body = request.get("json") if isinstance(request, dict) else {}
    body = body if isinstance(body, dict) else {}
    options = body.get("options") if isinstance(body.get("options"), dict) else {}
    try:
        from app.core.config import get_settings

        settings = get_settings()
        base_url = settings.ollama_base_url
        configured_model = settings.llm_model
    except Exception:
        base_url = None
        configured_model = None
    return {
        "provider": "ollama",
        "runtime": "local_ollama",
        "model": body.get("model") or configured_model,
        "configured_model": configured_model,
        "base_url": base_url,
        "temperature": options.get("temperature"),
        "independence_role": "production_generator",
        "saas_login_performed": False,
    }


def _evidence_records(
    trace: dict[str, Any],
) -> tuple[list[EvidenceRecord], list[RankingRecord]]:
    query_trace = trace.get("query_and_retrieval") or {}
    document = trace.get("document") or {}
    processing_detail = document.get("processing_detail")
    processing_detail = processing_detail if isinstance(processing_detail, dict) else {}
    content_hash = processing_detail.get("canonical_content_hash")
    parser = document.get("parser_name") or "sundae-canonical-page-output"
    extractor = _extractor(trace)
    selected = query_trace.get("selected_after_rerank") or []
    evidence: list[EvidenceRecord] = []
    ranking: list[RankingRecord] = []
    for index, item in enumerate(selected, start=1):
        if not isinstance(item, dict):
            continue
        page_start, page_end = _page_pair(item.get("pages"))
        score = _number(item.get("reranker_score"))
        if score is None:
            score = _number(item.get("best_hybrid_score"))
        provenance = ProvenanceRecord(
            document_id=item.get("document_id") or document.get("id"),
            document_name=item.get("document_name") or document.get("name"),
            page_start=page_start,
            page_end=page_end,
            span_start=item.get("source_start_offset"),
            span_end=item.get("source_end_offset"),
            ingestion_run_id=item.get("ingestion_run_id") or document.get("active_ingestion_run_id"),
            parser=parser,
            extractor=extractor,
            content_hash=content_hash,
            source_uri=document.get("file_path"),
        )
        evidence_id = str(item.get("parent_id") or f"live-evidence-{index}")
        evidence.append(
            EvidenceRecord(
                evidence_id=evidence_id,
                text=str(item.get("content") or ""),
                rank=index,
                score=score,
                provenance=provenance,
                canonical_slice=item.get("structural_slice_id"),
                retrieval_source=item.get("retrieval_source"),
                is_relevant=None,
            )
        )
        ranking.append(RankingRecord(evidence_id=evidence_id, rank=index, score=score))
    return evidence, ranking


def _canonical_slices(trace: dict[str, Any]) -> list[EvidenceRecord]:
    structural = trace.get("structural") or {}
    navigation = structural.get("navigation") or {}
    output: list[EvidenceRecord] = []
    for group in navigation.get("groups") or []:
        if not isinstance(group, dict):
            continue
        for item in group.get("evidence_slices") or []:
            if not isinstance(item, dict):
                continue
            page_start = item.get("page_start")
            page_end = item.get("page_end") or page_start
            output.append(
                EvidenceRecord(
                    evidence_id=str(item.get("slice_id") or f"slice-{len(output) + 1}"),
                    text=str(item.get("text") or ""),
                    rank=len(output) + 1,
                    score=None,
                    provenance=ProvenanceRecord(
                        document_id=item.get("document_id"),
                        document_name=item.get("document_name"),
                        page_start=page_start,
                        page_end=page_end,
                        span_start=item.get("start_offset"),
                        span_end=item.get("end_offset"),
                        ingestion_run_id=item.get("ingestion_run_id"),
                    ),
                    canonical_slice=str(item.get("slice_id") or ""),
                    retrieval_source="structural_navigation",
                )
            )
    return output


def _structural_trace(trace: dict[str, Any]) -> StructuralTrace | None:
    structural = trace.get("structural") or {}
    navigation = structural.get("navigation")
    if not isinstance(navigation, dict):
        return None
    groups = [item for item in navigation.get("groups") or [] if isinstance(item, dict)]
    if not groups and navigation.get("status") in {None, "not_applicable"}:
        return None
    group = groups[0] if groups else {}
    scope = group.get("scope") if isinstance(group.get("scope"), dict) else {}
    anchor = scope.get("anchor") if isinstance(scope.get("anchor"), dict) else {}
    if not anchor and isinstance(group.get("anchor"), dict):
        anchor = group["anchor"]
    pages: set[int] = set()
    evidence_ids: list[str] = []
    for parent_id in group.get("parent_ids") or []:
        if parent_id not in evidence_ids:
            evidence_ids.append(str(parent_id))
    for item in group.get("evidence_slices") or []:
        if not isinstance(item, dict):
            continue
        start, end = _page_pair([item.get("page_start"), item.get("page_end")])
        if start is not None:
            pages.update(range(start, (end or start) + 1))
    span = scope.get("span") if isinstance(scope.get("span"), dict) else {}
    return StructuralTrace(
        scope_id=scope.get("scope_id") or anchor.get("scope_id"),
        heading=anchor.get("title") or anchor.get("raw_heading"),
        kind=anchor.get("kind"),
        ordinal=anchor.get("ordinal"),
        boundary_complete=span.get("boundary_complete"),
        selected_pages=sorted(pages),
        selected_evidence_ids=evidence_ids,
        navigation_status=navigation.get("status"),
        trace={"locator_plan": structural.get("locator_plan"), "navigation": navigation},
    )


def _citations(answer: str, evidence: list[EvidenceRecord]) -> list[CitationRecord]:
    # Importing this helper is safe here: this runner is only called by an
    # explicit live command, after the production trace has already run.
    from app.services.citation_utils import extract_citations

    output: list[CitationRecord] = []
    evidence_by_rank = {item.rank: item for item in evidence if item.rank is not None}
    for number in sorted(extract_citations(answer or "")):
        item = evidence_by_rank.get(number)
        if item is None:
            output.append(
                CitationRecord(
                    citation_id=f"[{number}]",
                    source_owned=False,
                )
            )
            continue
        provenance = item.provenance
        output.append(
            CitationRecord(
                citation_id=f"[{number}]",
                evidence_ids=[item.evidence_id],
                document_id=provenance.document_id,
                document_name=provenance.document_name,
                page_start=provenance.page_start,
                page_end=provenance.page_end,
                source_owned=True,
            )
        )
    return output


def _actual_from_trace(
    case: EvaluationCase,
    trace: dict[str, Any],
    *,
    wall_seconds: float,
    trace_path: Path,
) -> ActualRun:
    query_trace = trace.get("query_and_retrieval") or {}
    finalizer = trace.get("finalizer") or {}
    wrapper = finalizer.get("production_wrapper") or {}
    llm_trace = trace.get("llm") or {}
    timings = query_trace.get("timings") or {}
    generation_seconds = _number((llm_trace.get("timing") or {}).get("generation_seconds"))
    retrieval_seconds = _number(timings.get("retrieval_seconds"))
    planning_total = _number(timings.get("total_seconds"))
    total_seconds = (
        planning_total + generation_seconds
        if planning_total is not None and generation_seconds is not None
        else _number((timings or {}).get("total_seconds"))
    )
    evidence, ranking = _evidence_records(trace)
    answer = wrapper.get("answer")
    if answer is None:
        answer = finalizer.get("finalized_answer")
    answer = str(answer or "")
    strategy = str(wrapper.get("strategy") or finalizer.get("strategy") or "unknown")
    refusal_strategies = {
        "no_evidence",
        "insufficient_evidence",
        "structure_status",
        "source_quality_degraded",
    }
    status = "refused" if strategy in refusal_strategies or not answer.strip() else "answer"
    reason = finalizer.get("rejection_reason") or query_trace.get("decision")
    reason_codes: list[str] = []
    decision = str(query_trace.get("decision") or "").strip()
    if decision:
        reason_codes.append(f"retrieval_decision:{decision}")
    structural = trace.get("structural") or {}
    navigation = structural.get("navigation") or {}
    structural_reason = str(navigation.get("reason_code") or "").strip()
    if structural_reason and structural_reason != "NOT_APPLICABLE":
        reason_codes.append(f"structural:{structural_reason}")
    rejection = str(finalizer.get("rejection_reason") or "").strip()
    if rejection:
        reason_codes.append(f"finalizer:{rejection}")
    validation = llm_trace.get("structured_validation") or {}
    if validation.get("status"):
        reason_codes.append(f"structured_validation:{validation['status']}")
    document = trace.get("document") or {}
    processing_detail = document.get("processing_detail")
    processing_detail = processing_detail if isinstance(processing_detail, dict) else {}
    extractor = _extractor(trace)
    actual_metadata = {
        "live_execution": True,
        "legacy_import": False,
        "framework_neutral_capture": True,
        "source_trace_path": str(trace_path.resolve()),
        "live_capture_wall_seconds": round(wall_seconds, 6),
        "document_status": document.get("status"),
        "document_processing_stage": document.get("processing_stage"),
        "document_processing_detail": processing_detail,
        "source_page": trace.get("source_page"),
        "database_chunks_page": trace.get("database_chunks_page")
        or trace.get("database_chunks_page_7"),
        "retrieval_capture": trace.get("retrieval_capture"),
        "llm_request": llm_trace.get("request"),
        "llm_post_responses": llm_trace.get("post_responses"),
        "llm_stream_line_count": len(llm_trace.get("stream_lines") or []),
        "raw_model_content": (
            (llm_trace.get("structured_output_before_render") or {}).get("raw_model_content")
        ),
        "live_case_config": case.metadata.get("live"),
        "production_identity": _production_identity(trace),
    }
    return ActualRun(
        run_id=f"live-{case.case_id}-{uuid.uuid4().hex[:10]}",
        status=status,
        reason=reason,
        retrieved_evidence=evidence,
        ranking=ranking,
        structural_trace=_structural_trace(trace),
        canonical_evidence_slices=_canonical_slices(trace),
        generated_answer=answer,
        citations=_citations(answer, evidence),
        ingestion_run_id=document.get("active_ingestion_run_id"),
        active_ingestion_run_id=document.get("active_ingestion_run_id"),
        parser=document.get("parser_name") or "sundae-canonical-page-output",
        extractor=extractor,
        raw_generated_answer=llm_trace.get("raw_answer_after_stream_renderer"),
        generation_strategy=strategy,
        reason_codes=reason_codes,
        query_trace={
            "trace_metadata": trace.get("trace_metadata"),
            "intent": query_trace.get("intent"),
            "effective_intent": query_trace.get("effective_intent"),
            "answer_mode": query_trace.get("answer_mode"),
            "answer_contract": query_trace.get("legacy_contract_for_compatibility"),
            "answer_spec": query_trace.get("answer_spec"),
            "standalone_query": query_trace.get("standalone_query"),
            "canonical_query": query_trace.get("canonical_query"),
            "lexical_query": query_trace.get("lexical_query"),
            "transform_reason": query_trace.get("transform_reason"),
            "used_llm_rewrite": query_trace.get("used_llm_rewrite"),
            "decision": query_trace.get("decision"),
            "retrieval_count": query_trace.get("retrieval_count"),
            "evidence_count": query_trace.get("evidence_count"),
            "selected_count": query_trace.get("selected_count"),
            "timings": timings,
            "rollout": query_trace.get("rollout"),
            "retrieval_capture": trace.get("retrieval_capture"),
            "structural": structural,
            "final_context": trace.get("final_context"),
            "finalizer": {
                "strategy": finalizer.get("strategy"),
                "legacy_strategy": finalizer.get("legacy_strategy"),
                "rejection_reason": finalizer.get("rejection_reason"),
                "production_wrapper": wrapper,
                "structured_validation": llm_trace.get("structured_validation"),
            },
        },
        latency=LatencyBreakdown(
            retrieval_seconds=retrieval_seconds,
            generation_seconds=generation_seconds,
            total_seconds=total_seconds,
        ),
        metadata=actual_metadata,
    )


async def _execute_trace(
    case: EvaluationCase,
    *,
    trace_path: Path,
) -> tuple[ActualRun, dict[str, Any]]:
    # The import is intentionally lazy: offline evaluation imports no app or
    # Supabase modules and remains isolated from the production dependency set.
    from scripts import trace_question

    live = _config(case)
    args = SimpleNamespace(
        document_id=str(live["document_id"]),
        document_name=str(live.get("document_name") or ""),
        bot_id=str(live["bot_id"]),
        page=int(live["page"]),
        query=case.query or "",
        retrieval_top_k=int(live.get("retrieval_top_k", 20)),
        rerank_top_k=int(live.get("rerank_top_k", 5)),
        rollout_mode=live.get("rollout_mode"),
        rollout_percent=live.get("rollout_percent"),
        generation_timeout=float(live.get("generation_timeout", 300.0)),
        output=str(trace_path),
    )
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    stdout = io.StringIO()
    stderr = io.StringIO()
    started = time.perf_counter()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = await trace_question._run(args)
    wall_seconds = time.perf_counter() - started
    if code != 0:
        raise RuntimeError(f"trace_question returned exit code {code}")
    trace = _trace_json(trace_path)
    trace["live_capture"] = {
        "runner_stdout": stdout.getvalue()[-20_000:],
        "runner_stderr": stderr.getvalue()[-20_000:],
        "wall_seconds": round(wall_seconds, 6),
    }
    return _actual_from_trace(case, trace, wall_seconds=wall_seconds, trace_path=trace_path), trace


def _capture_error(case: EvaluationCase, error: Exception, trace_path: Path) -> ActualRun:
    return ActualRun(
        run_id=f"live-{case.case_id}-capture-error-{uuid.uuid4().hex[:8]}",
        status="capture_error",
        reason=f"{type(error).__name__}: {error}",
        active_ingestion_run_id=None,
        parser=None,
        extractor=None,
        metadata={
            "live_execution": True,
            "legacy_import": False,
            "capture_error": True,
            "source_trace_path": str(trace_path.resolve()),
            "error_type": type(error).__name__,
            "error": str(error),
            "live_case_config": case.metadata.get("live"),
        },
    )


def _observed_dimensions(cases: Iterable[CaseResult]) -> list[CoverageGap]:
    case_list = list(cases)
    def count(predicate: Any) -> int:
        return sum(1 for item in case_list if predicate(item))

    def values(field: str) -> set[str]:
        output: set[str] = set()
        for item in case_list:
            profile = item.case.document_profile
            for value in getattr(profile, field, ()) if profile is not None else ():
                output.add(value.value if hasattr(value, "value") else str(value))
        return output

    dimensions: list[tuple[str, int, str]] = [
        ("language.thai", len([item for item in case_list if "th" in values_for(item, "language")]), "Thai live cases"),
        ("language.english", len([item for item in case_list if "en" in values_for(item, "language")]), "English live cases"),
        ("query.fact", count(lambda item: str(item.case.operation or "").upper() in {"FACT_QA", "DIRECT_QA"}), "fact/direct questions"),
        ("query.negative_or_abstention", count(lambda item: item.case.expected_behavior.expected_abstention is True), "negative or unanswerable expectation"),
        ("query.comparison", count(lambda item: "comparison" in str(item.case.operation or "").lower()), "comparison operations"),
        ("query.structural", count(lambda item: "structur" in str(item.case.operation or "").lower() or item.actual_run is not None and item.actual_run.structural_trace is not None), "structural navigation traces"),
        ("text_source.scanned_or_mixed", count(lambda item: bool(values_for(item, "text_source") & {"scanned", "mixed_native_scanned"})), "scanned or mixed-source cases"),
        ("content.tables_or_forms", count(lambda item: bool(values_for(item, "content") & {"tables", "key_value_forms", "formulas"})), "table/form/formula cases"),
        ("multi_document_retrieval", count(lambda item: len(item.case.document_ids) > 1), "cases declaring multiple documents"),
        ("ordinary_semantic", count(lambda item: "semantic" in str(item.case.operation or "").lower() or "ordinary" in str(item.case.operation or "").lower()), "ordinary semantic operations"),
    ]
    output: list[CoverageGap] = []
    for dimension, observed, notes in dimensions:
        output.append(
            CoverageGap(
                dimension=dimension,
                status="covered" if observed else "missing",
                observed_case_count=observed,
                notes=notes,
            )
        )
    return output


def values_for(item: CaseResult, field: str) -> set[str]:
    profile = item.case.document_profile
    if profile is None:
        return set()
    return {
        value.value if hasattr(value, "value") else str(value)
        for value in getattr(profile, field, ())
    }


def _aggregate_metrics(cases: list[CaseResult]) -> dict[str, float | int | str | None]:
    total = len(cases)
    return {
        "total_cases": total,
        "pass_rate": round(sum(item.outcome.status is OutcomeStatus.PASS for item in cases) / total, 6) if total else None,
        "case_pass_count": sum(item.outcome.status is OutcomeStatus.PASS for item in cases),
        "case_fail_count": sum(item.outcome.status is OutcomeStatus.FAIL for item in cases),
        "case_degraded_count": sum(item.outcome.status is OutcomeStatus.DEGRADED for item in cases),
        "case_skipped_count": sum(item.outcome.status is OutcomeStatus.SKIPPED for item in cases),
        "capture_error_count": sum(bool(item.actual_run and item.actual_run.metadata.get("capture_error")) for item in cases),
        "fresh_live_case_count": total,
        "baseline_is_imported": False,
    }


def run_live_evaluation(
    *,
    manifest_path: str | Path = DEFAULT_LIVE_MANIFEST,
    output: str | Path | None = None,
    trace_directory: str | Path | None = None,
) -> EvaluationArtifact:
    """Execute the selected cases through the live app path and serialize them."""

    manifest = Path(manifest_path)
    bundles = load_case_bundle(manifest)
    if not bundles:
        raise ValueError(f"live manifest {manifest} contains no cases")
    now = datetime.now(timezone.utc)
    run_id = f"live-eval-{now.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    if output is None:
        output_path = Path(__file__).resolve().parents[1] / "baselines" / f"live-framework-baseline-{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    else:
        output_path = Path(output)
    trace_dir = Path(trace_directory) if trace_directory else output_path.parent / "live-traces" / run_id
    cases: list[CaseResult] = []
    trace_paths: list[str] = []
    capture_errors: list[dict[str, Any]] = []
    production_identities: list[dict[str, Any]] = []
    for index, bundle in enumerate(bundles, start=1):
        case = bundle.case
        trace_path = trace_dir / f"{case.case_id}.md"
        print(f"LIVE_CASE={index}/{len(bundles)} case_id={case.case_id}")
        try:
            actual, trace = asyncio.run(_execute_trace(case, trace_path=trace_path))
            identity = actual.metadata.get("production_identity")
            if isinstance(identity, dict):
                production_identities.append(identity)
            trace_paths.append(str(trace_path.resolve()))
        except Exception as exc:
            actual = _capture_error(case, exc, trace_path)
            capture_errors.append({"case_id": case.case_id, "error": str(exc), "type": type(exc).__name__})
        cases.append(build_case_result(case, actual))

    commit, worktree = _git_metadata()
    production_identity = production_identities[0] if production_identities else {}
    if production_identity:
        production_identity = dict(production_identity)
        production_identity["observed_case_count"] = len(production_identities)
        production_identity["models_observed"] = sorted({item.get("model") for item in production_identities if item.get("model")})
    dependency_versions = _installed_versions()
    dependency_versions["deepeval"] = "4.1.3 (isolated profile; not imported for live capture)"
    artifact = EvaluationArtifact(
        run=RunMetadata(
            run_id=run_id,
            started_at_utc=now.isoformat(),
            git_commit=commit,
            worktree_status=worktree,
            runner_version=__version__,
            profile="live",
            evaluator_dependencies=dependency_versions,
            evaluator_models={
                "production_generator": production_identity.get("model"),
                "deepeval": None,
            },
            production_identity=production_identity,
            evaluator_identity={},
            metadata={
                "read_only": True,
                "production_rag_execution": True,
                "fresh_live_execution": True,
                "framework_neutral_capture": True,
                "legacy_import": False,
                "external_evaluation_executed": False,
                "case_manifest": str(manifest.resolve()),
                "trace_directory": str(trace_dir.resolve()),
                "capture_errors": capture_errors,
                "selection_method": "small heterogeneous corpus from current local ready-document environment",
                "organization_structure_case_count": sum("ORG" in item.case.case_id for item in cases),
                "artifact_path": str(output_path.resolve()),
            },
        ),
        source_artifacts=[str(manifest.resolve()), *trace_paths],
        cases=cases,
        external_evaluations=[],
        aggregate_metrics=_aggregate_metrics(cases),
        outcome=_aggregate_outcome(cases),
        performance=_performance(cases),
        coverage_gaps=_observed_dimensions(cases),
    )
    dump_json(artifact, output_path)
    print(f"LIVE_ARTIFACT={output_path.resolve()}")
    return artifact


__all__ = ["DEFAULT_LIVE_MANIFEST", "run_live_evaluation"]
