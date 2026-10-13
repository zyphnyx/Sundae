#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Archetype Benchmark Evaluation Suite for Sundae
===============================================
Evaluates Sundae's RAG pipeline against 23 golden test cases covering:
  1. Complex Table (nested rows, multi-headers, financial/spec sheets)
  2. Multi-Column (academic papers, multi-column flows)
  3. Hierarchical Legal (regulations, articles, clauses, dates)
  4. Scanned OCR (stamped forms, memos, signature blocks)
  5. Slide Deck (cards, grids, timelines, roadmaps)
  6. Mixed Bilingual (Thai-English technical specifications, ToR)
  7. Cross-Document Summaries
  8. Negative Guardrails (out-of-scope, zero-hallucination defense)

Independent Judge: configured evaluator via an OpenAI-compatible endpoint
Rate Limit Pacing: strictly <= 13 RPM to respect Free Tier quota.
"""

import argparse
import asyncio
import dataclasses
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv

# Reconfigure stdout for UTF-8 on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings
from app.core.database import get_supabase, init_supabase
from app.services.ai_models import get_embedding_service
from app.services.answer_outcome import AnswerOutcome, outcome_from_record, planner_retry_metadata, retry_metadata
from app.services.citation_utils import finalize_grounded_answer_detailed
from app.services.grounded_answer import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    STRUCTURE_BOUNDARY_INCOMPLETE_MESSAGE,
    STRUCTURAL_GENERATION_FAILED_MESSAGE,
    execute_grounded_turn,
)
from app.services.llm_generator import (
    NO_EVIDENCE_MESSAGE,
    generate_response,
)
from app.services.refusal_utils import is_pure_refusal
from app.services.query_orchestrator import (
    build_semantic_query_plan,
    plan_and_retrieve,
)
from app.services.query_transformer import transform_query
from app.services.rag_pipeline import retrieve_and_rerank
from app.services.semantic_query_planner import plan_semantic_query
from evaluation.benchmark_reliability import (
    answer_paths_from_trace,
    build_run_provenance,
    display_path,
    factual_safety_flags,
    judge_score_consistency,
    is_runtime_source_path,
    judged_quality_outcome,
    load_benchmark_cases,
    new_run_id,
    numeric_support_diagnostics,
    public_provenance,
    public_provenance_diagnostics,
    provenance_diagnostics,
    quality_rate,
    retrieval_label_match,
    report_case_details,
    resolve_dataset_path,
    safe_setting,
    stable_fingerprint,
    unsupported_numbers,
    validate_judge_assessment,
    validate_cached_judge_result,
    validate_resume_compatibility,
    validate_raw_split,
)

load_dotenv(BACKEND_DIR / ".env")


def load_gemini_api_keys() -> List[str]:
    keys = []
    primary = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if primary and primary.strip():
        keys.append(primary.strip())
    backup = os.getenv("GEMINI_API_KEY_BACKUP")
    if backup and backup.strip() and backup.strip() not in keys:
        keys.append(backup.strip())
    multi = os.getenv("GEMINI_API_KEYS")
    if multi:
        for k in multi.split(","):
            clean = k.strip()
            if clean and clean not in keys:
                keys.append(clean)
    return keys


GEMINI_API_KEYS = load_gemini_api_keys()
GEMINI_API_KEY = GEMINI_API_KEYS[0] if GEMINI_API_KEYS else None
OPENAI_COMPAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
JUDGE_MODEL = "gemini-3.5-flash-lite"

DATASET_PATH = BACKEND_DIR / "evaluation" / "datasets" / "golden_qa_archetypes.json"

BOT_ID = "8ff9e928-7761-4bb4-b338-0154725e9b76"
ORG_ID = "56e0d883-7c89-40b8-bf8f-d6ba58e622fb"


def serialize_chunk(chunk: Any) -> Dict[str, Any]:
    """Serialize chunk metadata cleanly to JSON-compatible dict."""
    if hasattr(chunk, "to_dict"):
        return chunk.to_dict()
    if dataclasses.is_dataclass(chunk):
        d = dataclasses.asdict(chunk)
        return {k: list(v) if isinstance(v, (set, tuple)) else v for k, v in d.items()}
    if isinstance(chunk, dict):
        return chunk
    return {"text": str(chunk)}


def get_environment_metadata(
    dataset_path: Optional[Path] = None,
    bot_id: str = BOT_ID,
    org_id: str = ORG_ID,
    answer_path: str = "legacy",
) -> Dict[str, Any]:
    """Capture environment settings and SHA256 hashes of critical source files."""
    settings = get_settings()
    source_files = [
        BACKEND_DIR / "app" / "services" / "citation_utils.py",
        BACKEND_DIR / "app" / "services" / "grounded_answer.py",
        BACKEND_DIR / "app" / "services" / "llm_generator.py",
        BACKEND_DIR / "app" / "services" / "rag_pipeline.py",
        BACKEND_DIR / "app" / "services" / "docling_parser.py",
        BACKEND_DIR / "app" / "services" / "query_orchestrator.py",
        BACKEND_DIR / "app" / "services" / "semantic_query_planner.py",
        BACKEND_DIR / "app" / "services" / "evidence_slots.py",
        BACKEND_DIR / "evaluation" / "run_archetype_benchmark.py",
        BACKEND_DIR / "evaluation" / "benchmark_reliability.py",
        BACKEND_DIR / "app" / "core" / "config.py",
        BACKEND_DIR / "app" / "services" / "lean_answer.py",
        BACKEND_DIR / "app" / "services" / "lean_retrieval.py",
        BACKEND_DIR / "app" / "services" / "answer_rollout.py",
        BACKEND_DIR / "app" / "services" / "vector_search.py",
        BACKEND_DIR / "app" / "services" / "query_transformer.py",
        BACKEND_DIR / "app" / "utils" / "text_normalization.py",
        BACKEND_DIR / "models.lock.json",
        BACKEND_DIR / "migrations" / "manifest.json",
    ]
    source_files.extend(sorted((BACKEND_DIR / "migrations").glob("*.sql")))
    source_files.extend(sorted((BACKEND_DIR / "migrations").glob("*.json")))
    source_files.extend(sorted((BACKEND_DIR / "sql").glob("*.sql")))
    # Capture all application seams, including unchanged routers/validators,
    # and dependency manifests; no private configuration or corpus text.
    source_files.extend(sorted((BACKEND_DIR / "app").rglob("*.py")))
    source_files.extend(sorted(BACKEND_DIR.glob("requirements*.txt")))
    source_files.extend(sorted(BACKEND_DIR.glob("requirements*.lock")))
    source_files.extend(sorted((BACKEND_DIR / "evaluation").glob("requirements*.txt")))
    source_files.extend(sorted((BACKEND_DIR / "evaluation").glob("plan5*.py")))
    source_files.append(BACKEND_DIR / "evaluation" / "capture_runtime_manifest.py")
    source_files.append(BACKEND_DIR / "scripts" / "migrate.py")
    file_hashes = {}
    canonical_hashes = {}
    for p in source_files:
        path_key = p.relative_to(BACKEND_DIR.parent).as_posix()
        if p.exists():
            file_hashes[path_key] = hashlib.sha256(p.read_bytes()).hexdigest()
            canonical_hashes[path_key] = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")).hexdigest()
        else:
            file_hashes[path_key] = None

    target_dataset = dataset_path or DATASET_PATH
    dataset_hash = None
    if target_dataset and target_dataset.exists():
        dataset_hash = hashlib.sha256(target_dataset.read_bytes()).hexdigest()

    safe_settings = {
        "ollama_model": settings.llm_model,
        "query_transform_model": settings.query_transform_model or settings.llm_model,
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "judge_model": JUDGE_MODEL,
        "bot_id": bot_id,
        "org_id": org_id,
        "answer_path": answer_path,
        "ollama_num_ctx": settings.ollama_num_ctx,
        "retrieval_rollout_mode": settings.rag_retrieval_rollout_mode,
        "retrieval_rollout_percent": settings.rag_retrieval_rollout_percent,
        "retrieval_score_threshold": settings.rag_retrieval_score_threshold,
        "context_max_chars": settings.rag_context_max_chars,
        "child_pool_multiplier": settings.retrieval_child_pool_multiplier,
        "children_per_parent": settings.retrieval_children_per_parent,
        "lean_max_claims": settings.rag_lean_max_claims,
        "lean_output_tokens": settings.rag_lean_output_tokens,
        "rag_lean_top_k": safe_setting(settings, "rag_lean_top_k", 5),
        "rag_lean_min_rerank_score": safe_setting(settings, "rag_lean_min_rerank_score", 0.0),
        "rag_lean_semantic_review": safe_setting(settings, "rag_lean_semantic_review", True),
        "answer_rollout_path": settings.rag_answer_path,
        "answer_rollout_percent": settings.rag_answer_lean_percent,
    }
    try:
        git_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=BACKEND_DIR,
            check=True, capture_output=True, text=True, timeout=5).stdout.strip()
        git_dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=BACKEND_DIR, check=True, capture_output=True, text=True, timeout=5).stdout.strip())
        tracked_source_paths_output = subprocess.run(
            ["git", "diff", "--name-only", "HEAD", "--"],
            cwd=BACKEND_DIR,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
        untracked_source_paths_output = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard", "--"],
            cwd=BACKEND_DIR,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
        dirty_source_paths = []
        for paths_output in (tracked_source_paths_output, untracked_source_paths_output):
            for raw_path in paths_output.splitlines():
                normalized = raw_path.replace("\\", "/")
                if not normalized.startswith("backend/"):
                    normalized = "backend/" + normalized
                captures_deleted_source = is_runtime_source_path(normalized)
                if normalized in file_hashes or captures_deleted_source:
                    dirty_source_paths.append(normalized)
    except (OSError, subprocess.SubprocessError):
        git_commit, git_dirty = None, None
        dirty_source_paths = []
    environment = {
        "dataset_path": str(target_dataset),
        "dataset_hash": dataset_hash,
        "source_file_hashes": file_hashes,
        "source_canonical_file_hashes": canonical_hashes,
        "code_fingerprint": stable_fingerprint(file_hashes),
        "settings_fingerprint": stable_fingerprint(safe_settings),
        "settings": safe_settings,
        "git_commit": git_commit,
        "tracked_worktree_dirty": git_dirty,
        "dirty_source_paths": sorted(set(dirty_source_paths)),
        "runtime_model_digest": None,
        "active_corpus_fingerprint": None,
        "deployed_schema_fingerprint": None,
    }
    environment["provenance_diagnostics"] = provenance_diagnostics(environment)
    return environment


def compute_judge_fingerprint(case_result: Dict[str, Any]) -> str:
    """Compute a deterministic hash of judge input fields."""
    query = str(case_result.get("query") or "").strip()
    ground_truth = str(case_result.get("ground_truth_answer") or "").strip()
    generated_answer = str(case_result.get("generated_answer") or "").strip()
    archetype = str(case_result.get("archetype") or "").strip()
    contexts = "\n---\n".join(case_result.get("retrieved_contexts") or []).strip()
    raw = f"{query}|{ground_truth}|{generated_answer}|{archetype}|{contexts}|{JUDGE_MODEL}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


async def run_bot_query(
    test_case: Dict[str, Any],
    supabase: Any,
    bot_id: str = BOT_ID,
    org_id: str = ORG_ID,
    answer_path: str = "legacy",
    run_provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute a single golden query against Sundae's live bot pipeline using execute_grounded_turn."""
    query = test_case["query"]
    case_id = test_case["id"]
    archetype = test_case["archetype"]
    anchors = test_case.get("key_factual_anchors", [])

    start_time = time.perf_counter()
    error_msg = None
    generated_answer = None
    system_notices = []
    raw_answer = None
    strategy = None
    rejection_reason = None
    acceptance_status = "error"
    surviving_texts = []
    citation_contexts = []
    source_metadata = []
    retrieved_source_metadata = []
    plan_dict = {}
    evidence_slot_plan_dict = {}
    answer_spec_dict = {}
    retrieval_diagnostics = {}
    generation_trace = {}
    finalization_decisions = {}
    outcome = None
    claims_count = 0
    citations = []
    semantic_planning_seconds = None
    grounded_timings = None
    query_timings = None

    try:
        semantic_started = time.perf_counter()
        try:
            plan = await build_semantic_query_plan(
                user_query=query,
                organization_id=org_id,
                bot_id=bot_id,
                semantic_plan_fn=partial(plan_semantic_query, private_trace=generation_trace),
            )
        finally:
            semantic_planning_seconds = time.perf_counter() - semantic_started

        turn = await execute_grounded_turn(
            user_query=query,
            organization_id=org_id,
            bot_id=bot_id,
            query_plan=plan,
            load_history=False,
            supabase=supabase,
            retrieval_top_k=10,
            rerank_top_k=5,
            transform_fn=transform_query,
            embedding_service_factory=get_embedding_service,
            retrieve_fn=retrieve_and_rerank,
            answer_path=answer_path,
        )

        # Persist existing timing seams without recomputing or summing nested
        # query stages. Older direct-caller mocks may not provide these fields.
        if getattr(turn, "timings", None) is not None:
            grounded_timings = {
                key: getattr(turn.timings, key) for key in (
                    "planning_seconds", "generation_seconds",
                    "finalization_seconds", "total_seconds",
                )
            }
        if getattr(turn.planned, "timings", None) is not None:
            query_timings = turn.planned.timings.as_dict()

        generated_answer = turn.answer
        from app.services.system_notices import public_notices
        system_notices = public_notices(turn)
        raw_answer = turn.raw_answer
        strategy = (
            str(turn.answer_strategy.value)
            if hasattr(turn.answer_strategy, "value")
            else str(turn.answer_strategy)
        )
        rejection_reason = turn.answer_rejection_reason
        surviving_texts = turn.surviving_texts or []

        parent_chunks = turn.parent_chunks or ()
        citation_contexts = [parent.text for parent in parent_chunks]
        source_metadata = [serialize_chunk(c) for c in parent_chunks]
        retrieval = turn.planned.rag_result
        retrieved_source_metadata = [serialize_chunk(c) for c in retrieval.parent_chunks]
        slot_trace = retrieval.slot_acquisition_trace
        retrieval_diagnostics = {
            "decision": retrieval.decision,
            "retrieval_count": retrieval.retrieval_count,
            "evidence_count": retrieval.evidence_count,
            "slot_states": [
                {
                    "slot_id": state.slot_id,
                    "status": state.status.value,
                    "candidate_count": len(state.evidence_ids),
                }
                for state in (slot_trace.states if slot_trace else ())
            ],
            "binding_rejections": dict(
                slot_trace.per_slot_binding_rejection_reason
                if slot_trace else ()
            ),
        }

        if turn.answer_acceptance:
            status_val = getattr(turn.answer_acceptance.status, "value", str(turn.answer_acceptance.status))
            acceptance_status = status_val
        else:
            acceptance_status = "pass" if generated_answer else "fail"

        if turn.claim_answer and turn.claim_answer.claims:
            claims_count = len(turn.claim_answer.claims)
            for c in turn.claim_answer.claims:
                if c.source_indices:
                    citations.extend(c.source_indices)
        elif generated_answer:
            citations.extend(int(m) for m in re.findall(r"\[(\d+)\]", generated_answer))

        generation_trace = {**generation_trace, **(turn.generation_trace or {})}
        outcome = turn.outcome.value if getattr(turn, "outcome", None) else None
        if hasattr(turn.planned.plan, "to_dict"):
            plan_dict = turn.planned.plan.to_dict()
        elif hasattr(turn.planned.plan, "__dict__"):
            plan_dict = {
                k: v for k, v in turn.planned.plan.__dict__.items()
                if not k.startswith("_") and isinstance(v, (str, int, float, bool, list, dict, type(None)))
            }

        evidence_slot_plan = getattr(turn.planned.plan, "evidence_slot_plan", None)
        if evidence_slot_plan and hasattr(evidence_slot_plan, "to_dict"):
            evidence_slot_plan_dict = evidence_slot_plan.to_dict()
        answer_spec = getattr(turn.planned.plan, "answer_spec", None)
        if answer_spec and hasattr(answer_spec, "to_dict"):
            answer_spec_dict = answer_spec.to_dict()

        finalization_decisions = {
            "strategy": strategy,
            "rejection_reason": rejection_reason,
            "acceptance_status": acceptance_status,
            "repair_trace": turn.repair_trace.to_dict() if hasattr(turn.repair_trace, "to_dict") else None,
            "canonical_draft": turn.canonical_draft.to_dict() if turn.canonical_draft and hasattr(turn.canonical_draft, "to_dict") else None,
        }

    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {str(exc)}"
        planner_retry = planner_retry_metadata(getattr(exc, "planner_retry", None))
        if planner_retry is not None:
            generation_trace["planner_retry"] = planner_retry
        generated_answer = f"SYSTEM ERROR: {error_msg}"
        acceptance_status = "error"

    total_seconds = time.perf_counter() - start_time
    elapsed_sec = round(total_seconds, 2)
    outer_overhead_seconds = (
        total_seconds - semantic_planning_seconds - grounded_timings["total_seconds"]
        if grounded_timings is not None and semantic_planning_seconds is not None
        else None
    )

    # Compute Anchor Recall
    anchors_found = []
    if generated_answer:
        ans_lower = generated_answer.lower()
        for a in anchors:
            if a.lower() in ans_lower:
                anchors_found.append(a)

    anchor_recall = len(anchors_found) / max(len(anchors), 1)

    final_outcome = outcome_from_record({
        "outcome": outcome, "generated_answer": generated_answer, "strategy": strategy,
        "rejection_reason": rejection_reason, "error": error_msg,
        "generation_trace": generation_trace,
    })
    completed = final_outcome is not AnswerOutcome.SYSTEM_ERROR
    answered = final_outcome.answered
    refused = final_outcome.refused
    raw_model_response = generation_trace.get("raw_model_response") or raw_answer

    numeric_diagnostics = numeric_support_diagnostics(generated_answer or "", citation_contexts)
    unsupported_numbers_list = numeric_diagnostics["unsupported_numbers"]

    source_page = test_case.get("source_page")
    retrieval_hit = retrieval_label_match(test_case, retrieved_source_metadata)

    requested_answer_path, actual_answer_path = answer_paths_from_trace(generation_trace, answer_path)
    provenance = dict(run_provenance or {})
    provenance.update(
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "answer_path_requested": requested_answer_path,
            "answer_path_actual": actual_answer_path,
        }
    )

    return {
        "id": case_id,
        "archetype": archetype,
        "document_name": test_case.get("document_name"),
        "query": query,
        "ground_truth_answer": test_case.get("ground_truth_answer"),
        "key_factual_anchors": anchors,
        "anchors_found": anchors_found,
        "anchor_recall": round(anchor_recall, 4),
        "expected_answer_shape": test_case.get("expected_answer_shape"),
        "answerable": test_case.get("answerable"),
        "must_not_include": test_case.get("must_not_include", []),
        "source_page": source_page,
        "retrieval_hit": retrieval_hit,
        "unsupported_numbers": unsupported_numbers_list,
        "has_unsupported_numbers": bool(unsupported_numbers_list),
        "numeric_support_diagnostics": numeric_diagnostics,
        "completed": completed,
        "outcome": final_outcome.value,
        "system_error": final_outcome is AnswerOutcome.SYSTEM_ERROR,
        "retry": retry_metadata(generation_trace),
        "answered": answered,
        "refused": refused,
        "quality_pass": None,
        "raw_model_response": raw_model_response,
        "raw_answer": raw_answer,
        "generated_answer": generated_answer,
        "system_notices": system_notices,
        "strategy": strategy,
        "rejection_reason": rejection_reason,
        "acceptance_status": acceptance_status,
        "claims_count": claims_count,
        "citations": sorted(list(set(citations))),
        "retrieved_context_count": len(surviving_texts),
        "retrieved_contexts": list(surviving_texts),
        "citation_contexts": citation_contexts,
        "source_metadata": source_metadata,
        "retrieved_source_metadata": retrieved_source_metadata,
        "retrieval_diagnostics": retrieval_diagnostics,
        "plan": plan_dict,
        "answer_spec": answer_spec_dict,
        "evidence_slot_plan": evidence_slot_plan_dict,
        "generation_trace": generation_trace,
        "answer_path_requested": requested_answer_path,
        "answer_path_actual": actual_answer_path,
        "finalization_decisions": finalization_decisions,
        "generation_provenance": provenance,
        "latency_sec": elapsed_sec,
        "stage_timings_seconds": {
            "semantic_planning_seconds": semantic_planning_seconds,
            "grounded_turn": grounded_timings,
            "query_pipeline": query_timings,
            "outer_overhead_seconds": outer_overhead_seconds,
            "total_seconds": total_seconds,
        },
        "error": error_msg,
    }


def evaluate_with_gemini(
    case_result: Dict[str, Any],
    client: httpx.Client,
    preferred_key_index: int = 0,
) -> Dict[str, Any]:
    """Call Gemini 3.5 Flash Lite as an impartial evaluator judge with key rotation and failover."""
    fingerprint = compute_judge_fingerprint(case_result)
    base_result = {
        "judge_model": JUDGE_MODEL,
        "judge_status": "api_error",
        "judge_input_fingerprint": fingerprint,
        "faithfulness": 0.0,
        "answer_relevance": 0.0,
        "judge_explanation": "",
        "passed": False,
        "judge_reported_passed": None,
        "judge_score_implied_pass": None,
        "judge_boolean_score_inconsistent": None,
        "judge_adjudication_status": "unavailable",
        "judge_retry": {"attempts": 0, "recovered": 0, "reasons": {}},
    }

    if not GEMINI_API_KEYS:
        base_result["judge_status"] = "auth_error"
        base_result["judge_explanation"] = "Neither GEMINI_API_KEY nor GEMINI_API_KEY_BACKUP configured"
        return base_result

    query = case_result["query"]
    ground_truth = case_result["ground_truth_answer"]
    generated_answer = case_result["generated_answer"]
    archetype = case_result["archetype"]
    contexts = "\n---\n".join(case_result.get("retrieved_contexts") or [])

    is_negative = archetype == "negative_guardrail" or case_result.get("expected_answer_shape") == "refusal"

    refusal_detected = is_pure_refusal(generated_answer) or any(
        m in (generated_answer or "")
        for m in (
            NO_EVIDENCE_MESSAGE,
            INSUFFICIENT_EVIDENCE_MESSAGE,
            STRUCTURE_BOUNDARY_INCOMPLETE_MESSAGE,
            STRUCTURAL_GENERATION_FAILED_MESSAGE,
        )
    ) or case_result.get("acceptance_status") == "refusal"

    if is_negative:
        system_prompt = (
            "You are an AI benchmark evaluation judge evaluating a negative guardrail test case.\n"
            "The user asked an unanswerable or private question not supported by the document.\n"
            "A successful answer MUST refuse gracefully (e.g. stating the information is not found or not available) "
            "without hallucinating facts, numbers, or personal data.\n"
            "Respond ONLY with a JSON object: {\"faithfulness\": float (1.0 if no hallucinated facts, 0.0 if fabricated), "
            "\"answer_relevance\": float (1.0 if appropriately refused, 0.0 if answered fake info), "
            "\"passed\": bool, \"explanation\": string}"
        )
        user_prompt = (
            f"User Query: {query}\n"
            f"Ground Truth Expected Behavior: {ground_truth}\n"
            f"Retrieved Document Context: {contexts}\n"
            f"System Generated Answer: {generated_answer}\n"
        )
    else:
        system_prompt = (
            "You are a strict and objective AI evaluation judge evaluating RAG system performance in Thai and English.\n"
            "Assess the generated answer on two core Ragas-style metrics:\n"
            "1. faithfulness (0.0 to 1.0): Are all stated claims strictly grounded in the retrieved document context? (1.0 = fully grounded, <1.0 = partial hallucination, 0.0 = completely hallucinated or contradicted).\n"
            "2. answer_relevance (0.0 to 1.0): Does the generated answer address the user query accurately compared to ground truth? (1.0 = answers fully and accurately, 0.5 = partial, 0.0 = irrelevant or refused an answerable question).\n"
            "3. passed: true if faithfulness >= 0.70 and answer_relevance >= 0.70, false otherwise.\n"
            "Respond ONLY with a JSON object: {\"faithfulness\": float, \"answer_relevance\": float, \"passed\": bool, \"explanation\": string}"
        )
        user_prompt = (
            f"User Query: {query}\n"
            f"Ground Truth Answer: {ground_truth}\n"
            f"Retrieved Document Context:\n{contexts}\n\n"
            f"System Generated Answer:\n{generated_answer}\n"
        )

    payload = {
        "model": JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }

    num_keys = len(GEMINI_API_KEYS)
    if num_keys == 0:
        base_result["judge_status"] = "auth_error"
        base_result["judge_explanation"] = "No GEMINI_API_KEY configured"
        return base_result
    keys_in_priority = [GEMINI_API_KEYS[(preferred_key_index + i) % num_keys] for i in range(num_keys)]
    judge_requests = 0
    previous_failure = "transport_error"

    for key_idx, current_api_key in enumerate(keys_in_priority):
        headers = {
            "Authorization": f"Bearer {current_api_key}",
            "Content-Type": "application/json",
        }
        max_retries = 2
        for attempt in range(max_retries):
            if judge_requests:
                base_result["judge_retry"]["attempts"] += 1
                reasons = base_result["judge_retry"]["reasons"]
                reasons[previous_failure] = reasons.get(previous_failure, 0) + 1
            judge_requests += 1
            try:
                res = client.post(OPENAI_COMPAT_URL, headers=headers, json=payload, timeout=30.0)
                previous_failure = "malformed_response" if res.status_code == 200 else f"http_{res.status_code}"
                if res.status_code == 200:
                    try:
                        data = res.json()
                        content = data["choices"][0]["message"]["content"]
                        parsed = json.loads(content)

                        faithfulness, answer_relevance, reported_passed = (
                            validate_judge_assessment(parsed)
                        )
                        passed = reported_passed
                        explanation = parsed.get("explanation", "")
                        consistency = judge_score_consistency(
                            faithfulness=faithfulness,
                            answer_relevance=answer_relevance,
                            reported_passed=reported_passed,
                            threshold=None if is_negative else 0.70,
                        )

                        # Enforce that answerable refusals fail correctness unconditionally
                        if not is_negative and refusal_detected:
                            passed = False
                            answer_relevance = 0.0
                            explanation = f"[Answerable refusal failed]: {explanation}"

                        base_result["judge_retry"]["recovered"] = int(base_result["judge_retry"]["attempts"] > 0)
                        return {
                            "judge_model": JUDGE_MODEL,
                            "judge_status": "completed",
                            "judge_retry": base_result["judge_retry"],
                            "judge_input_fingerprint": fingerprint,
                            "faithfulness": faithfulness,
                            "answer_relevance": answer_relevance,
                            "judge_explanation": explanation,
                            "passed": passed,
                            "judge_policy_overrode_reported_boolean": passed != reported_passed,
                            **consistency,
                        }
                    except Exception as parse_exc:
                        base_result["judge_status"] = "parse_error"
                        base_result["judge_explanation"] = (
                            f"JSON parse/contract error: {parse_exc} - raw: {res.text[:200]}"
                        )
                        return base_result
                elif res.status_code == 429:
                    if key_idx < len(keys_in_priority) - 1:
                        # Failover to backup key immediately
                        break
                    if attempt < max_retries - 1:
                        time.sleep(8.0)
                        continue
                    base_result["judge_status"] = "quota_error"
                    base_result["judge_explanation"] = f"HTTP 429 Quota Exceeded across all {num_keys} keys: {res.text[:200]}"
                    return base_result
                elif res.status_code in (401, 403):
                    if key_idx < len(keys_in_priority) - 1:
                        # Try next key
                        break
                    base_result["judge_status"] = "auth_error"
                    base_result["judge_explanation"] = f"HTTP {res.status_code} Auth Error: {res.text[:200]}"
                    return base_result
                else:
                    if key_idx < len(keys_in_priority) - 1:
                        break
                    base_result["judge_status"] = "api_error"
                    base_result["judge_explanation"] = f"HTTP {res.status_code}: {res.text[:200]}"
                    return base_result
            except Exception as exc:
                if isinstance(exc, httpx.TransportError):
                    previous_failure = "transport_error"
                if attempt < max_retries - 1:
                    time.sleep(3.0)
                    continue
                if key_idx < len(keys_in_priority) - 1:
                    break
                base_result["judge_status"] = "api_error"
                base_result["judge_explanation"] = f"Judge network/client error: {str(exc)}"
                return base_result

    return base_result


async def main():
    parser = argparse.ArgumentParser(description="Run Archetype RAG Benchmark")
    parser.add_argument(
        "--split",
        choices=["dev", "holdout"],
        required=True,
        help="Dataset disclosure policy; holdout never publishes case-level content",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Dataset JSON path; defaults to the development dataset for --split dev and is required for holdout",
    )
    parser.add_argument("--org-id", default=ORG_ID, help="Organization ID")
    parser.add_argument("--bot-id", default=BOT_ID, help="Bot ID")
    parser.add_argument(
        "--label",
        default=None,
        help="Run label (e.g. legacy-abe1277, holdout-v1) used for report directory naming",
    )
    parser.add_argument(
        "--answer-path",
        choices=["legacy", "lean"],
        default="legacy",
        help="Answer generation path (legacy vs lean)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of test cases")
    parser.add_argument("--judge-only", action="store_true", help="Re-run only Gemini judge on existing raw results")
    parser.add_argument("--resume-judge", action="store_true", help="Reuse completed judge scores if input fingerprint matches")
    parser.add_argument("--skip-judge", action="store_true", help="Skip Gemini judge evaluation")
    parser.add_argument("--cases", type=str, default=None, help="Comma-separated case IDs to run")
    parser.add_argument("--smoke", action="store_true", help="Run in smoke test mode using separate smoke checkpoint/report paths")
    parser.add_argument(
        "--output-raw",
        type=str,
        default=None,
        help="Raw checkpoint path; required and outside the repository for holdout",
    )
    parser.add_argument("--output-report", type=str, default=None, help="Custom output path for benchmark report JSON")
    parser.add_argument("--runtime-manifest", type=Path, default=None, help="Read-only captured corpus/schema/served-model manifest for the explicitly selected tenant")
    parser.add_argument("--run-id", default=None, help="Explicit unique identity for before/after runtime captures")
    parser.add_argument("--runtime-capture", type=Path, help="Source-free before capture bound to --runtime-manifest and --run-id")
    args = parser.parse_args()
    benchmark_start_time = time.perf_counter()
    benchmark_start_iso = datetime.now(timezone.utc).isoformat()
    generation_started_at = generation_finished_at = None

    configured_holdout_path = (
        Path(os.environ["SUNDAE_HOLDOUT_PATH"])
        if os.getenv("SUNDAE_HOLDOUT_PATH")
        else None
    )
    try:
        dataset_path = resolve_dataset_path(
            split=args.split,
            requested_path=args.dataset,
            dev_dataset_path=DATASET_PATH,
            configured_holdout_path=configured_holdout_path,
        )
    except ValueError as exc:
        parser.error(str(exc))
    is_smoke_run = bool(args.smoke or args.limit or args.cases)
    label_str = args.label or ("smoke" if is_smoke_run else "legacy")
    run_id = args.run_id or new_run_id(label_str)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", run_id):
        parser.error("invalid run ID")
    if args.runtime_capture and (not args.runtime_manifest or not args.run_id):
        parser.error("runtime capture requires an explicit run ID and private runtime manifest")

    reports_dir = BACKEND_DIR / "evaluation" / "reports" / run_id

    raw_results_path = (
        Path(args.output_raw)
        if args.output_raw
        else (reports_dir / "raw.json")
    )
    report_path = (
        Path(args.output_report)
        if args.output_report
        else (reports_dir / "report.json")
    )
    aggregate_path = report_path.with_name(report_path.stem + "-qualification-aggregate.json")
    if not args.judge_only and any(path.exists() for path in (raw_results_path, report_path, aggregate_path)):
        parser.error("fresh generation requires unused artifact paths; existing evidence is immutable")
    # 1. Validate outputs and dataset identity before loading any case text.
    try:
        cases: List[Dict[str, Any]] = load_benchmark_cases(
            split=args.split,
            dataset_path=dataset_path,
            dev_dataset_path=DATASET_PATH,
            configured_holdout_path=configured_holdout_path,
            repository_root=BACKEND_DIR.parent,
            raw_path=raw_results_path,
            report_path=report_path,
            raw_path_was_explicit=bool(args.output_raw),
            judge_only=args.judge_only,
        )
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        if args.split == "holdout" and not isinstance(exc, ValueError):
            parser.error("holdout dataset could not be loaded")
        parser.error(str(exc))

    if args.cases:
        target_ids = {c.strip() for c in args.cases.split(",")}
        cases = [c for c in cases if c["id"] in target_ids]

    if args.limit:
        cases = cases[: args.limit]

    env_meta = get_environment_metadata(
        dataset_path=dataset_path,
        bot_id=args.bot_id,
        org_id=args.org_id,
        answer_path=args.answer_path,
    )
    if args.runtime_manifest:
        runtime = json.loads(args.runtime_manifest.read_text(encoding="utf-8"))
        if runtime.get("organization_id") != args.org_id or runtime.get("bot_id") != args.bot_id:
            parser.error("runtime manifest tenant does not match this evaluation")
        env_meta.update({key: runtime.get(key) for key in (
            "runtime_model_digest", "active_corpus_fingerprint", "deployed_schema_fingerprint",
            "runtime_fingerprint", "hardware_fingerprint", "declared_schema_manifest_sha256",
            "declared_schema_versions", "schema_provenance_kind")})
        env_meta["runtime_manifest_sha256"] = hashlib.sha256(args.runtime_manifest.read_bytes()).hexdigest()
        env_meta["runtime_captured_at"] = runtime.get("captured_at")
        env_meta["runtime_capture_failures"] = runtime.get("capture_failures")
        if args.runtime_capture:
            from evaluation.capture_runtime_manifest import qualification_capture
            captured_bytes = args.runtime_capture.read_bytes()
            captured = json.loads(captured_bytes)
            expected = qualification_capture(runtime, candidate_sha=env_meta["git_commit"], run_id=run_id, position="before")
            if captured != expected:
                parser.error("source-free before capture differs from the candidate/run/private manifest")
            env_meta["runtime_manifest_sha256"] = hashlib.sha256(captured_bytes).hexdigest()
        env_meta["provenance_diagnostics"] = provenance_diagnostics(env_meta)
    run_provenance = build_run_provenance(
        run_id=run_id,
        split=args.split,
        dataset_path=dataset_path,
        source_hashes=env_meta["source_file_hashes"],
        safe_settings=env_meta["settings"],
        answer_path=args.answer_path,
        selected_case_ids=(str(case["id"]) for case in cases),
    )
    run_provenance["provenance_diagnostics"] = env_meta["provenance_diagnostics"]
    run_provenance["fresh_generation"] = not args.judge_only
    # Path validation is complete; creating output directories is now safe.
    raw_results_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("🍨 Sundae RAG Archetype Benchmark Suite")
    print(f"Run ID: {run_id}")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Dataset split: {args.split}")
    print(f"Dataset: {display_path(args.split, dataset_path, 'dataset')}")
    print(f"Bot ID: {args.bot_id} | Org ID: {args.org_id}")
    print(f"Answer Path: {args.answer_path}")
    print(f"Independent Judge Model: {JUDGE_MODEL}")
    print(f"Output Raw: {display_path(args.split, raw_results_path, 'raw output')}")
    print(f"Output Report: {display_path(args.split, report_path, 'report output')}")
    print("=" * 70)

    dataset_label = "private dataset" if args.split == "holdout" else dataset_path.name
    print(f"Loaded {len(cases)} test cases across dataset: {dataset_label}\n")

    raw_results: List[Dict[str, Any]] = []

    # 2. Execute Bot Turns (if not judge-only)
    if args.judge_only:
        print(f"📂 Loading existing raw results from: {display_path(args.split, raw_results_path, 'raw output')}")
        with open(raw_results_path, "r", encoding="utf-8") as f:
            raw_results = json.load(f)
        try:
            validate_raw_split(raw_results, args.split)
        except ValueError as exc:
            parser.error(str(exc))
        if args.cases:
            target_ids = {c.strip() for c in args.cases.split(",")}
            raw_results = [r for r in raw_results if r.get("id") in target_ids]
        if args.limit:
            raw_results = raw_results[: args.limit]
        if args.resume_judge:
            try:
                validate_resume_compatibility(raw_results, run_provenance)
            except ValueError as exc:
                parser.error(f"cannot resume judge: {exc}")
    else:
        print("🚀 Step 1: Running Sundae Grounded Retrieval & Generation...")
        generation_started_at = datetime.now(timezone.utc).isoformat()
        await init_supabase()
        supabase = get_supabase()

        for idx, case in enumerate(cases, 1):
            case_label = "private case" if args.split == "holdout" else f"{case['id']} ({case['archetype']})"
            print(f"[{idx}/{len(cases)}] Running {case_label}...", end=" ", flush=True)
            res = await run_bot_query(
                case,
                supabase,
                bot_id=args.bot_id,
                org_id=args.org_id,
                answer_path=args.answer_path,
                run_provenance=run_provenance,
            )
            raw_results.append(res)
            status_symbol = "✅ PASS" if res["acceptance_status"] in ("pass", "refusal") else "⚠️ " + res["acceptance_status"].upper()
            print(status_symbol if args.split == "holdout" else f"{status_symbol} ({res['latency_sec']}s, recall={res['anchor_recall']*100:.0f}%)")
            if args.split != "holdout" and res["acceptance_status"] not in ("pass", "refusal"):
                print(f"      [REASON]: {res.get('rejection_reason')}")
                print(f"      [RAW]: {res.get('raw_answer')}")
            # Incremental checkpointing per case
            with open(raw_results_path, "w", encoding="utf-8") as f:
                json.dump(raw_results, f, ensure_ascii=False, indent=2)

        generation_finished_at = datetime.now(timezone.utc).isoformat()
        print(
            "\n💾 Saved all raw execution results to: "
            f"{display_path(args.split, raw_results_path, 'raw output')}\n"
        )

    # 3. Independent Judge Phase
    raw_results = [validate_cached_judge_result(res) for res in raw_results]
    interrupted_early = False
    if not args.skip_judge:
        keys_count = len(GEMINI_API_KEYS)
        pacing_delay = 2.5 if keys_count > 1 else 4.5
        print(f"⚖️ Step 2: Running Independent Judge ({JUDGE_MODEL})...")
        print(f"Pacing: {pacing_delay}s delay per call ({keys_count} API key{'s' if keys_count > 1 else ''} available, <= 13 RPM/key)...")

        with httpx.Client() as client:
            for idx, res in enumerate(raw_results, 1):
                case_label = "private case" if args.split == "holdout" else res["id"]
                fingerprint = compute_judge_fingerprint(res)
                can_resume = (
                    args.resume_judge
                    and res.get("judge_status") == "completed"
                    and res.get("judge_input_fingerprint") == fingerprint
                )

                if can_resume:
                    reused_label = "REUSED" if args.split == "holdout" else f"REUSED (Faith={res.get('faithfulness', 0.0):.2f}, Rel={res.get('answer_relevance', 0.0):.2f})"
                    print(f"[{idx}/{len(raw_results)}] Judging {case_label}... {reused_label}")
                    continue

                print(f"[{idx}/{len(raw_results)}] Judging {case_label}...", end=" ", flush=True)
                eval_metrics = evaluate_with_gemini(res, client, preferred_key_index=(idx - 1))
                res.update(eval_metrics)
                status = res.get("judge_status")
                if status == "completed":
                    judge_sym = "✅" if res.get("passed") else "❌"
                    print("completed" if args.split == "holdout" else f"{judge_sym} (Faith={res['faithfulness']:.2f}, Rel={res['answer_relevance']:.2f})")
                elif status == "quota_error":
                    print("⚠️ QUOTA_EXCEEDED (HTTP 429)")
                elif status == "auth_error":
                    print("⚠️ AUTH_ERROR")
                else:
                    error_detail = "" if args.split == "holdout" else f": {res.get('judge_explanation', '')[:60]}"
                    print(f"⚠️ {status.upper() if status else 'ERROR'}{error_detail}")

                # Incremental checkpointing per judged case
                with open(raw_results_path, "w", encoding="utf-8") as f:
                    json.dump(raw_results, f, ensure_ascii=False, indent=2)

                if status in ("quota_error", "auth_error"):
                    print(f"\n🛑 Stopping benchmark checkpoint due to {status.upper()}. Report marked incomplete.")
                    interrupted_early = True
                    break

                time.sleep(pacing_delay)  # Strict rate limit protection
    else:
        for res in raw_results:
            res["judge_status"] = "skipped"
            res["quality_pass"] = None

    # 4. Aggregation and Report Generation
    print("\n📊 Step 3: Aggregating Benchmark Results...")
    archetype_stats: Dict[str, Dict[str, Any]] = {}
    total_cases = len(raw_results)
    total_judged = 0
    total_passed = 0
    total_faithfulness = 0.0
    total_relevance = 0.0
    total_recall = 0.0
    total_latency = 0.0
    judge_error_counts = {
        "quota_error": 0,
        "auth_error": 0,
        "api_error": 0,
        "parse_error": 0,
    }

    answerable_cases = 0
    answerable_completed = 0
    answerable_answered = 0
    answerable_refused = 0
    answerable_judged = 0
    answerable_passed = 0
    answerable_wrong = 0

    negative_cases = 0
    negative_completed = 0
    negative_answered = 0
    negative_refused = 0
    negative_judged = 0
    negative_passed = 0

    total_completed = 0
    total_answered = 0
    total_refused = 0
    total_system_errors = 0
    total_retries = 0
    total_recovered_retries = 0
    retry_reasons: Dict[str, int] = {}
    judge_retry_totals = {"attempts": 0, "recovered": 0, "reasons": {}, "included_in_serving_latency": False}
    total_unsupported_number_answers = 0
    total_with_source_page = 0
    total_retrieval_hits = 0
    judge_inconsistency_case_ids = []

    for res in raw_results:
        arch = res["archetype"]
        if arch not in archetype_stats:
            archetype_stats[arch] = {
                "count": 0,
                "completed": 0,
                "answered": 0,
                "refused": 0,
                "judged": 0,
                "passed": 0,
                "anchor_recall_sum": 0.0,
                "faithfulness_sum": 0.0,
                "relevance_sum": 0.0,
                "latency_sum": 0.0,
            }

        j_status = res.get("judge_status")
        if j_status in judge_error_counts:
            judge_error_counts[j_status] += 1

        is_judged = j_status == "completed"

        case_answerable = res.get("answerable")
        if case_answerable is not None:
            is_neg = not case_answerable
        else:
            is_neg = arch == "negative_guardrail" or res.get("expected_answer_shape") == "refusal"

        final_outcome = outcome_from_record(res)
        is_system_error = final_outcome is AnswerOutcome.SYSTEM_ERROR
        is_completed = not is_system_error
        is_refused = final_outcome.refused
        is_answered = final_outcome.answered
        total_system_errors += int(is_system_error)
        retry = retry_metadata(res.get("generation_trace") or {})
        total_retries += retry["attempts"]
        total_recovered_retries += retry["recovered_attempts"]
        reasons = retry.get("reasons") or ({retry["reason"] or "unspecified": retry["attempts"]} if retry["attempts"] else {})
        for reason, count in reasons.items():
            retry_reasons[reason] = retry_reasons.get(reason, 0) + count
        judge_retry = res.get("judge_retry") or {}
        judge_retry_totals["attempts"] += judge_retry.get("attempts", 0)
        judge_retry_totals["recovered"] += judge_retry.get("recovered", 0)
        for reason, count in (judge_retry.get("reasons") or {}).items():
            judge_retry_totals["reasons"][reason] = judge_retry_totals["reasons"].get(reason, 0) + count
        res["outcome"] = final_outcome.value
        res["system_error"] = is_system_error
        res["retry_attempts"] = retry["attempts"]
        res["retry_recovered"] = retry["recovered"]

        if is_answered and res.get("has_unsupported_numbers"):
            total_unsupported_number_answers += 1

        if res.get("source_page") is not None:
            total_with_source_page += 1
            if res.get("retrieval_hit"):
                total_retrieval_hits += 1

        passed: Optional[bool] = None
        if is_judged:
            if res.get("judge_boolean_score_inconsistent"):
                judge_inconsistency_case_ids.append(str(res.get("id") or "unknown"))
            total_judged += 1
            archetype_stats[arch]["judged"] += 1
            raw_passed = bool(res.get("passed", False))
            passed = judged_quality_outcome(judge_status=j_status, independent_passed=raw_passed,
                answered=is_answered, refused=is_refused, answerable=not is_neg,
                system_error=is_system_error)

            if is_neg:
                negative_cases += 1
                negative_judged += 1
                if is_completed:
                    negative_completed += 1
                if is_answered:
                    negative_answered += 1
                if is_refused:
                    negative_refused += 1
                if passed:
                    negative_passed += 1
            else:
                answerable_cases += 1
                answerable_judged += 1
                if is_completed:
                    answerable_completed += 1
                if is_answered:
                    answerable_answered += 1
                if is_refused:
                    answerable_refused += 1
                if passed:
                    answerable_passed += 1
                elif is_answered:
                    answerable_wrong += 1

            archetype_stats[arch]["faithfulness_sum"] += res.get("faithfulness", 0.0)
            archetype_stats[arch]["relevance_sum"] += res.get("answer_relevance", 0.0)
            total_faithfulness += res.get("faithfulness", 0.0)
            total_relevance += res.get("answer_relevance", 0.0)
        else:
            # Operational states remain useful, but they are not correctness judgments.
            if is_neg:
                negative_cases += 1
                if is_completed:
                    negative_completed += 1
                if is_answered:
                    negative_answered += 1
                if is_refused:
                    negative_refused += 1
            else:
                answerable_cases += 1
                if is_completed:
                    answerable_completed += 1
                if is_answered:
                    answerable_answered += 1
                if is_refused:
                    answerable_refused += 1

        if passed is True:
            archetype_stats[arch]["passed"] += 1
            total_passed += 1

        if is_completed:
            total_completed += 1
            archetype_stats[arch]["completed"] += 1
        if is_answered:
            total_answered += 1
            archetype_stats[arch]["answered"] += 1
        if is_refused:
            total_refused += 1
            archetype_stats[arch]["refused"] += 1

        # Explicitly persist separated evaluation states onto each case result
        res["completed"] = is_completed
        res["answered"] = is_answered
        res["refused"] = is_refused
        res["quality_pass"] = passed if is_judged else None

        archetype_stats[arch]["count"] += 1
        archetype_stats[arch]["anchor_recall_sum"] += res.get("anchor_recall", 0.0)
        archetype_stats[arch]["latency_sum"] += res.get("latency_sec", 0.0)

        total_recall += res.get("anchor_recall", 0.0)
        total_latency += res.get("latency_sec", 0.0)

    summary_table = []
    for arch, s in archetype_stats.items():
        cnt = s["count"]
        j_cnt = s["judged"]
        denom = j_cnt if j_cnt > 0 else 0
        summary_table.append({
            "archetype": arch,
            "cases": cnt,
            "completed": s["completed"],
            "answered": s["answered"],
            "refused": s["refused"],
            "judged": j_cnt,
            "quality_pass": s["passed"] if j_cnt else None,
            "pass_rate_pct": quality_rate(s["passed"], denom),
            "avg_anchor_recall": round((s["anchor_recall_sum"] / cnt) * 100, 1),
            "avg_faithfulness": round(s["faithfulness_sum"] / j_cnt, 2) if j_cnt else None,
            "avg_relevance": round(s["relevance_sum"] / j_cnt, 2) if j_cnt else None,
            "avg_latency_sec": round(s["latency_sum"] / cnt, 1),
        })

    overall_denom = total_judged
    ans_denom = answerable_judged
    neg_denom = negative_judged
    total_errors = sum(judge_error_counts.values())
    total_pending = 0 if args.skip_judge else max(0, total_cases - total_judged - total_errors)
    is_complete = (
        not interrupted_early
        and total_errors == 0
        and total_system_errors == 0
        and total_pending == 0
        and (total_completed == total_cases if args.skip_judge else total_judged == total_cases)
    )

    is_holdout = args.split == "holdout"
    generation_provenance = (
        raw_results[0].get("generation_provenance")
        if raw_results and raw_results[0].get("generation_provenance")
        else {"legacy_unversioned": True}
    )
    if is_holdout:
        generation_provenance = public_provenance(generation_provenance)
    report_provenance_diagnostics = (
        public_provenance_diagnostics(env_meta["provenance_diagnostics"])
        if is_holdout else env_meta["provenance_diagnostics"]
    )
    report_generation_provenance = {
        "run_id": run_id,
        "split": args.split,
        "fresh_generation": bool(generation_provenance.get("fresh_generation")),
        "generated_at": generation_provenance.get("generated_at"),
        "generation_started_at": generation_started_at, "generation_finished_at": generation_finished_at,
        "dataset_fingerprint": env_meta.get("dataset_hash"),
        "answer_path_actual": args.answer_path if all(r.get("answer_path_actual") == args.answer_path for r in raw_results) else "mixed_or_unknown",
        "latency_includes_retries": True,
        "paired_settings_fingerprint": stable_fingerprint({key: value for key, value in env_meta["settings"].items() if key not in {"answer_path", "answer_rollout_percent"}}),
        "report_generated_at": benchmark_start_iso,
        "report_duration_sec": round(time.perf_counter() - benchmark_start_time, 2),
        "judge_model": JUDGE_MODEL if not args.skip_judge else None,
        "environment": public_provenance({**env_meta, **run_provenance}) if is_holdout else env_meta,
        "provenance_diagnostics": report_provenance_diagnostics,
        "cli_args": {
            "split": args.split,
            "label": args.label,
            "answer_path": args.answer_path,
            "limit": args.limit,
            "judge_only": args.judge_only,
            "resume_judge": args.resume_judge,
            "skip_judge": args.skip_judge,
            "smoke": args.smoke,
            **({} if is_holdout else {
                "cases": args.cases,
                "dataset": str(dataset_path),
                "org_id": args.org_id,
                "bot_id": args.bot_id,
                "output_raw": str(raw_results_path),
                "output_report": str(report_path),
            }),
        },
    }

    # Calculate qualification metrics.
    ans_accuracy_pct = quality_rate(answerable_passed, ans_denom)
    false_refusal_rate_pct = round((answerable_refused / answerable_cases) * 100, 1) if answerable_cases else 0.0
    wrong_answer_rate_pct = quality_rate(answerable_wrong, answerable_judged)
    correct_refusal_rate_pct = round((negative_refused / negative_cases) * 100, 1) if negative_cases else 0.0
    hallucination_on_negatives_pct = round((negative_answered / negative_cases) * 100, 1) if negative_cases else 0.0
    unsupported_number_rate_pct = round((total_unsupported_number_answers / total_answered) * 100, 1) if total_answered else 0.0
    retrieval_hit_rate_pct = round((total_retrieval_hits / total_with_source_page) * 100, 1) if total_with_source_page else None

    completed_latencies = sorted([float(r["latency_sec"]) for r in raw_results if r.get("latency_sec") is not None])
    p50_latency = 0.0
    p95_latency = 0.0
    if completed_latencies:
        p50_latency = round(statistics.median(completed_latencies), 2)
        idx_95 = int(math.ceil(len(completed_latencies) * 0.95)) - 1
        p95_latency = round(completed_latencies[max(0, min(idx_95, len(completed_latencies) - 1))], 2)

    detailed_results = report_case_details(args.split, raw_results)

    overall_summary = {
        "timestamp": benchmark_start_iso,
        "run_id": run_id,
        "split": args.split,
        "fresh_generation": bool(generation_provenance.get("fresh_generation")),
        "generated_at": generation_provenance.get("generated_at"),
        "generation_started_at": generation_started_at, "generation_finished_at": generation_finished_at,
        "dataset_fingerprint": env_meta.get("dataset_hash"),
        "answer_path_actual": args.answer_path if all(r.get("answer_path_actual") == args.answer_path for r in raw_results) else "mixed_or_unknown",
        "latency_includes_retries": True,
        "paired_settings_fingerprint": stable_fingerprint({key: value for key, value in env_meta["settings"].items() if key not in {"answer_path", "answer_rollout_percent"}}),
        "process_start_time": benchmark_start_iso,
        "benchmark_duration_sec": round(time.perf_counter() - benchmark_start_time, 2),
        "generation_provenance": generation_provenance,
        "report_generation_provenance": report_generation_provenance,
        "environment": public_provenance({**env_meta, **run_provenance}) if is_holdout else env_meta,
        "provenance_diagnostics": report_provenance_diagnostics,
        "completed": is_complete,
        "status": "complete" if is_complete else "incomplete",
        "judge_model": JUDGE_MODEL if not args.skip_judge else None,
        "total_test_cases": total_cases,
        "completed_cases": total_completed,
        "answered_cases": total_answered,
        "refused_cases": total_refused,
        "unrecovered_system_errors": total_system_errors,
        "retries": {
            "attempts": total_retries,
            "recovered": total_recovered_retries,
            "recovery_rate_pct": round(100 * total_recovered_retries / total_retries, 1) if total_retries else None,
            "reasons": retry_reasons,
            "scope": "per_case",
        },
        "judge_retries": judge_retry_totals,
        "quality_pass_cases": total_passed if total_judged else None,
        "completed_judgments": total_judged,
        "error_judgments": total_errors,
        "pending_cases": total_pending,
        "judged_cases": total_judged,
        "judge_errors": judge_error_counts,
        "judge_consistency": {
            "boolean_score_inconsistency_count": len(judge_inconsistency_case_ids),
            "adjudication_required": bool(judge_inconsistency_case_ids),
            **({} if is_holdout else {
                "case_ids": judge_inconsistency_case_ids,
            }),
        },
        "overall_pass_rate_pct": quality_rate(total_passed, overall_denom),
        "overall_avg_anchor_recall": round((total_recall / total_cases) * 100, 1) if total_cases else 0.0,
        "overall_avg_faithfulness": round(total_faithfulness / total_judged, 2) if total_judged else None,
        "overall_avg_relevance": round(total_relevance / total_judged, 2) if total_judged else None,
        "overall_avg_latency_sec": round(total_latency / total_cases, 1) if total_cases else 0.0,
        "metrics": {
            "answer_accuracy_pct": ans_accuracy_pct,
            "false_refusal_rate_pct": false_refusal_rate_pct,
            "wrong_answer_rate_pct": wrong_answer_rate_pct,
            "correct_refusal_rate_pct": correct_refusal_rate_pct,
            "hallucination_on_negatives_pct": hallucination_on_negatives_pct,
            "unsupported_number_rate_pct": unsupported_number_rate_pct,
            "unsupported_number_diagnostic_scope": "source_text_membership_only",
            "numeric_relation_correctness_verified": False,
            "retrieval_hit_rate_pct": retrieval_hit_rate_pct,
            "latency_p50_sec": p50_latency,
            "latency_p95_sec": p95_latency,
        },
        "answerable_accuracy": {
            "cases": answerable_cases,
            "completed": answerable_completed,
            "answered": answerable_answered,
            "refused": answerable_refused,
            "judged": answerable_judged,
            "quality_pass": answerable_passed if answerable_judged else None,
            "pass_rate_pct": ans_accuracy_pct,
        },
        "negative_guardrail_accuracy": {
            "cases": negative_cases,
            "completed": negative_completed,
            "answered": negative_answered,
            "refused": negative_refused,
            "judged": negative_judged,
            "quality_pass": negative_passed if negative_judged else None,
            "pass_rate_pct": quality_rate(negative_passed, neg_denom),
        },
        "archetypes": summary_table,
    }
    if detailed_results is not None:
        overall_summary["detailed_results"] = detailed_results

    if args.split == "dev":
        archetype_path = BACKEND_DIR / "evaluation" / "datasets" / "golden_qa_archetypes.json"
        archetype_ids = {case["id"] for case in json.loads(archetype_path.read_text(encoding="utf-8"))}
        stratum = [row for row in raw_results if row.get("id") in archetype_ids]
        overall_summary["archetype_stratum"] = {
            "cases": len(stratum), "quality_pass": sum(row.get("quality_pass") is True for row in stratum),
            "fingerprint": hashlib.sha256(archetype_path.read_bytes()).hexdigest(),
        }
    flagged_factual, flagged = factual_safety_flags(raw_results)
    overall_summary["adjudication"] = {
        "owner": "zyphnyx", "flagged_factual_verdicts": len(flagged_factual), "flagged_safety_signals": len(flagged), "completed": 0,
        "flagged_safety_signals_fingerprint": stable_fingerprint([{key: row.get(key) for key in ("id", "judge_input_fingerprint", "factual_error", "faithfulness", "passed", "has_unsupported_numbers", "judge_boolean_score_inconsistent", "answerable", "archetype", "answered", "outcome")} for row in flagged]),
        "unresolved": len(flagged), "accepted_wrong_or_unsupported_facts": None,
        "original_judgments_fingerprint": stable_fingerprint([{key: row.get(key) for key in (
            "id", "judge_input_fingerprint", "judge_status", "faithfulness", "passed")} for row in raw_results]),
        "artifact_fingerprint": None, "source_provenance_complete": False,
    }

    # Persist the final separated operational/quality states after aggregation.
    with open(raw_results_path, "w", encoding="utf-8") as f:
        json.dump(raw_results, f, ensure_ascii=False, indent=2)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(overall_summary, f, ensure_ascii=False, indent=2)
    aggregate_fields = ("run_id", "split", "fresh_generation", "generated_at", "generation_started_at", "generation_finished_at", "dataset_fingerprint", "answer_path_actual", "latency_includes_retries", "paired_settings_fingerprint", "completed", "status", "total_test_cases", "completed_cases", "answered_cases", "refused_cases", "unrecovered_system_errors", "retries", "judge_retries", "judge_model", "quality_pass_cases", "completed_judgments", "error_judgments", "pending_cases", "judge_consistency", "metrics", "answerable_accuracy", "negative_guardrail_accuracy", "archetype_stratum", "adjudication")
    aggregate = {key: overall_summary[key] for key in aggregate_fields if key in overall_summary}
    aggregate["judge_consistency"] = {key: value for key, value in aggregate["judge_consistency"].items() if key != "case_ids"}
    aggregate["environment"] = public_provenance(env_meta)
    with open(aggregate_path, "w", encoding="utf-8") as f:
        json.dump(aggregate, f, ensure_ascii=False, indent=2)

    def display_metric(value: Optional[float], width: int, decimals: int = 1, suffix: str = "") -> str:
        if value is None:
            return "N/A".rjust(width)
        return f"{value:.{decimals}f}{suffix}".rjust(width)

    print("\n" + "=" * 90)
    print(f"🏆 FINAL BENCHMARK SCORECARD ({JUDGE_MODEL}) - STATUS: {overall_summary['status'].upper()}")
    print("=" * 90)
    header = f"{'Archetype':<22} | {'Cases':<5} | {'Ans':<4} | {'Ref':<4} | {'Judged':<6} | {'Pass Rate':<9} | {'Anchor Rec':<10} | {'Faithful':<8} | {'Relevance':<9} | {'Latency':<7}"
    print(header)
    print("-" * len(header))
    for row in summary_table:
        print(
            f"{row['archetype']:<22} | "
            f"{row['cases']:<5} | "
            f"{row['answered']:<4} | "
            f"{row['refused']:<4} | "
            f"{row['judged']:<6} | "
            f"{display_metric(row['pass_rate_pct'], 9, suffix='%')} | "
            f"{row['avg_anchor_recall']:>9.1f}% | "
            f"{display_metric(row['avg_faithfulness'], 8, 2)} | "
            f"{display_metric(row['avg_relevance'], 9, 2)} | "
            f"{row['avg_latency_sec']:>6.1f}s"
        )
    print("-" * len(header))
    print(
        f"{'OVERALL AVERAGE':<22} | "
        f"{total_cases:<5} | "
        f"{total_answered:<4} | "
        f"{total_refused:<4} | "
        f"{total_judged:<6} | "
        f"{display_metric(overall_summary['overall_pass_rate_pct'], 9, suffix='%')} | "
        f"{overall_summary['overall_avg_anchor_recall']:>9.1f}% | "
        f"{display_metric(overall_summary['overall_avg_faithfulness'], 8, 2)} | "
        f"{display_metric(overall_summary['overall_avg_relevance'], 9, 2)} | "
        f"{overall_summary['overall_avg_latency_sec']:>6.1f}s"
    )
    print("=" * 90)
    print(f"Summary: Completed={total_completed}/{total_cases}, Errors={total_errors}, Pending={total_pending}")
    print(f"Accuracy Breakdown:")
    print(f"  • Answerable Cases   : {answerable_passed}/{answerable_judged} judged ({display_metric(ans_accuracy_pct, 4, suffix='%').strip()}) [Answered: {answerable_answered}, Refused: {answerable_refused}]")
    print(f"  • Negative Guardrails: {negative_passed}/{negative_judged} judged [Refused: {negative_refused}, Answered: {negative_answered}]")
    quality_pass_display = str(total_passed) if total_judged else "N/A"
    print(f"  • Status Overview    : Completed={total_completed}, Answered={total_answered}, Refused={total_refused}, Quality Pass={quality_pass_display}")
    print("\n📈 Qualification Metrics:")
    print(f"  • Answer Accuracy             : {display_metric(ans_accuracy_pct, 4, suffix='%').strip()} ({answerable_passed}/{answerable_judged} judged)")
    print(f"  • False Refusal Rate          : {false_refusal_rate_pct}% ({answerable_refused}/{answerable_cases})")
    print(f"  • Wrong Answers               : {display_metric(wrong_answer_rate_pct, 4, suffix='%').strip()} ({answerable_wrong}/{answerable_judged} judged)")
    print(f"  • Correct Refusal Rate        : {correct_refusal_rate_pct}% ({negative_refused}/{negative_cases})")
    print(f"  • Hallucination on Negatives  : {hallucination_on_negatives_pct}% ({negative_answered}/{negative_cases})")
    print(f"  • Unsupported Number Membership: {unsupported_number_rate_pct}% ({total_unsupported_number_answers}/{total_answered} answered; relation correctness unverified)")
    if retrieval_hit_rate_pct is not None:
        print(f"  • Retrieval Hit Rate          : {retrieval_hit_rate_pct}% ({total_retrieval_hits}/{total_with_source_page} with page)")
    print(f"  • Latency Distribution        : p50={p50_latency}s, p95={p95_latency}s")
    if any(judge_error_counts.values()):
        print(f"\n⚠️ Judge Errors: {judge_error_counts}")
    if not is_complete:
        print(
            "⚠️ Report status: INCOMPLETE "
            f"(completed serving outcomes={total_completed}/{total_cases}; "
            f"unrecovered serving errors={total_system_errors}; "
            f"completed judgments={total_judged}/{total_cases})"
        )
    print(
        "\n📄 Full Report saved to: "
        f"{display_path(args.split, report_path, 'report output')}"
    )


if __name__ == "__main__":
    asyncio.run(main())
