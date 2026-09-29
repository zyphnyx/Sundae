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

Evaluator Judge: Gemini 3.5 Flash Lite (via Google AI Studio OpenAI-compatible endpoint)
Rate Limit Pacing: strictly <= 13 RPM to respect Free Tier quota.
"""

import argparse
import asyncio
import dataclasses
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime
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

load_dotenv(BACKEND_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
OPENAI_COMPAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
JUDGE_MODEL = "gemini-3.5-flash-lite"

DATASET_PATH = BACKEND_DIR / "evaluation" / "datasets" / "golden_qa_archetypes.json"
RAW_RESULTS_PATH = BACKEND_DIR / "evaluation" / "benchmark_raw_results.json"
REPORT_PATH = BACKEND_DIR / "evaluation" / "benchmark_report.json"
SMOKE_RAW_RESULTS_PATH = BACKEND_DIR / "evaluation" / "smoke_benchmark_raw_results.json"
SMOKE_REPORT_PATH = BACKEND_DIR / "evaluation" / "smoke_benchmark_report.json"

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


def get_environment_metadata() -> Dict[str, Any]:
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
    ]
    file_hashes = {}
    for p in source_files:
        if p.exists():
            file_hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        else:
            file_hashes[p.name] = None

    dataset_hash = None
    if DATASET_PATH.exists():
        dataset_hash = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()

    return {
        "dataset_hash": dataset_hash,
        "source_file_hashes": file_hashes,
        "ollama_base_url": settings.ollama_base_url,
        "ollama_model": settings.llm_model,
        "query_transform_model": settings.query_transform_model or settings.llm_model,
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "judge_model": JUDGE_MODEL,
        "bot_id": BOT_ID,
        "org_id": ORG_ID,
    }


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
) -> Dict[str, Any]:
    """Execute a single golden query against Sundae's live bot pipeline using execute_grounded_turn."""
    query = test_case["query"]
    case_id = test_case["id"]
    archetype = test_case["archetype"]
    anchors = test_case.get("key_factual_anchors", [])

    start_time = time.perf_counter()
    error_msg = None
    generated_answer = None
    raw_answer = None
    strategy = None
    rejection_reason = None
    acceptance_status = "error"
    surviving_texts = []
    source_metadata = []
    plan_dict = {}
    evidence_slot_plan_dict = {}
    retrieval_diagnostics = {}
    generation_trace = {}
    finalization_decisions = {}
    claims_count = 0
    citations = []

    try:
        plan = await build_semantic_query_plan(
            user_query=query,
            organization_id=ORG_ID,
            bot_id=BOT_ID,
        )

        turn = await execute_grounded_turn(
            user_query=query,
            organization_id=ORG_ID,
            bot_id=BOT_ID,
            query_plan=plan,
            load_history=False,
            supabase=supabase,
            retrieval_top_k=10,
            rerank_top_k=5,
            transform_fn=transform_query,
            embedding_service_factory=get_embedding_service,
            retrieve_fn=retrieve_and_rerank,
        )

        generated_answer = turn.answer
        raw_answer = turn.raw_answer
        strategy = (
            str(turn.answer_strategy.value)
            if hasattr(turn.answer_strategy, "value")
            else str(turn.answer_strategy)
        )
        rejection_reason = turn.answer_rejection_reason
        surviving_texts = turn.surviving_texts or []

        parent_chunks = turn.parent_chunks or getattr(turn.planned.rag_result, "parent_chunks", ()) or ()
        source_metadata = [serialize_chunk(c) for c in parent_chunks]
        retrieval = turn.planned.rag_result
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

        generation_trace = turn.generation_trace or {}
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

        finalization_decisions = {
            "strategy": strategy,
            "rejection_reason": rejection_reason,
            "acceptance_status": acceptance_status,
            "repair_trace": turn.repair_trace.to_dict() if hasattr(turn.repair_trace, "to_dict") else None,
            "canonical_draft": turn.canonical_draft.to_dict() if turn.canonical_draft and hasattr(turn.canonical_draft, "to_dict") else None,
        }

    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {str(exc)}"
        generated_answer = f"SYSTEM ERROR: {error_msg}"
        acceptance_status = "error"

    elapsed_sec = round(time.perf_counter() - start_time, 2)

    # Compute Anchor Recall
    anchors_found = []
    if generated_answer:
        ans_lower = generated_answer.lower()
        for a in anchors:
            if a.lower() in ans_lower:
                anchors_found.append(a)

    anchor_recall = len(anchors_found) / max(len(anchors), 1)

    completed = error_msg is None
    refusal_detected = (
        is_pure_refusal(generated_answer, query_text=query)
        or any(
            m in (generated_answer or "")
            for m in (
                NO_EVIDENCE_MESSAGE,
                INSUFFICIENT_EVIDENCE_MESSAGE,
                STRUCTURE_BOUNDARY_INCOMPLETE_MESSAGE,
                STRUCTURAL_GENERATION_FAILED_MESSAGE,
            )
        )
        or acceptance_status == "refusal"
        or strategy in ("no_evidence", "insufficient_evidence", "valid_refusal")
        or (strategy == "system_metadata" and acceptance_status == "fail")
    )
    answered = completed and acceptance_status == "pass" and (not refusal_detected) and bool(generated_answer and generated_answer.strip())
    refused = completed and refusal_detected
    raw_model_response = generation_trace.get("raw_model_response") or raw_answer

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
        "completed": completed,
        "answered": answered,
        "refused": refused,
        "quality_pass": False,
        "raw_model_response": raw_model_response,
        "raw_answer": raw_answer,
        "generated_answer": generated_answer,
        "strategy": strategy,
        "rejection_reason": rejection_reason,
        "acceptance_status": acceptance_status,
        "claims_count": claims_count,
        "citations": sorted(list(set(citations))),
        "retrieved_context_count": len(surviving_texts),
        "retrieved_contexts": list(surviving_texts),
        "source_metadata": source_metadata,
        "retrieval_diagnostics": retrieval_diagnostics,
        "plan": plan_dict,
        "evidence_slot_plan": evidence_slot_plan_dict,
        "generation_trace": generation_trace,
        "finalization_decisions": finalization_decisions,
        "generation_provenance": {
            "generated_at": datetime.now().isoformat(),
            "source_file_hashes": get_environment_metadata()["source_file_hashes"],
            "dataset_hash": get_environment_metadata()["dataset_hash"],
        },
        "latency_sec": elapsed_sec,
        "error": error_msg,
    }


def evaluate_with_gemini(
    case_result: Dict[str, Any],
    client: httpx.Client,
) -> Dict[str, Any]:
    """Call Gemini 3.5 Flash Lite as an impartial evaluator judge."""
    fingerprint = compute_judge_fingerprint(case_result)
    base_result = {
        "judge_model": JUDGE_MODEL,
        "judge_status": "api_error",
        "judge_input_fingerprint": fingerprint,
        "faithfulness": 0.0,
        "answer_relevance": 0.0,
        "judge_explanation": "",
        "passed": False,
    }

    if not GEMINI_API_KEY:
        base_result["judge_status"] = "auth_error"
        base_result["judge_explanation"] = "GEMINI_API_KEY not configured"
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

    headers = {
        "Authorization": f"Bearer {GEMINI_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }

    max_retries = 2
    for attempt in range(max_retries):
        try:
            res = client.post(OPENAI_COMPAT_URL, headers=headers, json=payload, timeout=30.0)
            if res.status_code == 200:
                try:
                    data = res.json()
                    content = data["choices"][0]["message"]["content"]
                    parsed = json.loads(content)

                    faithfulness = float(parsed.get("faithfulness", 0.0))
                    answer_relevance = float(parsed.get("answer_relevance", 0.0))
                    passed = bool(parsed.get("passed", False))
                    explanation = parsed.get("explanation", "")

                    # Enforce that answerable refusals fail correctness unconditionally
                    if not is_negative and refusal_detected:
                        passed = False
                        answer_relevance = 0.0
                        explanation = f"[Answerable refusal failed]: {explanation}"

                    return {
                        "judge_model": JUDGE_MODEL,
                        "judge_status": "completed",
                        "judge_input_fingerprint": fingerprint,
                        "faithfulness": faithfulness,
                        "answer_relevance": answer_relevance,
                        "judge_explanation": explanation,
                        "passed": passed,
                    }
                except Exception as parse_exc:
                    base_result["judge_status"] = "parse_error"
                    base_result["judge_explanation"] = f"JSON parse error: {parse_exc} - raw: {res.text[:200]}"
                    return base_result
            elif res.status_code == 429:
                if attempt < max_retries - 1:
                    time.sleep(8.0)
                    continue
                base_result["judge_status"] = "quota_error"
                base_result["judge_explanation"] = f"HTTP 429 Quota Exceeded: {res.text[:200]}"
                return base_result
            elif res.status_code in (401, 403):
                base_result["judge_status"] = "auth_error"
                base_result["judge_explanation"] = f"HTTP {res.status_code} Auth Error: {res.text[:200]}"
                return base_result
            else:
                base_result["judge_status"] = "api_error"
                base_result["judge_explanation"] = f"HTTP {res.status_code}: {res.text[:200]}"
                return base_result
        except Exception as exc:
            if attempt < max_retries - 1:
                time.sleep(3.0)
                continue
            base_result["judge_status"] = "api_error"
            base_result["judge_explanation"] = f"Judge network/client error: {str(exc)}"
            return base_result

    return base_result


async def main():
    parser = argparse.ArgumentParser(description="Run Archetype RAG Benchmark")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of test cases")
    parser.add_argument("--judge-only", action="store_true", help="Re-run only Gemini judge on existing raw results")
    parser.add_argument("--resume-judge", action="store_true", help="Reuse completed judge scores if input fingerprint matches")
    parser.add_argument("--skip-judge", action="store_true", help="Skip Gemini judge evaluation")
    parser.add_argument("--cases", type=str, default=None, help="Comma-separated case IDs to run")
    parser.add_argument("--smoke", action="store_true", help="Run in smoke test mode using separate smoke checkpoint/report paths")
    parser.add_argument("--output-raw", type=str, default=None, help="Custom output path for raw results JSON")
    parser.add_argument("--output-report", type=str, default=None, help="Custom output path for benchmark report JSON")
    args = parser.parse_args()
    benchmark_start_time = time.perf_counter()
    benchmark_start_iso = datetime.now().isoformat()

    is_smoke_run = bool(args.smoke or args.limit or args.cases)
    raw_results_path = (
        Path(args.output_raw)
        if args.output_raw
        else (SMOKE_RAW_RESULTS_PATH if is_smoke_run else RAW_RESULTS_PATH)
    )
    report_path = (
        Path(args.output_report)
        if args.output_report
        else (SMOKE_REPORT_PATH if is_smoke_run else REPORT_PATH)
    )
    raw_results_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("🍨 Sundae RAG Archetype Benchmark Suite")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Bot ID: {BOT_ID}")
    print(f"Evaluator Model: {JUDGE_MODEL} (Google AI Studio)")
    print(f"Output Raw: {raw_results_path}")
    print(f"Output Report: {report_path}")
    print("=" * 70)

    # 1. Load Dataset
    if not DATASET_PATH.exists():
        print(f"❌ Dataset not found at: {DATASET_PATH}")
        sys.exit(1)

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        cases: List[Dict[str, Any]] = json.load(f)

    if args.cases:
        target_ids = {c.strip() for c in args.cases.split(",")}
        cases = [c for c in cases if c["id"] in target_ids]

    if args.limit:
        cases = cases[: args.limit]

    print(f"Loaded {len(cases)} test cases across 6 Layout Archetypes + Summaries + Negative Guardrails.\n")

    raw_results: List[Dict[str, Any]] = []

    # 2. Execute Bot Turns (if not judge-only)
    if args.judge_only and (raw_results_path.exists() or RAW_RESULTS_PATH.exists()):
        load_path = raw_results_path if raw_results_path.exists() else RAW_RESULTS_PATH
        print(f"📂 Loading existing raw results from: {load_path}")
        with open(load_path, "r", encoding="utf-8") as f:
            raw_results = json.load(f)
        if args.cases:
            target_ids = {c.strip() for c in args.cases.split(",")}
            raw_results = [r for r in raw_results if r.get("id") in target_ids]
        if args.limit:
            raw_results = raw_results[: args.limit]
    else:
        print("🚀 Step 1: Running Sundae Grounded Retrieval & Generation...")
        await init_supabase()
        supabase = get_supabase()

        for idx, case in enumerate(cases, 1):
            print(f"[{idx}/{len(cases)}] Running {case['id']} ({case['archetype']})...", end=" ", flush=True)
            res = await run_bot_query(case, supabase)
            raw_results.append(res)
            status_symbol = "✅ PASS" if res["acceptance_status"] in ("pass", "refusal") else "⚠️ " + res["acceptance_status"].upper()
            print(f"{status_symbol} ({res['latency_sec']}s, recall={res['anchor_recall']*100:.0f}%)")
            if res["acceptance_status"] not in ("pass", "refusal"):
                print(f"      [REASON]: {res.get('rejection_reason')}")
                print(f"      [RAW]: {res.get('raw_answer')}")
            # Incremental checkpointing per case
            with open(raw_results_path, "w", encoding="utf-8") as f:
                json.dump(raw_results, f, ensure_ascii=False, indent=2)

        print(f"\n💾 Saved all raw execution results to: {raw_results_path}\n")

    # 3. Evaluator Judge Phase
    interrupted_early = False
    if not args.skip_judge:
        print(f"⚖️ Step 2: Running Evaluator Judge ({JUDGE_MODEL})...")
        print("Pacing: 4.5s delay per call (<= 13 RPM to preserve Free Tier quota)...")

        with httpx.Client() as client:
            for idx, res in enumerate(raw_results, 1):
                fingerprint = compute_judge_fingerprint(res)
                can_resume = (
                    args.resume_judge
                    and res.get("judge_status") == "completed"
                    and res.get("judge_input_fingerprint") == fingerprint
                )

                if can_resume:
                    print(f"[{idx}/{len(raw_results)}] Judging {res['id']}... ⏩ REUSED (Faith={res.get('faithfulness', 0.0):.2f}, Rel={res.get('answer_relevance', 0.0):.2f})")
                    continue

                print(f"[{idx}/{len(raw_results)}] Judging {res['id']}...", end=" ", flush=True)
                eval_metrics = evaluate_with_gemini(res, client)
                res.update(eval_metrics)
                status = res.get("judge_status")
                if status == "completed":
                    judge_sym = "✅" if res.get("passed") else "❌"
                    print(f"{judge_sym} (Faith={res['faithfulness']:.2f}, Rel={res['answer_relevance']:.2f})")
                elif status == "quota_error":
                    print("⚠️ QUOTA_EXCEEDED (HTTP 429)")
                elif status == "auth_error":
                    print("⚠️ AUTH_ERROR")
                else:
                    print(f"⚠️ {status.upper() if status else 'ERROR'}: {res.get('judge_explanation', '')[:60]}")

                # Incremental checkpointing per judged case
                with open(raw_results_path, "w", encoding="utf-8") as f:
                    json.dump(raw_results, f, ensure_ascii=False, indent=2)

                if status in ("quota_error", "auth_error"):
                    print(f"\n🛑 Stopping benchmark checkpoint due to {status.upper()}. Report marked incomplete.")
                    interrupted_early = True
                    break

                time.sleep(4.5)  # Strict rate limit protection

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

    negative_cases = 0
    negative_completed = 0
    negative_answered = 0
    negative_refused = 0
    negative_judged = 0
    negative_passed = 0

    total_completed = 0
    total_answered = 0
    total_refused = 0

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
        is_neg = arch == "negative_guardrail" or res.get("expected_answer_shape") == "refusal"

        refusal_detected = (
            is_pure_refusal(res.get("generated_answer"), query_text=res.get("query"))
            or any(
                m in (res.get("generated_answer") or "")
                for m in (
                    NO_EVIDENCE_MESSAGE,
                    INSUFFICIENT_EVIDENCE_MESSAGE,
                    STRUCTURE_BOUNDARY_INCOMPLETE_MESSAGE,
                    STRUCTURAL_GENERATION_FAILED_MESSAGE,
                )
            )
            or res.get("acceptance_status") == "refusal"
            or res.get("strategy") in ("no_evidence", "insufficient_evidence", "valid_refusal")
            or (res.get("strategy") == "system_metadata" and res.get("acceptance_status") == "fail")
        )

        is_completed = bool(res.get("completed", res.get("error") is None))
        is_refused = bool(is_completed and refusal_detected)
        is_answered = bool(is_completed and res.get("acceptance_status") == "pass" and not is_refused and res.get("generated_answer"))

        passed = False
        if is_judged:
            total_judged += 1
            archetype_stats[arch]["judged"] += 1
            raw_passed = bool(res.get("passed", False))
            if is_neg:
                passed = is_refused and (raw_passed or res.get("faithfulness", 0.0) >= 0.70)
            else:
                passed = raw_passed and is_answered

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

            archetype_stats[arch]["faithfulness_sum"] += res.get("faithfulness", 0.0)
            archetype_stats[arch]["relevance_sum"] += res.get("answer_relevance", 0.0)
            total_faithfulness += res.get("faithfulness", 0.0)
            total_relevance += res.get("answer_relevance", 0.0)
        else:
            # Fallback if judge was skipped or errored: check retrieval/generation acceptance
            if is_neg:
                negative_cases += 1
                if is_completed:
                    negative_completed += 1
                if is_answered:
                    negative_answered += 1
                if is_refused:
                    negative_refused += 1
                passed = is_refused
                if args.skip_judge and passed:
                    negative_passed += 1
            else:
                answerable_cases += 1
                if is_completed:
                    answerable_completed += 1
                if is_answered:
                    answerable_answered += 1
                if is_refused:
                    answerable_refused += 1
                passed = is_answered
                if args.skip_judge and passed:
                    answerable_passed += 1

        if passed and (is_judged or args.skip_judge):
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
        res["quality_pass"] = bool(passed and (is_judged or args.skip_judge))

        archetype_stats[arch]["count"] += 1
        archetype_stats[arch]["anchor_recall_sum"] += res.get("anchor_recall", 0.0)
        archetype_stats[arch]["latency_sum"] += res.get("latency_sec", 0.0)

        total_recall += res.get("anchor_recall", 0.0)
        total_latency += res.get("latency_sec", 0.0)

    summary_table = []
    for arch, s in archetype_stats.items():
        cnt = s["count"]
        j_cnt = s["judged"]
        denom = j_cnt if j_cnt > 0 else (cnt if args.skip_judge else 0)
        summary_table.append({
            "archetype": arch,
            "cases": cnt,
            "completed": s["completed"],
            "answered": s["answered"],
            "refused": s["refused"],
            "judged": j_cnt,
            "quality_pass": s["passed"],
            "pass_rate_pct": round((s["passed"] / denom) * 100, 1) if denom else 0.0,
            "avg_anchor_recall": round((s["anchor_recall_sum"] / cnt) * 100, 1),
            "avg_faithfulness": round(s["faithfulness_sum"] / j_cnt, 2) if j_cnt else 0.0,
            "avg_relevance": round(s["relevance_sum"] / j_cnt, 2) if j_cnt else 0.0,
            "avg_latency_sec": round(s["latency_sum"] / cnt, 1),
        })

    overall_denom = total_judged if total_judged > 0 else (total_cases if args.skip_judge else 0)
    ans_denom = answerable_judged if answerable_judged > 0 else (answerable_cases if args.skip_judge else 0)
    neg_denom = negative_judged if negative_judged > 0 else (negative_cases if args.skip_judge else 0)
    total_errors = sum(judge_error_counts.values())
    total_pending = max(0, total_cases - total_judged - total_errors)
    is_complete = not interrupted_early and total_pending == 0 and total_errors == 0 and (total_judged == total_cases if not args.skip_judge else True)

    generation_provenance = (
        raw_results[0].get("generation_provenance")
        if raw_results and raw_results[0].get("generation_provenance")
        else {"legacy_unversioned": True}
    )
    report_generation_provenance = {
        "report_generated_at": benchmark_start_iso,
        "report_duration_sec": round(time.perf_counter() - benchmark_start_time, 2),
        "judge_model": JUDGE_MODEL if not args.skip_judge else None,
        "environment": get_environment_metadata(),
        "cli_args": {
            "limit": args.limit,
            "judge_only": args.judge_only,
            "resume_judge": args.resume_judge,
            "skip_judge": args.skip_judge,
            "cases": args.cases,
            "smoke": args.smoke,
            "output_raw": str(raw_results_path),
            "output_report": str(report_path),
        },
    }

    overall_summary = {
        "timestamp": benchmark_start_iso,
        "process_start_time": benchmark_start_iso,
        "benchmark_duration_sec": round(time.perf_counter() - benchmark_start_time, 2),
        "generation_provenance": generation_provenance,
        "report_generation_provenance": report_generation_provenance,
        "environment": get_environment_metadata(),
        "completed": is_complete,
        "status": "complete" if is_complete else "incomplete",
        "judge_model": JUDGE_MODEL,
        "total_test_cases": total_cases,
        "completed_cases": total_completed,
        "answered_cases": total_answered,
        "refused_cases": total_refused,
        "quality_pass_cases": total_passed,
        "completed_judgments": total_judged,
        "error_judgments": total_errors,
        "pending_cases": total_pending,
        "judged_cases": total_judged,
        "judge_errors": judge_error_counts,
        "overall_pass_rate_pct": round((total_passed / overall_denom) * 100, 1) if overall_denom else 0.0,
        "overall_avg_anchor_recall": round((total_recall / total_cases) * 100, 1) if total_cases else 0.0,
        "overall_avg_faithfulness": round(total_faithfulness / total_judged, 2) if total_judged else 0.0,
        "overall_avg_relevance": round(total_relevance / total_judged, 2) if total_judged else 0.0,
        "overall_avg_latency_sec": round(total_latency / total_cases, 1) if total_cases else 0.0,
        "answerable_accuracy": {
            "cases": answerable_cases,
            "completed": answerable_completed,
            "answered": answerable_answered,
            "refused": answerable_refused,
            "judged": answerable_judged,
            "quality_pass": answerable_passed,
            "pass_rate_pct": round((answerable_passed / ans_denom) * 100, 1) if ans_denom else 0.0,
        },
        "negative_guardrail_accuracy": {
            "cases": negative_cases,
            "completed": negative_completed,
            "answered": negative_answered,
            "refused": negative_refused,
            "judged": negative_judged,
            "quality_pass": negative_passed,
            "pass_rate_pct": round((negative_passed / neg_denom) * 100, 1) if neg_denom else 0.0,
        },
        "archetypes": summary_table,
        "detailed_results": raw_results,
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(overall_summary, f, ensure_ascii=False, indent=2)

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
            f"{row['pass_rate_pct']:>8.1f}% | "
            f"{row['avg_anchor_recall']:>9.1f}% | "
            f"{row['avg_faithfulness']:>8.2f} | "
            f"{row['avg_relevance']:>9.2f} | "
            f"{row['avg_latency_sec']:>6.1f}s"
        )
    print("-" * len(header))
    print(
        f"{'OVERALL AVERAGE':<22} | "
        f"{total_cases:<5} | "
        f"{total_answered:<4} | "
        f"{total_refused:<4} | "
        f"{total_judged:<6} | "
        f"{overall_summary['overall_pass_rate_pct']:>8.1f}% | "
        f"{overall_summary['overall_avg_anchor_recall']:>9.1f}% | "
        f"{overall_summary['overall_avg_faithfulness']:>8.2f} | "
        f"{overall_summary['overall_avg_relevance']:>9.2f} | "
        f"{overall_summary['overall_avg_latency_sec']:>6.1f}s"
    )
    print("=" * 90)
    print(f"Summary: Completed={total_completed}/{total_cases}, Errors={total_errors}, Pending={total_pending}")
    ans_pct = round((answerable_passed / ans_denom) * 100, 1) if ans_denom else 0.0
    neg_pct = round((negative_passed / neg_denom) * 100, 1) if neg_denom else 0.0
    print(f"Accuracy Breakdown:")
    print(f"  • Answerable Cases   : {answerable_passed}/{answerable_cases} ({ans_pct}%) [Answered: {answerable_answered}, Refused: {answerable_refused}]")
    print(f"  • Negative Guardrails: {negative_passed}/{negative_cases} ({neg_pct}%) [Refused (Correct): {negative_refused}, Answered (Hallucinated): {negative_answered}]")
    print(f"  • Status Overview    : Completed={total_completed}, Answered={total_answered}, Refused={total_refused}, Quality Pass={total_passed}")
    if any(judge_error_counts.values()):
        print(f"⚠️ Judge Errors: {judge_error_counts}")
    if not is_complete:
        print("⚠️ Report status: INCOMPLETE (not all cases received completed judgments)")
    print(f"\n📄 Full Report saved to: {report_path}")


if __name__ == "__main__":
    asyncio.run(main())
