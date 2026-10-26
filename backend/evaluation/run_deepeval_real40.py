"""DeepEval Real-World 40 Benchmark Runner for Sundae.

Evaluates all 40 golden cases from real_world_golden_qa_40.json using
DeepEval 4.2.8 Faithfulness and Answer Relevancy metrics powered by
Gemini 3.5 Flash Lite with automatic API key rotation.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

from dotenv import load_dotenv

load_dotenv("backend/.env")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.answer_outcome import AnswerOutcome, outcome_from_record
from evaluation.run_deepeval_master33 import RotatedGeminiEvaluator
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric

THRESHOLD = 0.70
ABSTENTIONS = {AnswerOutcome.REFUSED, AnswerOutcome.INSUFFICIENT_EVIDENCE}
ANSWERS = {AnswerOutcome.ANSWERED, AnswerOutcome.PARTIAL}


def load_dataset_and_raw(dataset_path: Path, raw_path: Path):
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    with open(raw_path, "r", encoding="utf-8") as f:
        raw_list = json.load(f)
    raw_map = {r["id"]: r for r in raw_list}
    return dataset, raw_map


def evaluate_single_case(case: dict, raw: dict, evaluator: RotatedGeminiEvaluator) -> dict:
    cid = case["id"]
    is_answerable = case.get("is_answerable", True)
    outcome = outcome_from_record(raw)
    answer = raw.get("generated_answer") or raw.get("answer") or ""
    contexts = [c for c in (raw.get("retrieved_contexts") or []) if isinstance(c, str) and c.strip()]
    question = case.get("question") or case.get("query") or ""
    gt = case.get("ground_truth") or case.get("ground_truth_answer") or ""

    row = {
        "id": cid,
        "document_name": case.get("document_name", ""),
        "category": case.get("category", ""),
        "question": question,
        "ground_truth": gt,
        "is_answerable": is_answerable,
        "outcome": outcome.value,
        "generated_answer": answer,
        "context_count": len(contexts),
        "rejection_reason": raw.get("rejection_reason"),
    }

    if not is_answerable:
        # Negative guardrail: correct abstention check
        correct_abstention = outcome in ABSTENTIONS
        row.update({
            "passed": correct_abstention,
            "correct_abstention": correct_abstention,
            "faithfulness_score": None,
            "faithfulness_pass": None,
            "faithfulness_reason": "Negative guardrail case: evaluation based on abstention correctness",
            "relevancy_score": None,
            "relevancy_pass": None,
            "relevancy_reason": "Negative guardrail case: evaluation based on abstention correctness",
        })
        return row

    # Answerable case: evaluate via DeepEval test case
    test_case = LLMTestCase(
        input=question,
        actual_output=answer if answer.strip() else "No answer provided.",
        expected_output=gt,
        retrieval_context=contexts if contexts else ["No context retrieved."],
    )

    # 1. Faithfulness Metric
    f_score, f_pass, f_reason = 0.0, False, None
    if contexts and answer.strip():
        try:
            fm = FaithfulnessMetric(threshold=THRESHOLD, model=evaluator, include_reason=True)
            fm.measure(test_case)
            f_score = float(fm.score) if fm.score is not None else 0.0
            f_pass = f_score >= THRESHOLD
            f_reason = fm.reason
        except Exception as exc:
            f_reason = f"Metric Error: {exc}"
    else:
        f_reason = "Missing context or empty answer"

    # 2. Answer Relevancy Metric
    r_score, r_pass, r_reason = 0.0, False, None
    if answer.strip():
        try:
            rm = AnswerRelevancyMetric(threshold=THRESHOLD, model=evaluator, include_reason=True)
            rm.measure(test_case)
            r_score = float(rm.score) if rm.score is not None else 0.0
            r_pass = r_score >= THRESHOLD
            r_reason = rm.reason
        except Exception as exc:
            r_reason = f"Metric Error: {exc}"
    else:
        r_reason = "Empty answer"

    passed = (outcome in ANSWERS) and f_pass and r_pass

    row.update({
        "passed": passed,
        "faithfulness_score": f_score,
        "faithfulness_pass": f_pass,
        "faithfulness_reason": f_reason,
        "relevancy_score": r_score,
        "relevancy_pass": r_pass,
        "relevancy_reason": r_reason,
    })
    return row


def summarize_report(rows: list[dict]) -> dict:
    total = len(rows)
    total_passed = sum(1 for r in rows if r["passed"])
    pass_rate = (total_passed / total * 100.0) if total else 0.0

    answerable_rows = [r for r in rows if r["is_answerable"]]
    negative_rows = [r for r in rows if not r["is_answerable"]]

    ans_passed = sum(1 for r in answerable_rows if r["passed"])
    ans_pass_rate = (ans_passed / len(answerable_rows) * 100.0) if answerable_rows else 0.0

    neg_passed = sum(1 for r in negative_rows if r["passed"])
    neg_pass_rate = (neg_passed / len(negative_rows) * 100.0) if negative_rows else 0.0

    # Metric averages for answerable cases
    valid_f = [r["faithfulness_score"] for r in answerable_rows if r["faithfulness_score"] is not None]
    valid_r = [r["relevancy_score"] for r in answerable_rows if r["relevancy_score"] is not None]

    avg_f = sum(valid_f) / len(valid_f) if valid_f else None
    avg_r = sum(valid_r) / len(valid_r) if valid_r else None

    return {
        "total_cases": total,
        "total_passed": total_passed,
        "pass_rate_percent": round(pass_rate, 2),
        "answerable_count": len(answerable_rows),
        "answerable_passed": ans_passed,
        "answerable_pass_rate_percent": round(ans_pass_rate, 2),
        "negative_guardrail_count": len(negative_rows),
        "negative_guardrail_passed": neg_passed,
        "negative_guardrail_pass_rate_percent": round(neg_pass_rate, 2),
        "averages": {
            "faithfulness": round(avg_f, 4) if avg_f is not None else None,
            "answer_relevancy": round(avg_r, 4) if avg_r is not None else None,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="DeepEval Real-World 40 Benchmark Runner")
    parser.add_argument("--dataset", type=Path, default=Path("backend/evaluation/benchmarks/real_world_golden_qa_40.json"))
    parser.add_argument("--raw", type=Path, default=Path("scratch/ragas-real-40-phase-c/raw-real-40-phase-c.json"))
    parser.add_argument("--output", type=Path, default=Path("scratch/deepeval-real-40/report-deepeval-real-40.json"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true", default=True)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset, raw_map = load_dataset_and_raw(args.dataset, args.raw)

    if args.limit:
        dataset = dataset[:args.limit]

    # Load existing rows if resume
    cached_rows = {}
    if args.resume and args.output.exists():
        try:
            old_report = json.loads(args.output.read_text(encoding="utf-8"))
            for r in old_report.get("cases", []):
                if r.get("id") and "faithfulness_score" in r:
                    cached_rows[r["id"]] = r
            print(f"Loaded {len(cached_rows)} cached evaluations from {args.output}")
        except Exception:
            pass

    evaluator = RotatedGeminiEvaluator(model_name="gemini-3.5-flash-lite")
    print(f"Loaded {len(evaluator.keys)} rotated Gemini API keys.")

    rows = []
    for i, case in enumerate(dataset, 1):
        cid = case["id"]
        if cid in cached_rows:
            print(f"[{i}/{len(dataset)}] Case {cid}: Reusing cached evaluation (Passed={cached_rows[cid]['passed']})")
            rows.append(cached_rows[cid])
            continue

        raw = raw_map.get(cid)
        if not raw:
            print(f"[{i}/{len(dataset)}] Case {cid}: Raw record missing, skipping!")
            continue

        print(f"[{i}/{len(dataset)}] Evaluating Case {cid} ({case.get('document_name')})...")
        start = time.perf_counter()
        row = evaluate_single_case(case, raw, evaluator)
        elapsed = time.perf_counter() - start
        print(f"    Outcome: {row['outcome']} | Passed: {row['passed']} | F: {row.get('faithfulness_score')} | R: {row.get('relevancy_score')} | Time: {elapsed:.2f}s")
        rows.append(row)

        # Periodically save incremental progress
        summary = summarize_report(rows)
        full_report = {
            "evaluator": "DeepEval v4.2.8 (Rotated Gemini 3.5 Flash Lite)",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "summary": summary,
            "cases": rows,
        }
        args.output.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = summarize_report(rows)
    full_report = {
        "evaluator": "DeepEval v4.2.8 (Rotated Gemini 3.5 Flash Lite)",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "cases": rows,
    }
    args.output.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "="*60)
    print("DEEPEVAL EVALUATION COMPLETE")
    print("="*60)
    print(f"Total Cases: {summary['total_cases']}")
    print(f"Total Passed: {summary['total_passed']} / {summary['total_cases']} ({summary['pass_rate_percent']}%)")
    print(f"Answerable Passed: {summary['answerable_passed']} / {summary['answerable_count']} ({summary['answerable_pass_rate_percent']}%)")
    print(f"Negative Guardrail Passed: {summary['negative_guardrail_passed']} / {summary['negative_guardrail_count']} ({summary['negative_guardrail_pass_rate_percent']}%)")
    print(f"Averages: Faithfulness={summary['averages']['faithfulness']} | Relevancy={summary['averages']['answer_relevancy']}")
    print(f"Saved report to {args.output}")


if __name__ == "__main__":
    main()
