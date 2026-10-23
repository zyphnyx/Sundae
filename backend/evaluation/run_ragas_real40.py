"""Ragas Real-World 40 Benchmark Evaluation Runner for Sundae.

Evaluates all 40 cases from real_world_golden_qa_40.json using Ragas 0.4.3
metrics: Faithfulness, Answer Relevancy, Context Precision, and Context Recall
powered by Gemini 3.5 Flash Lite with automatic API key rotation and BGE-M3 embeddings.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

# Prevent backend/evaluation directory from shadowing the 'datasets' package
script_dir = str(Path(__file__).resolve().parent)
if script_dir in sys.path:
    sys.path.remove(script_dir)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.append(str(BACKEND_DIR))

from evaluation.real40_integrity import (ROOT, PROTOCOL, METRICS, evaluate_case,
    fingerprint, indexed, summarize, validate_pair, writable_output, write_json)
from importlib.metadata import version
import hashlib

BGE_M3_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
BGE_M3_SNAPSHOT = Path.home() / ".cache" / "huggingface" / "hub" / "models--BAAI--bge-m3" / "snapshots" / BGE_M3_REVISION


def load_gemini_api_keys() -> list[str]:
    keys: list[str] = []
    p = os.getenv("GEMINI_API_KEY")
    if p and p.strip():
        keys.append(p.strip())
    b = os.getenv("GEMINI_API_KEY_BACKUP")
    if b and b.strip() and b.strip() not in keys:
        keys.append(b.strip())
    m = os.getenv("GEMINI_API_KEYS")
    if m:
        for k in m.split(","):
            clean = k.strip()
            if clean and clean not in keys:
                keys.append(clean)
    return keys


class RotatedAsyncClient:
    """Manages an AsyncOpenAI client with in-place API key rotation and retry pacing."""

    def __init__(self, keys: list[str], base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"):
        from openai import AsyncOpenAI
        if not keys:
            raise ValueError("No judge API key configured")
        self.keys = keys
        self.base_url = base_url
        self.current_idx = 0
        self.client = AsyncOpenAI(base_url=self.base_url, api_key=self.keys[0], timeout=60.0)

    def rotate(self):
        if len(self.keys) > 1:
            self.current_idx = (self.current_idx + 1) % len(self.keys)
            new_key = self.keys[self.current_idx]
            self.client.api_key = new_key
            print(f" [Rotated to Gemini API Key #{self.current_idx + 1}]", end="", flush=True)


async def evaluate_with_retry(fn, rotater: RotatedAsyncClient, max_attempts: int = 8, label: str = "") -> Any:
    last_exc = None
    for attempt in range(max_attempts):
        try:
            res = await fn()
            await asyncio.sleep(1.5)
            return res
        except Exception as exc:
            last_exc = exc
            err_msg = str(exc).lower()
            if any(term in err_msg for term in ("429", "resource_exhausted", "quota", "rate limit", "503", "incompleteoutput")):
                rotater.rotate()
                backoff = 10.0 if attempt >= len(rotater.keys) else 3.0
                await asyncio.sleep(backoff)
                continue
            if attempt < 2:
                await asyncio.sleep(2.0)
                continue
            raise
    raise last_exc


async def build_metrics(judge_model):
    from dotenv import load_dotenv
    from ragas.llms import llm_factory
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.metrics.collections import Faithfulness, AnswerRelevancy, ContextPrecisionWithReference, ContextRecall
    load_dotenv(BACKEND_DIR / ".env")
    rotater = RotatedAsyncClient(load_gemini_api_keys())
    llm = llm_factory(judge_model, client=rotater.client, max_tokens=4096)
    embeddings = HuggingFaceEmbeddings(model=str(BGE_M3_SNAPSHOT), device="cpu",
                                       local_files_only=True, normalize_embeddings=True)

    class RetriedMetric:
        def __init__(self, metric):
            self.metric = metric

        async def ascore(self, **kwargs):
            return await evaluate_with_retry(lambda: self.metric.ascore(**kwargs), rotater)

    return dict(zip(METRICS, map(RetriedMetric, (
        Faithfulness(llm=llm), AnswerRelevancy(llm=llm, embeddings=embeddings),
        ContextPrecisionWithReference(llm=llm), ContextRecall(llm=llm))))), rotater.client


async def run_evaluation(*, raw_path, dataset_path, output_path, judge_model="gemini-3.5-flash-lite",
                         resume=True, limit=None, dry_run=False, metrics=None, metric_version=None):
    output_path = writable_output(output_path)
    if output_path in {Path(raw_path).resolve(), Path(dataset_path).resolve()}:
        raise ValueError("Report cannot overwrite an input")
    raw_payload, dataset_payload = Path(raw_path).read_bytes(), Path(dataset_path).read_bytes()
    raw_by_id = indexed(json.loads(raw_payload))
    cases = json.loads(dataset_payload)
    indexed(cases)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        cases = cases[:limit]
    for case in cases:
        validate_pair(case, raw_by_id[case["id"]])
        from app.services.answer_outcome import outcome_from_record
        outcome_from_record(raw_by_id[case["id"]])
    if metric_version is None:
        metric_version = "dry-run" if dry_run else version("ragas")
    config = {"protocol": PROTOCOL, "judge_model": judge_model, "metric_version": metric_version,
              "embedding_revision": BGE_M3_REVISION, "thresholds": {"faithfulness": .7, "context_recall": .7},
              "dry_run": dry_run, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "outcome_contract_sha256": hashlib.sha256((BACKEND_DIR / "app/services/answer_outcome.py").read_bytes()).hexdigest(),
              "contracts_sha256": hashlib.sha256((Path(__file__).parent / "real40_integrity.py").read_bytes()).hexdigest()}
    cache_fp = fingerprint(hashlib.sha256(raw_payload).hexdigest(),
                           hashlib.sha256(dataset_payload).hexdigest(), config)
    previous = {}
    if resume and output_path.exists():
        saved = json.loads(output_path.read_text(encoding="utf-8"))
        if saved.get("fingerprint") == cache_fp:
            previous = indexed(saved.get("cases", []))
    client = None
    rows = []
    try:
        for case in cases:
            raw = raw_by_id[case["id"]]
            entry_fp = fingerprint(raw, case, config)
            old = previous.get(case["id"])
            if old and old.get("fingerprint") == entry_fp and not any(
                r.get("status") == "eval_error" for r in old.get("metrics", {}).values()
            ):
                row = old
            else:
                if (metrics is None and not dry_run and case["is_answerable"]
                        and raw.get("generated_answer", "").strip()
                        and outcome_from_record(raw).value != "SYSTEM_ERROR"):
                    metrics, client = await build_metrics(judge_model)
                row = await evaluate_case(case, raw, metrics or {}, dry_run=dry_run)
                row["fingerprint"] = entry_fp
            rows.append(row)
            report = {"protocol": PROTOCOL, "split": "development", "fingerprint": cache_fp,
                      "config": config, "timestamp": datetime.now(timezone.utc).isoformat(),
                      "planned_cases": len(cases), "completed_cases": len(rows),
                      "summary_complete": len(rows) == len(cases), "dry_run": dry_run,
                      **summarize(rows), "cases": rows}
            write_json(output_path, report)
        if not rows:
            raise ValueError("No cases selected")
        print(json.dumps({k: v for k, v in report.items() if k != "cases"}, ensure_ascii=False, indent=2))
        return report
    finally:
        if client is not None:
            await client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    folder = ROOT / "scratch/ragas-real-40-diagnostic"
    parser.add_argument("--raw", type=Path, default=folder / "raw-real-40-diagnostic.json")
    parser.add_argument("--dataset", type=Path, default=BACKEND_DIR / "evaluation/benchmarks/real_world_golden_qa_40.json")
    parser.add_argument("--output", type=Path, default=folder / "report-ragas-real-40-diagnostic.json")
    parser.add_argument("--judge-model", default="gemini-3.5-flash-lite")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true", help="Validate cached inputs; skip judge and embeddings")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_evaluation(raw_path=args.raw, dataset_path=args.dataset, output_path=args.output,
                              judge_model=args.judge_model, limit=args.limit, dry_run=args.dry_run,
                              resume=not args.no_resume))


if __name__ == "__main__":
    main()
