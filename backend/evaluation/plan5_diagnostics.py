"""Read-only M1 classification and frozen development manifest helpers.

This tool requires explicit development provenance and never emits case text. Its outputs are
private diagnostic artifacts, never qualification evidence or production data.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.answer_outcome import AnswerOutcome, outcome_from_record, retry_metadata
from evaluation.benchmark_reliability import judged_quality_outcome


def development_labels(dataset: Sequence[Mapping[str, Any]]) -> dict[str, bool]:
    """Use declared labels or the frozen rubric's explicit negative case shape."""
    return {str(case["id"]): (case["answerable"] if type(case.get("answerable")) is bool else
            not (case.get("archetype") == "negative_guardrail" or case.get("expected_answer_shape") == "refusal"))
            for case in dataset}


def classify_development_records(records: Sequence[Mapping[str, Any]], labels: Mapping[str, bool] | None = None) -> dict[str, Any]:
    if not records or any((record.get("generation_provenance") or {}).get("split") != "dev" for record in records):
        raise ValueError("M1 requires explicitly identified development records only")
    counts: Counter[str] = Counter()
    quality_passes = 0
    retry_attempts = 0
    retry_recovered_attempts = 0
    retry_reasons: Counter[str] = Counter()
    for original in records:
        record = dict(original)
        if labels is not None:
            if str(record.get("id")) not in labels:
                raise ValueError("raw case does not belong to the frozen development dataset")
            record["answerable"] = labels[str(record["id"])]
        if type(record.get("answerable")) is not bool:
            raise ValueError("M1 requires an explicit answerable/negative label")
        outcome = outcome_from_record(record)
        answerable = record["answerable"]
        quality = judged_quality_outcome(judge_status=record.get("judge_status"),
            independent_passed=record.get("passed") is True, answered=outcome.answered,
            refused=outcome.refused, answerable=answerable,
            system_error=outcome is AnswerOutcome.SYSTEM_ERROR)
        quality_passes += int(quality is True)
        if outcome is AnswerOutcome.SYSTEM_ERROR:
            bucket = "unrecovered_operational_error"
        elif answerable and outcome.answered and quality:
            bucket = "answerable_judge_passing_answer"
        elif answerable and outcome.answered:
            bucket = "answerable_judge_failing_or_pending_answer"
        elif answerable and outcome.refused:
            reason = record.get("rejection_reason") or "no_reason"
            if reason == "no_reason" and record.get("retrieved_context_count") == 0:
                reason = "empty_context"
            bucket = "answerable_refusal:" + str(reason)
        elif not answerable and outcome.answered:
            bucket = "negative_answered"
        elif not answerable and outcome.refused and quality:
            bucket = "negative_judge_passing_refusal"
        else:
            bucket = ("answerable:" if answerable else "negative:") + outcome.value
        counts[bucket] += 1
        retry = retry_metadata(record.get("generation_trace") or {})
        retry_attempts += retry["attempts"]
        retry_recovered_attempts += retry["recovered_attempts"]
        reasons = retry.get("reasons") or ({retry["reason"] or "unspecified": retry["attempts"]} if retry["attempts"] else {})
        retry_reasons.update(reasons)
    return {"classification": "diagnostic_only", "generation_rerun": False,
            "total_cases": len(records), "buckets": dict(sorted(counts.items())),
            "quality_passes_after_error_exclusion": quality_passes,
            "retry_attempts": retry_attempts,
            "retry_recovered_attempts": retry_recovered_attempts,
            "retry_recovery_rate_pct": round(100 * retry_recovered_attempts / retry_attempts, 1) if retry_attempts else None,
            "retry_reasons": dict(sorted(retry_reasons.items())), "qualification": "pending"}


def freeze_development(dataset: Path, archetypes: Path, corpus: Path, *, corpus_count: int = 6, runtime_manifest: Path | None = None) -> dict[str, Any]:
    master = json.loads(dataset.read_text(encoding="utf-8"))
    stratum = json.loads(archetypes.read_text(encoding="utf-8"))
    master_ids = [item["id"] for item in master]
    archetype_ids = [item["id"] for item in stratum]
    if len(master_ids) != 33 or len(set(master_ids)) != 33 or len(archetype_ids) != 23 or len(set(archetype_ids)) != 23:
        raise ValueError("development contract requires unique 33 master and 23 archetype cases")
    if not set(archetype_ids).issubset(master_ids):
        raise ValueError("archetype stratum must be inside the master dataset")
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    documents = {path.name: digest(path) for path in sorted(corpus.glob("*.pdf"))}
    if len(documents) != corpus_count:
        raise ValueError("the approved corpus count differs from the explicit pin")
    result = {"split": "dev", "master_sha256": digest(dataset), "master_cases": 33,
            "archetype_sha256": digest(archetypes), "archetype_cases": 23,
            "archetype_case_ids": archetype_ids, "corpus_files": documents,
            "labels": development_labels(master),
            "rubric_version": "PLAN5-original-judgments-preserved", "qualification": "pending"}
    if runtime_manifest is not None:
        runtime = json.loads(runtime_manifest.read_text(encoding="utf-8"))
        if runtime.get("corpus_contract") != "full_authorized_development_bot" or not runtime.get("active_corpus_fingerprint"):
            raise ValueError("full authorized runtime corpus capture is required")
        result.update({"runtime_manifest_sha256": digest(runtime_manifest),
            "active_corpus_fingerprint": runtime["active_corpus_fingerprint"],
            "authorized_corpus_documents": runtime["corpus_documents"],
            "corpus_contract": runtime["corpus_contract"],
            "local_corpus_files_are_reference_inventory_only": True})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    diagnostic = sub.add_parser("m1")
    diagnostic.add_argument("--private-dev-raw", required=True, type=Path)
    diagnostic.add_argument("--dataset", type=Path, required=True)
    freeze = sub.add_parser("freeze-dev")
    freeze.add_argument("--dataset", required=True, type=Path)
    freeze.add_argument("--archetypes", required=True, type=Path)
    freeze.add_argument("--corpus", required=True, type=Path)
    freeze.add_argument("--corpus-count", type=int, default=6)
    freeze.add_argument("--runtime-manifest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("immutable output already exists; choose a new path")
    if args.mode == "m1":
        records = json.loads(args.private_dev_raw.read_text(encoding="utf-8"))
        output = classify_development_records(records, development_labels(json.loads(args.dataset.read_text(encoding="utf-8"))))
        output["original_raw_sha256"] = hashlib.sha256(args.private_dev_raw.read_bytes()).hexdigest()
        output["classification_dataset_sha256"] = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    else:
        output = freeze_development(args.dataset, args.archetypes, args.corpus, corpus_count=args.corpus_count, runtime_manifest=args.runtime_manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
