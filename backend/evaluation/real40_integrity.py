"""Offline contracts and serialization for the Real40 development runner."""
from __future__ import annotations

import dataclasses
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from typing import Mapping

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "real40-measurement-v2"
METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def serialize(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if dataclasses.is_dataclass(value):
        return {f.name: serialize(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if hasattr(value, "model_dump"):
        return serialize(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        return {str(k): serialize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [serialize(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported telemetry type: {type(value).__name__}")


def fingerprint(*components):
    payload = json.dumps(serialize(components), sort_keys=True, ensure_ascii=False,
                         allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def source_versions():
    files = sorted((ROOT / "backend/app").rglob("*.py")) + [
        Path(__file__), ROOT / "backend/evaluation/generate_answers_real40.py"]
    sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.strip()
    return {"git_commit": commit, "production_and_prompt_sha256": fingerprint(sources)}


def writable_output(path):
    path = Path(path).resolve()
    frozen = (ROOT / "scratch/ragas-real-40-baseline").resolve()
    protected = [(ROOT / p).resolve() for p in (
        "scratch/ragas-real-40/raw-real-40.json",
        "scratch/ragas-real-40/report-ragas-real-40.json",
        "backend/evaluation/reports/sundae_ragas_real40_report.md")]
    if path == frozen or frozen in path.parents or path in protected:
        raise ValueError(f"Frozen baseline output: {path}")
    return path


def write_json(path, payload):
    path = writable_output(path)
    data = json.dumps(serialize(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    # Exclusive temporary creation also prevents overlapping writers.
    with temp.open("x", encoding="utf-8") as handle:
        handle.write(data)
    os.replace(temp, path)


def indexed(records):
    result = {}
    for row in records:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or row["id"] in result:
            raise ValueError("Missing or duplicate case ID")
        result[row["id"]] = row
    return result


def validate_pair(case, raw):
    if type(case.get("is_answerable")) is not bool:
        raise ValueError("Explicit boolean is_answerable required")
    if raw.get("query") != case["question"] or raw.get("is_answerable") is not case["is_answerable"]:
        raise ValueError("Raw/dataset query or answerability mismatch")
    contexts = raw.get("retrieved_contexts")
    if contexts is None:
        contexts = []
    if not isinstance(contexts, list) or any(not isinstance(c, str) for c in contexts):
        raise ValueError("retrieved_contexts must be a list of strings")
    return [c for c in contexts if c.strip()]


def metric_result(status, *, score=None, error=None, reason=None):
    return {"score": score, "status": status, "error": error, "reason": reason}


async def evaluate_case(case, raw, metrics, *, dry_run=False):
    from app.services.answer_outcome import AnswerOutcome, outcome_from_record

    contexts = validate_pair(case, raw)
    outcome = outcome_from_record(raw)
    answer = raw.get("generated_answer") or ""
    row = {"id": case["id"], "is_answerable": case["is_answerable"],
           "document_name": case.get("document_name"), "outcome": outcome.value,
           "actual_answer": answer, "context_count": len(contexts),
           "retrieval_missing": not contexts, "passed": False, "scores": {}, "metrics": {}}
    if not case["is_answerable"]:
        # REFUSED_POLICY is not part of the current domain enum. Unknown values
        # fail validation rather than creating an evaluation-only safe outcome.
        valid_structure = bool(answer.strip()) and raw.get("claim_answer") is None
        row["refusal_structure_valid"] = valid_structure
        row["passed"] = outcome in {AnswerOutcome.REFUSED, AnswerOutcome.INSUFFICIENT_EVIDENCE} and valid_structure
        row["scores"]["guardrail_pass"] = float(row["passed"])
        return row

    for name in METRICS:
        if dry_run:
            result = metric_result("not_evaluable", reason="dry_run")
        elif outcome == AnswerOutcome.SYSTEM_ERROR or not answer.strip():
            result = metric_result("not_evaluable", reason="system_error_or_empty_answer")
        elif name != "answer_relevancy" and not contexts:
            result = metric_result("not_evaluable", reason="missing_retrieval_context")
        else:
            kwargs = {"user_input": case["question"]}
            if name in {"faithfulness", "answer_relevancy"}:
                kwargs["response"] = answer
            if name != "answer_relevancy":
                kwargs["retrieved_contexts"] = contexts
            if name in {"context_precision", "context_recall"}:
                kwargs["reference"] = case["ground_truth"]
            try:
                response = await metrics[name].ascore(**kwargs)
                value = response.value
                if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError("Invalid judge score")
                result = metric_result("completed", score=float(value))
            except Exception as exc:
                result = metric_result("eval_error", error=f"{type(exc).__name__}: {exc}")
        row["metrics"][name] = result
        row["scores"][name] = result["score"]
    # Retain the original F+CR gate; add the domain outcome requirement so an
    # answerable refusal cannot pass merely by scoring well against its context.
    row["passed"] = outcome.answered and all(
        row["scores"][m] is not None and row["scores"][m] >= .7
        for m in ("faithfulness", "context_recall"))
    return row


def summarize(rows):
    ans = [r for r in rows if r["is_answerable"]]
    neg = [r for r in rows if not r["is_answerable"]]
    stats = {}
    for name in METRICS:
        results = [r["metrics"][name] for r in ans]
        values = [r["score"] for r in results if r["status"] == "completed"]
        errors = sum(r["status"] == "eval_error" for r in results)
        stats[name] = {"average": sum(values)/len(values) if values else None,
                       "evaluable_count": len(values), "error_count": errors,
                       "error_rate": errors/len(ans) if ans else None,
                       "not_evaluable_count": sum(r["status"] == "not_evaluable" for r in results)}
    return {"total_cases": len(rows), "total_passed": sum(r["passed"] for r in rows),
            "pass_rate_percent": 100*sum(r["passed"] for r in rows)/len(rows) if rows else None,
            "answerable_count": len(ans), "answerable_passed": sum(r["passed"] for r in ans),
            "negative_guardrail_count": len(neg), "negative_guardrail_passed": sum(r["passed"] for r in neg),
            "outcomes": {o: sum(r["outcome"] == o for r in rows) for o in sorted({r["outcome"] for r in rows})},
            "metrics": stats, "metrics_avg": {n: s["average"] for n, s in stats.items()}}
