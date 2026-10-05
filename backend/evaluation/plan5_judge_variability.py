"""Three new judgments of fixed DEVELOPMENT outputs; never regenerates answers.

Original raw bytes remain immutable. This measurement cannot qualify a path;
its separate aggregate is one prerequisite to qualification.
"""
from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.benchmark_reliability import stable_fingerprint


async def measure(records, judge, *, pacing_seconds=4.5) -> dict[str, Any]:
    if not records or any((record.get("generation_provenance") or {}).get("split") != "dev" for record in records):
        raise ValueError("only explicitly identified development outputs may be measured")
    original = stable_fingerprint(records)
    rows = []
    for record in records:
        assessments = []
        for _ in range(3):
            assessments.append(await judge(deepcopy(record)))
            if pacing_seconds:
                await asyncio.sleep(pacing_seconds)
        completed = [item for item in assessments if item.get("judge_status") == "completed"]
        rows.append({"id": record["id"], "judgments": assessments,
            "completed": len(completed),
            "pass_verdict_agreement": len({item.get("passed") for item in completed}) == 1 if len(completed) == 3 else None,
            "faithfulness_range": max(item["faithfulness"] for item in completed) - min(item["faithfulness"] for item in completed) if len(completed) == 3 else None})
    if stable_fingerprint(records) != original:
        raise ValueError("original fixed outputs were modified")
    return {"split": "dev", "generation_rerun": False, "source_records_fingerprint": original,
        "fixed_dev_output_judgments": 3, "cases": len(records),
        "completed_judgments": sum(row["completed"] for row in rows),
        "all_judgments_complete": all(row["completed"] == 3 for row in rows),
        "cases_with_boolean_disagreement": sum(row["pass_verdict_agreement"] is False for row in rows),
        "private_results": rows, "qualification": "pending"}


async def _measure_with_sync_evaluator(
    records,
    evaluator: Callable[..., dict[str, Any]],
    client_factory: Callable[[], Any],
    *,
    pacing_seconds: float,
) -> dict[str, Any]:
    """Own one synchronous HTTP client while the async loop paces judgments."""
    with client_factory() as client:
        async def judge(record):
            return evaluator(record, client=client)

        return await measure(records, judge, pacing_seconds=pacing_seconds)


def main(
    argv: list[str] | None = None,
    *,
    evaluator: Callable[..., dict[str, Any]] | None = None,
    client_factory: Callable[[], Any] | None = None,
    judge_model: str | None = None,
    pacing_seconds: float = 4.5,
):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-dev-raw", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    aggregate_path = args.output.with_name(args.output.stem + "-aggregate.json")
    if args.output.exists() or aggregate_path.exists():
        parser.error("immutable output already exists")
    raw = args.private_dev_raw.read_bytes()
    original_raw_sha256 = hashlib.sha256(raw).hexdigest()
    if original_raw_sha256 != args.sha256:
        parser.error("fixed output artifact fingerprint mismatch")
    records = json.loads(raw)
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        parser.error("fixed development outputs must be a JSON array of objects")
    if len(records) != 33:
        parser.error("variability measurement requires exactly 33 development outputs")
    if any((record.get("generation_provenance") or {}).get("split") != "dev" for record in records):
        parser.error("only explicitly identified development outputs may be measured")

    if evaluator is None:
        from evaluation.run_archetype_benchmark import JUDGE_MODEL, evaluate_with_gemini
        evaluator = evaluate_with_gemini
        judge_model = judge_model or JUDGE_MODEL
    elif not judge_model:
        parser.error("an injected evaluator requires an explicit judge model")
    if client_factory is None:
        import httpx
        client_factory = httpx.Client

    result = asyncio.run(_measure_with_sync_evaluator(
        records,
        evaluator,
        client_factory,
        pacing_seconds=pacing_seconds,
    ))
    if args.private_dev_raw.read_bytes() != raw:
        parser.error("source output artifact changed during measurement")
    unresolved = result["cases_with_boolean_disagreement"]
    result.update({
        "source_raw_sha256": original_raw_sha256,
        "original_raw_sha256": original_raw_sha256,
        "fixed_output_fingerprint": result["source_records_fingerprint"],
        "independent_judge_model": judge_model,
        "unresolved_boolean_disagreements": unresolved,
        "boolean_disagreement_adjudication_status": (
            "pending" if unresolved else "not_required"
        ),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    aggregate = {key: value for key, value in result.items() if key != "private_results"}
    aggregate["artifact_fingerprint"] = hashlib.sha256(args.output.read_bytes()).hexdigest()
    aggregate_path.write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
