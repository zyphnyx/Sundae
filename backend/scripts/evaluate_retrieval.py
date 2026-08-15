"""Run a read-only retrieval coverage evaluation through the production planner.

The manifest supplies evidence expectations for an isolated evaluation corpus.
The command never inserts chat messages, updates documents, or writes to
Supabase; it only reads the corpus and invokes the shared retrieval path.

Examples (run from ``backend``)::

    python -m scripts.evaluate_retrieval \
        --manifest evaluation/retrieval_v1/manifest.example.json \
        --org-id <EVAL_ORG_UUID> \
        --bot-id <EVAL_BOT_UUID> \
        --mode smoke
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

from app.core.database import close_supabase, init_supabase
from app.services.query_orchestrator import plan_and_retrieve
from app.services.retrieval_evaluation import (
    RetrievalEvaluationCase,
    build_retrieval_report,
    evaluate_retrieval_case,
)

logger = logging.getLogger(__name__)

EXIT_PASS = 0
EXIT_FAILED = 1
EXIT_INVALID = 2
EXIT_INFRA = 3


def _load_manifest(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read retrieval manifest: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("retrieval manifest must be a JSON object")
    if payload.get("schema_version") != "1":
        raise ValueError("retrieval manifest schema_version must be '1'")
    if not str(payload.get("suite_name") or "").strip():
        raise ValueError("retrieval manifest suite_name is required")
    if not str(payload.get("suite_version") or "").strip():
        raise ValueError("retrieval manifest suite_version is required")
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("retrieval manifest cases must be a non-empty list")
    ids: set[str] = set()
    for raw in cases:
        if not isinstance(raw, dict):
            raise ValueError("retrieval manifest cases must be objects")
        case_id = str(raw.get("id") or "").strip()
        question = str(raw.get("question") or "").strip()
        if not case_id or not question:
            raise ValueError("each retrieval case requires id and question")
        if case_id in ids:
            raise ValueError(f"duplicate retrieval case id: {case_id}")
        ids.add(case_id)
    return payload


def _case_from_dict(raw: dict[str, Any]) -> RetrievalEvaluationCase:
    raw_locators = raw.get("expected_locators") or []
    locators: list[tuple[str, str]] = []
    for locator in raw_locators:
        if not isinstance(locator, dict):
            raise ValueError(f"case {raw['id']}: expected_locators must be objects")
        kind = str(locator.get("kind") or "").strip()
        ordinal = str(locator.get("ordinal") or "").strip()
        if not kind or not ordinal:
            raise ValueError(
                f"case {raw['id']}: locator requires kind and ordinal"
            )
        locators.append((kind, ordinal))
    return RetrievalEvaluationCase(
        case_id=str(raw["id"]),
        question=str(raw["question"]),
        expected_parent_ids=tuple(str(value) for value in raw.get("expected_parent_ids", ())),
        expected_child_ids=tuple(str(value) for value in raw.get("expected_child_ids", ())),
        expected_pages=tuple(int(value) for value in raw.get("expected_pages", ())),
        expected_text_fragments=tuple(
            str(value) for value in raw.get("expected_text_fragments", ())
        ),
        expected_locators=tuple(locators),
        expected_locator_status=(
            str(raw["expected_locator_status"])
            if raw.get("expected_locator_status") is not None
            else None
        ),
        expect_no_evidence=bool(raw.get("expect_no_evidence", False)),
        smoke=bool(raw.get("smoke", False)),
    )


def _render_markdown(report: Any) -> str:
    metrics = report.metrics
    lines = [
        f"# {report.suite_name} {report.suite_version}",
        "",
        f"- Mode: `{report.mode}`",
        f"- Passed: `{report.passed}`",
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    for key, value in metrics.items():
        lines.append(f"| {key} | {value} |")
    lines.extend(
        [
            "",
            "## Cases",
            "",
            "| Case | Passed | Returned parent recall | Candidate parent recall | Returned coverage | Candidate coverage | Path | Latency (s) |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    for case in report.cases:
        lines.append(
            "| {id} | {passed} | {parent} | {candidate_parent} | {coverage} | {candidate_coverage} | {path} | {latency:.4f} |".format(
                id=case.case_id,
                passed=case.passed,
                parent=case.relevant_parent_recall,
                candidate_parent=case.candidate_relevant_parent_recall,
                coverage=case.final_evidence_coverage,
                candidate_coverage=case.candidate_final_evidence_coverage,
                path=case.returned_path or "-",
                latency=case.latency_seconds,
            )
        )
    return "\n".join(lines) + "\n"


async def run(
    *,
    manifest_path: Path,
    organization_id: str,
    bot_id: str,
    mode: str,
    output: Path,
    retrieval_top_k: int,
    rerank_top_k: int,
    rollout_mode: str | None,
    rollout_percent: int | None,
) -> int:
    try:
        manifest = _load_manifest(manifest_path)
        all_cases = [_case_from_dict(raw) for raw in manifest["cases"]]
        cases = (
            [case for case in all_cases if case.smoke]
            if mode == "smoke"
            else all_cases
        )
        if not cases:
            raise ValueError("smoke mode requested but the manifest has no smoke cases")
    except (OSError, ValueError, TypeError) as exc:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {"passed": False, "error_type": "manifest_invalid", "error": str(exc)},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return EXIT_INVALID

    initialized = False
    try:
        await init_supabase()
        initialized = True
        results = []
        for index, case in enumerate(cases, start=1):
            logger.info("[%d/%d] %s", index, len(cases), case.case_id)
            planned = await plan_and_retrieve(
                user_query=case.question,
                organization_id=organization_id,
                bot_id=bot_id,
                load_history=False,
                retrieval_top_k=retrieval_top_k,
                rerank_top_k=rerank_top_k,
                rollout_mode=rollout_mode,
                rollout_percent=rollout_percent,
            )
            results.append(evaluate_retrieval_case(case, planned))

        report = build_retrieval_report(
            suite_name=str(manifest["suite_name"]),
            suite_version=str(manifest["suite_version"]),
            mode=mode,
            cases=results,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report.as_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        output.with_suffix(".md").write_text(
            _render_markdown(report),
            encoding="utf-8",
        )
        return EXIT_PASS if report.passed else EXIT_FAILED
    except Exception as exc:
        logger.exception("Retrieval evaluation failed")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {"passed": False, "error_type": "infrastructure_failure", "error": str(exc)},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return EXIT_INFRA
    finally:
        if initialized:
            await close_supabase()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sundae retrieval coverage evaluation")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--org-id", required=True)
    parser.add_argument("--bot-id", required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    parser.add_argument("--output", type=Path, default=Path("artifacts/retrieval-report.json"))
    parser.add_argument("--retrieval-top-k", type=int, default=10)
    parser.add_argument("--rerank-top-k", type=int, default=5)
    parser.add_argument("--rollout-mode", choices=("legacy", "candidate", "shadow"))
    parser.add_argument("--rollout-percent", type=int, choices=range(0, 101))
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = _parse_args()
    code = asyncio.run(
        run(
            manifest_path=args.manifest,
            organization_id=args.org_id,
            bot_id=args.bot_id,
            mode=args.mode,
            output=args.output,
            retrieval_top_k=args.retrieval_top_k,
            rerank_top_k=args.rerank_top_k,
            rollout_mode=args.rollout_mode,
            rollout_percent=args.rollout_percent,
        )
    )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
