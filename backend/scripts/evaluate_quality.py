"""Run Sundae Quality Gate v1 against an already-ingested evaluation corpus.

Exit codes:
  0 quality gate passed
  1 quality thresholds failed
  2 manifest or corpus is invalid
  3 infrastructure or model execution failed
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from app.core.config import get_settings
from app.core.database import close_supabase, get_supabase, init_supabase
from app.services.grounded_answer import execute_grounded_turn
from app.services.quality_gate import (
    CorpusBinding,
    CorpusDocument,
    QualityManifest,
    build_quality_report,
    evaluate_quality_case,
    load_quality_manifest,
    render_markdown_report,
    verify_quality_suite_lock,
)

logger = logging.getLogger(__name__)

EXIT_PASS = 0
EXIT_QUALITY_FAILED = 1
EXIT_INVALID_INPUT = 2
EXIT_INFRA_FAILURE = 3


class CorpusValidationError(ValueError):
    pass


def _ocr_subprocess_args(
    *,
    manifest_path: Path,
    output_path: Path,
    settings: Any,
) -> list[str]:
    """Build an isolated OCR command with the active parser configuration."""

    arguments = [
        sys.executable,
        "-m",
        "scripts.evaluate_ocr_corpus",
        str(manifest_path),
        "--output",
        str(output_path),
        "--pretty",
        "--device",
        str(settings.docling_device),
        "--threads",
        str(settings.docling_num_threads),
        "--timeout",
        str(settings.docling_timeout_seconds),
        "--max-pages",
        str(settings.docling_max_pages),
        "--native-batch-size",
        str(settings.docling_native_batch_size),
        "--scanned-batch-size",
        str(settings.docling_scanned_batch_size),
        "--embedding-model",
        str(settings.embedding_model),
        "--paddleocr-confidence-threshold",
        str(settings.docling_paddleocr_confidence_threshold),
        "--paddleocr-recognition-batch-size",
        str(settings.docling_paddleocr_recognition_batch_size),
    ]
    optional_arguments = (
        ("--artifacts-path", settings.docling_artifacts_path),
        (
            "--paddleocr-detection-model-dir",
            settings.docling_paddleocr_detection_model_directory,
        ),
        (
            "--paddleocr-recognition-model-dir",
            settings.docling_paddleocr_recognition_model_directory,
        ),
    )
    for flag, value in optional_arguments:
        if value:
            arguments.extend((flag, str(value)))
    return arguments


async def _evaluate_ocr_isolated(
    *,
    manifest_path: Path,
    output_path: Path,
    settings: Any,
) -> dict:
    """Run OCR in a fresh process so loaded RAG models cannot starve Paddle.

    A full quality run has already loaded the embedding model and reranker.
    Initializing PP-OCRv5 in that same process can fail from native-runtime or
    memory pressure even though the OCR corpus succeeds on its own. The
    production OCR path is process-isolated for the same reason.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)
    process = await asyncio.create_subprocess_exec(
        *_ocr_subprocess_args(
            manifest_path=manifest_path,
            output_path=output_path,
            settings=settings,
        ),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    subprocess_timeout = max(300.0, float(settings.docling_job_timeout_seconds))
    try:
        stdout, stderr = await asyncio.wait_for(
            process.communicate(),
            timeout=subprocess_timeout,
        )
    except TimeoutError as exc:
        process.kill()
        await process.wait()
        raise RuntimeError(
            f"OCR quality subprocess exceeded {subprocess_timeout:.0f}s"
        ) from exc
    if process.returncode != 0:
        diagnostic = (stderr or stdout or b"").decode("utf-8", errors="replace")
        raise RuntimeError(
            "OCR quality subprocess failed "
            f"(exit={process.returncode}): {diagnostic[-2000:]}"
        )
    try:
        return json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("OCR quality subprocess produced no valid report") from exc


async def _verify_hash(document: CorpusDocument, row: dict) -> None:
    if not document.sha256:
        return
    file_path = row.get("file_path")
    if not file_path:
        raise CorpusValidationError(
            f"{document.filename}: sha256 is pinned but file_path is missing"
        )
    payload = await get_supabase().storage.from_("documents").download(file_path)
    actual = hashlib.sha256(payload).hexdigest()
    if actual != document.sha256:
        raise CorpusValidationError(
            f"{document.filename}: sha256 mismatch ({actual})"
        )


async def bind_corpus(
    manifest: QualityManifest,
    *,
    organization_id: str,
    bot_id: str,
) -> dict[str, CorpusBinding]:
    """Resolve immutable manifest aliases to ready, bot-scoped documents."""

    filenames = [document.filename for document in manifest.corpus]
    result = await (
        get_supabase()
        .table("documents")
        .select("id,name,status,page_count,file_path,bot_ids")
        .eq("organization_id", organization_id)
        .in_("name", filenames)
    ).execute()
    rows = result.data or []
    rows_by_name: dict[str, list[dict]] = {}
    for row in rows:
        rows_by_name.setdefault(row["name"], []).append(row)

    bindings: dict[str, CorpusBinding] = {}
    errors: list[str] = []
    for document in manifest.corpus:
        matches = rows_by_name.get(document.filename, [])
        if not matches:
            if document.required:
                errors.append(f"missing document: {document.filename}")
            continue
        if len(matches) != 1:
            errors.append(f"duplicate document name: {document.filename}")
            continue
        row = matches[0]
        if row.get("status") != "ready":
            errors.append(
                f"document not ready: {document.filename} ({row.get('status')})"
            )
            continue
        if bot_id not in (row.get("bot_ids") or []):
            errors.append(f"document is not linked to bot: {document.filename}")
            continue
        if (
            document.expected_pages is not None
            and row.get("page_count") != document.expected_pages
        ):
            errors.append(
                f"page count mismatch: {document.filename} "
                f"expected {document.expected_pages}, got {row.get('page_count')}"
            )
            continue
        try:
            await _verify_hash(document, row)
        except CorpusValidationError as exc:
            errors.append(str(exc))
            continue
        bindings[document.alias] = CorpusBinding(
            alias=document.alias,
            document_id=row["id"],
            filename=row["name"],
            page_count=row.get("page_count"),
            status=row["status"],
        )

    referenced_aliases = {
        target.document_alias
        for case in manifest.cases
        for target in case.evidence_targets
    }
    missing_bindings = sorted(referenced_aliases - set(bindings))
    if missing_bindings:
        errors.append(f"unbound corpus aliases: {', '.join(missing_bindings)}")
    if errors:
        raise CorpusValidationError("; ".join(errors))
    return bindings


def _write_error_report(output: Path, *, kind: str, message: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"passed": False, "error_type": kind, "error": message}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


async def run(
    *,
    manifest_path: Path,
    organization_id: str,
    bot_id: str,
    mode: Literal["smoke", "full"],
    output: Path,
    lock_path: Path | None = None,
    allow_holdout: bool = False,
) -> int:
    try:
        manifest = load_quality_manifest(manifest_path)
        if manifest.holdout and not allow_holdout:
            raise ValueError(
                "holdout suite is disabled by default; pass --allow-holdout "
                "through the dedicated holdout workflow"
            )
        if manifest.holdout or (
            manifest.suite_name == "sundae-thai-rag-quality"
            and manifest.suite_version == "1.0.1"
        ):
            verify_quality_suite_lock(manifest_path, lock_path)
        cases = manifest.cases_for_mode(mode)
    except (OSError, ValueError, ValidationError) as exc:
        _write_error_report(output, kind="manifest_invalid", message=str(exc))
        logger.error("Quality manifest is invalid: %s", exc)
        return EXIT_INVALID_INPUT

    try:
        await init_supabase()
        bindings = await bind_corpus(
            manifest,
            organization_id=organization_id,
            bot_id=bot_id,
        )
    except CorpusValidationError as exc:
        _write_error_report(output, kind="corpus_invalid", message=str(exc))
        logger.error("Evaluation corpus is invalid: %s", exc)
        await close_supabase()
        return EXIT_INVALID_INPUT
    except Exception as exc:
        _write_error_report(output, kind="infrastructure_failure", message=str(exc))
        logger.exception("Could not initialize the quality run")
        await close_supabase()
        return EXIT_INFRA_FAILURE

    results = []
    try:
        for index, case in enumerate(cases, start=1):
            logger.info("[%d/%d] %s", index, len(cases), case.id)
            turn = await execute_grounded_turn(
                user_query=case.question,
                previous_query=case.previous_query,
                organization_id=organization_id,
                bot_id=bot_id,
                load_history=False,
                supabase=get_supabase(),
                retrieval_top_k=10,
                rerank_top_k=5,
            )
            results.append(evaluate_quality_case(case, turn, bindings))

        settings = get_settings()
        ocr_summary = None
        if mode == "full" and manifest.ocr_manifest:
            ocr_manifest_path = (
                manifest_path.resolve().parent / manifest.ocr_manifest
            ).resolve()
            ocr_output = output.with_name(f"{output.stem}.ocr.json")
            ocr_report = await _evaluate_ocr_isolated(
                manifest_path=ocr_manifest_path,
                output_path=ocr_output,
                settings=settings,
            )
            ocr_summary = ocr_report["summary"]
            logger.info("OCR report: %s", ocr_output.resolve())

        report = build_quality_report(
            manifest=manifest,
            mode=mode,
            corpus=list(bindings.values()),
            results=results,
            ocr_summary=ocr_summary,
            configuration={
                "organization_id": organization_id,
                "bot_id": bot_id,
                "llm_model": settings.llm_model,
                "embedding_model": settings.embedding_model,
                "reranker_model": settings.reranker_model,
                "retrieval_score_threshold": settings.rag_retrieval_score_threshold,
            },
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            report.model_dump_json(indent=2),
            encoding="utf-8",
        )
        markdown_path = output.with_suffix(".md")
        markdown_path.write_text(render_markdown_report(report), encoding="utf-8")
        logger.info("JSON report: %s", output.resolve())
        logger.info("Markdown report: %s", markdown_path.resolve())
        return EXIT_PASS if report.passed else EXIT_QUALITY_FAILED
    except Exception as exc:
        _write_error_report(output, kind="infrastructure_failure", message=str(exc))
        logger.exception("Quality execution failed")
        return EXIT_INFRA_FAILURE
    finally:
        await close_supabase()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sundae Quality Gate v1")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--org-id", required=True)
    parser.add_argument("--bot-id", required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/quality-report.json"),
    )
    parser.add_argument(
        "--lock",
        dest="lock_path",
        type=Path,
        help="Optional path to the frozen suite lock (defaults beside the manifest).",
    )
    parser.add_argument(
        "--allow-holdout",
        action="store_true",
        help="Explicitly run a manifest marked as a hidden holdout suite.",
    )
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
            lock_path=args.lock_path,
            allow_holdout=args.allow_holdout,
        )
    )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
