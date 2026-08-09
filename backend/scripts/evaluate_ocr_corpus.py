"""Offline corpus evaluator for Sundae's canonical Docling parser.

The evaluator intentionally does not initialize Supabase or any other service.
Docling and tokenizer imports are lazy, and Hugging Face is forced into offline
mode so a run either uses local artifacts or fails with a machine-readable
error.

Directory usage (ground truth files mirror the input tree with ``.txt``):

    cd backend
    python -m scripts.evaluate_ocr_corpus ./ocr-corpus \
        --ground-truth-dir ./ocr-ground-truth --output ./ocr-report.json

Manifest usage (paths are relative to the manifest):

    {
      "documents": [
        {
          "id": "thai-policy-scan",
          "path": "documents/policy.pdf",
          "ground_truth": "ground-truth/policy.txt",
          "expected_page_count": 12
        }
      ]
    }

    python -m scripts.evaluate_ocr_corpus ./ocr-manifest.json --pretty

The emitted JSON excludes extracted text and ground-truth content. Character
error rate (CER) is calculated from NFC-normalized text after collapsing runs
of whitespace. The prediction prefers ``ParsedDocument.canonical_text``: the
source-order Docling Markdown without HybridChunker context duplication. Older
parser results fall back to structured retrieval segments and report that fact
in ``cer_prediction_source``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
SUPPORTED_EXTENSIONS = frozenset(
    {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
)
CER_NORMALIZATION = "unicode_nfc_collapse_whitespace"
CER_SOURCE_CANONICAL = "canonical_text"
CER_SOURCE_RETRIEVAL_FALLBACK = "retrieval_segments_fallback"


class ManifestError(ValueError):
    """Raised when an OCR corpus manifest is malformed."""


@dataclass(frozen=True)
class CorpusItem:
    """One source document and its optional evaluation labels."""

    document_id: str
    source_path: Path
    ground_truth_path: Path | None = None
    ground_truth_text: str | None = None
    expected_page_count: int | None = None


@dataclass(frozen=True)
class PageMetrics:
    """Page-provenance coverage calculated from parser segments."""

    covered_pages: list[int]
    covered_page_count: int
    coverage_denominator_pages: int
    coverage_ratio: float | None
    missing_pages: list[int]
    unexpected_covered_pages: list[int]


@dataclass(frozen=True)
class CerMetrics:
    """Exact character edit-distance metrics for one prediction/reference pair."""

    edit_distance: int
    reference_char_count: int
    prediction_char_count: int
    cer: float | None


Parser = Callable[..., Any]
_OFFLINE_AUDIT_HOOK_INSTALLED = False


def configure_offline_runtime() -> None:
    """Prevent parser components from accessing the network."""

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    # PaddleOCR permits first-use model downloads independently of Hugging
    # Face's offline flags. An audit hook keeps this evaluator genuinely
    # offline when the PP-OCRv5 model directories are supplied.
    global _OFFLINE_AUDIT_HOOK_INSTALLED
    if not _OFFLINE_AUDIT_HOOK_INSTALLED:
        def reject_network(event: str, _arguments: tuple[Any, ...]) -> None:
            if event in {"socket.connect", "socket.getaddrinfo"}:
                raise RuntimeError(
                    "Network access is disabled by the offline OCR evaluator; "
                    "install Docling/tokenizer artifacts and PP-OCRv5 models locally."
                )

        sys.addaudithook(reject_network)
        _OFFLINE_AUDIT_HOOK_INSTALLED = True


def normalize_for_cer(text: str) -> str:
    """Apply the documented, deterministic normalization used for CER."""

    return " ".join(unicodedata.normalize("NFC", text).split())


def _levenshtein_distance(reference: str, prediction: str) -> int:
    """Return exact Levenshtein distance using a Python-integer bit vector.

    This is Myers' unit-cost bit-vector algorithm. Python's arbitrary-width
    integers keep the implementation dependency-free while avoiding the
    quadratic Python loop used by a conventional dynamic-programming matrix.
    """

    if not reference:
        return len(prediction)
    if not prediction:
        return len(reference)

    # Making the pattern the shorter string keeps bit operations compact.
    if len(reference) > len(prediction):
        reference, prediction = prediction, reference

    pattern_masks: dict[str, int] = {}
    for index, character in enumerate(reference):
        pattern_masks[character] = pattern_masks.get(character, 0) | (1 << index)

    score = len(reference)
    high_bit = 1 << (len(reference) - 1)
    bit_mask = (1 << len(reference)) - 1
    positive = bit_mask
    negative = 0

    for character in prediction:
        equal = pattern_masks.get(character, 0)
        combined = equal | negative
        horizontal = (((equal & positive) + positive) ^ positive) | equal
        positive_horizontal = negative | ~(horizontal | positive)
        negative_horizontal = positive & horizontal

        if positive_horizontal & high_bit:
            score += 1
        elif negative_horizontal & high_bit:
            score -= 1

        positive_horizontal = ((positive_horizontal << 1) | 1) & bit_mask
        negative_horizontal = (negative_horizontal << 1) & bit_mask
        positive = (negative_horizontal | ~(combined | positive_horizontal)) & bit_mask
        negative = positive_horizontal & combined

    return score


def calculate_cer(reference: str, prediction: str) -> CerMetrics:
    """Calculate exact CER after the evaluator's documented normalization."""

    normalized_reference = normalize_for_cer(reference)
    normalized_prediction = normalize_for_cer(prediction)
    distance = _levenshtein_distance(normalized_reference, normalized_prediction)
    reference_chars = len(normalized_reference)
    return CerMetrics(
        edit_distance=distance,
        reference_char_count=reference_chars,
        prediction_char_count=len(normalized_prediction),
        cer=(distance / reference_chars) if reference_chars else None,
    )


def calculate_page_metrics(
    segments: Iterable[Any],
    *,
    page_count: int,
    expected_page_count: int | None = None,
) -> PageMetrics:
    """Calculate page coverage from objects with ``page_start``/``page_end``."""

    covered: set[int] = set()
    for segment in segments:
        page_start = getattr(segment, "page_start", None)
        page_end = getattr(segment, "page_end", None)
        if (
            not isinstance(page_start, int)
            or isinstance(page_start, bool)
            or not isinstance(page_end, int)
            or isinstance(page_end, bool)
            or page_start <= 0
            or page_end < page_start
        ):
            continue
        covered.update(range(page_start, page_end + 1))

    denominator = expected_page_count if expected_page_count is not None else page_count
    denominator = max(0, denominator)
    expected_pages = set(range(1, denominator + 1))
    covered_within_range = covered & expected_pages
    return PageMetrics(
        covered_pages=sorted(covered),
        covered_page_count=len(covered_within_range),
        coverage_denominator_pages=denominator,
        coverage_ratio=(len(covered_within_range) / denominator) if denominator else None,
        missing_pages=sorted(expected_pages - covered),
        unexpected_covered_pages=sorted(covered - expected_pages),
    )


def _require_string(value: Any, *, field: str, item_number: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(
            f"Manifest item #{item_number} field {field!r} must be a non-empty string."
        )
    return value.strip()


def _optional_page_count(value: Any, *, item_number: int) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ManifestError(
            f"Manifest item #{item_number} field 'expected_page_count' "
            "must be a positive integer."
        )
    return value


def _validate_source_path(path: Path, *, item_number: int) -> None:
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ManifestError(
            f"Manifest item #{item_number} uses unsupported source type: {path.name}"
        )
    if not path.is_file():
        raise ManifestError(
            f"Manifest item #{item_number} source file does not exist: {path}"
        )


def load_manifest(manifest_path: Path) -> list[CorpusItem]:
    """Load and validate an array or ``{"documents": [...]}`` JSON manifest."""

    manifest_path = manifest_path.resolve()
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ManifestError(f"Manifest does not exist: {manifest_path}") from exc
    except json.JSONDecodeError as exc:
        raise ManifestError(
            f"Manifest is not valid JSON at line {exc.lineno}, column {exc.colno}."
        ) from exc

    if isinstance(payload, dict):
        payload = payload.get("documents")
    if not isinstance(payload, list) or not payload:
        raise ManifestError(
            "Manifest must be a non-empty JSON array or an object containing "
            "a non-empty 'documents' array."
        )

    items: list[CorpusItem] = []
    seen_ids: set[str] = set()
    for item_number, raw_item in enumerate(payload, start=1):
        if not isinstance(raw_item, dict):
            raise ManifestError(f"Manifest item #{item_number} must be an object.")

        relative_source = _require_string(
            raw_item.get("path"), field="path", item_number=item_number
        )
        source_path = (manifest_path.parent / relative_source).resolve()
        _validate_source_path(source_path, item_number=item_number)

        raw_id = raw_item.get("id", relative_source.replace("\\", "/"))
        document_id = _require_string(raw_id, field="id", item_number=item_number)
        if document_id in seen_ids:
            raise ManifestError(f"Manifest document id is duplicated: {document_id!r}")
        seen_ids.add(document_id)

        ground_truth_value = raw_item.get("ground_truth")
        ground_truth_text = raw_item.get("ground_truth_text")
        if ground_truth_value is not None and ground_truth_text is not None:
            raise ManifestError(
                f"Manifest item #{item_number} cannot set both 'ground_truth' "
                "and 'ground_truth_text'."
            )

        ground_truth_path: Path | None = None
        if ground_truth_value is not None:
            ground_truth_relative = _require_string(
                ground_truth_value,
                field="ground_truth",
                item_number=item_number,
            )
            ground_truth_path = (manifest_path.parent / ground_truth_relative).resolve()
            if not ground_truth_path.is_file():
                raise ManifestError(
                    f"Manifest item #{item_number} ground-truth file does not exist: "
                    f"{ground_truth_path}"
                )
        if ground_truth_text is not None and not isinstance(ground_truth_text, str):
            raise ManifestError(
                f"Manifest item #{item_number} field 'ground_truth_text' must be a string."
            )

        items.append(
            CorpusItem(
                document_id=document_id,
                source_path=source_path,
                ground_truth_path=ground_truth_path,
                ground_truth_text=ground_truth_text,
                expected_page_count=_optional_page_count(
                    raw_item.get("expected_page_count"), item_number=item_number
                ),
            )
        )
    return items


def discover_directory(
    source_directory: Path,
    *,
    ground_truth_directory: Path | None = None,
) -> list[CorpusItem]:
    """Discover supported documents recursively in a directory."""

    source_directory = source_directory.resolve()
    if not source_directory.is_dir():
        raise ManifestError(f"Corpus directory does not exist: {source_directory}")
    if ground_truth_directory is not None:
        ground_truth_directory = ground_truth_directory.resolve()
        if not ground_truth_directory.is_dir():
            raise ManifestError(
                f"Ground-truth directory does not exist: {ground_truth_directory}"
            )

    items: list[CorpusItem] = []
    sources = sorted(
        path
        for path in source_directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    for source_path in sources:
        relative_path = source_path.relative_to(source_directory)
        truth_path: Path | None = None
        if ground_truth_directory is not None:
            candidate = (ground_truth_directory / relative_path).with_suffix(".txt")
            if candidate.is_file():
                truth_path = candidate.resolve()
        items.append(
            CorpusItem(
                document_id=relative_path.as_posix(),
                source_path=source_path.resolve(),
                ground_truth_path=truth_path,
            )
        )

    if not items:
        extensions = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ManifestError(
            f"No supported documents found in {source_directory}. "
            f"Supported extensions: {extensions}"
        )
    return items


def load_corpus(
    input_path: Path,
    *,
    ground_truth_directory: Path | None = None,
) -> list[CorpusItem]:
    """Load a directory, JSON manifest, or one supported source document."""

    input_path = input_path.resolve()
    if input_path.is_dir():
        return discover_directory(
            input_path, ground_truth_directory=ground_truth_directory
        )
    if input_path.suffix.lower() == ".json":
        if ground_truth_directory is not None:
            raise ManifestError(
                "--ground-truth-dir is only valid when the input is a directory."
            )
        return load_manifest(input_path)
    if input_path.is_file() and input_path.suffix.lower() in SUPPORTED_EXTENSIONS:
        if ground_truth_directory is not None:
            raise ManifestError(
                "--ground-truth-dir is only valid when the input is a directory."
            )
        return [
            CorpusItem(document_id=input_path.name, source_path=input_path.resolve())
        ]
    raise ManifestError(f"Input is not a corpus directory, manifest, or document: {input_path}")


def _load_ground_truth(item: CorpusItem) -> str | None:
    if item.ground_truth_text is not None:
        return item.ground_truth_text
    if item.ground_truth_path is not None:
        return item.ground_truth_path.read_text(encoding="utf-8")
    return None


def _load_canonical_parser() -> Parser:
    # Deliberately lazy: importing this module for metrics/manifest tests does
    # not import Docling, torch, transformer tokenizers, or parser models.
    from app.services.docling_parser import parse_document

    return parse_document


def evaluate_item(
    item: CorpusItem,
    *,
    settings: Any,
    parser: Parser | None = None,
) -> dict[str, Any]:
    """Run one source through the canonical parser and return JSON-safe metrics."""

    started = time.perf_counter()
    source_size_bytes: int | None = None
    try:
        file_bytes = item.source_path.read_bytes()
        source_size_bytes = len(file_bytes)
        active_parser = parser or _load_canonical_parser()
        parsed = active_parser(
            file_bytes,
            item.source_path.name,
            settings=settings,
            include_canonical_text=True,
        )

        segments = list(parsed.segments)
        page_count = int(parsed.page_count)
        page_metrics = calculate_page_metrics(
            segments,
            page_count=page_count,
            expected_page_count=item.expected_page_count,
        )
        canonical_text = getattr(parsed, "canonical_text", None)
        if isinstance(canonical_text, str) and canonical_text.strip():
            prediction = canonical_text
            cer_prediction_source = CER_SOURCE_CANONICAL
        else:
            # Backward compatibility for ParsedDocument values created before
            # canonical_text was added. Contextualized retrieval segments can
            # repeat headings, so reports label this lower-quality fallback.
            prediction = "\n".join(str(segment.text) for segment in segments)
            cer_prediction_source = CER_SOURCE_RETRIEVAL_FALLBACK
        ground_truth = _load_ground_truth(item)
        cer_metrics = (
            calculate_cer(ground_truth, prediction) if ground_truth is not None else None
        )
        failed_pages = sorted(
            page
            for page in set(parsed.failed_pages)
            if isinstance(page, int) and not isinstance(page, bool) and page > 0
        )

        result: dict[str, Any] = {
            "id": item.document_id,
            "source_path": str(item.source_path),
            "source_size_bytes": source_size_bytes,
            "success": True,
            "error": None,
            "elapsed_seconds": time.perf_counter() - started,
            "parser_name": str(parsed.parser_name),
            "parser_version": str(parsed.parser_version),
            "segment_count": len(segments),
            "text_char_count": int(parsed.text_char_count),
            "page_count": page_count,
            "expected_page_count": item.expected_page_count,
            "failed_pages": failed_pages,
            "ground_truth_supplied": ground_truth is not None,
            "cer_normalization": CER_NORMALIZATION if cer_metrics else None,
            "cer_prediction_source": cer_prediction_source,
            "cer": asdict(cer_metrics) if cer_metrics else None,
        }
        result.update(asdict(page_metrics))
        return result
    except Exception as exc:
        denominator = item.expected_page_count or 0
        return {
            "id": item.document_id,
            "source_path": str(item.source_path),
            "source_size_bytes": source_size_bytes,
            "success": False,
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "elapsed_seconds": time.perf_counter() - started,
            "parser_name": None,
            "parser_version": None,
            "segment_count": 0,
            "text_char_count": 0,
            "page_count": None,
            "expected_page_count": item.expected_page_count,
            "covered_pages": [],
            "covered_page_count": 0,
            "coverage_denominator_pages": denominator,
            "coverage_ratio": 0.0 if denominator else None,
            "missing_pages": list(range(1, denominator + 1)),
            "unexpected_covered_pages": [],
            "failed_pages": [],
            "ground_truth_supplied": (
                item.ground_truth_text is not None or item.ground_truth_path is not None
            ),
            "cer_normalization": None,
            "cer_prediction_source": None,
            "cer": None,
        }


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def summarize_results(
    results: Sequence[dict[str, Any]], *, wall_elapsed_seconds: float
) -> dict[str, Any]:
    """Aggregate per-document results without hiding failed documents."""

    succeeded = [result for result in results if result["success"]]
    elapsed = [float(result["elapsed_seconds"]) for result in results]
    coverage_denominator = sum(
        int(result["coverage_denominator_pages"]) for result in results
    )
    covered_pages = sum(int(result["covered_page_count"]) for result in results)

    cer_rows = [
        result["cer"]
        for result in succeeded
        if isinstance(result.get("cer"), dict)
        and result["cer"].get("cer") is not None
    ]
    reference_chars = sum(int(row["reference_char_count"]) for row in cer_rows)
    edit_distance = sum(int(row["edit_distance"]) for row in cer_rows)
    cer_values = [float(row["cer"]) for row in cer_rows]

    return {
        "document_count": len(results),
        "succeeded": len(succeeded),
        "failed": len(results) - len(succeeded),
        "success_rate": (len(succeeded) / len(results)) if results else None,
        "wall_elapsed_seconds": wall_elapsed_seconds,
        "sum_document_elapsed_seconds": sum(elapsed),
        "mean_document_elapsed_seconds": statistics.fmean(elapsed) if elapsed else None,
        "p50_document_elapsed_seconds": _percentile(elapsed, 0.50),
        "p95_document_elapsed_seconds": _percentile(elapsed, 0.95),
        "max_document_elapsed_seconds": max(elapsed) if elapsed else None,
        "coverage_denominator_pages": coverage_denominator,
        "covered_page_count": covered_pages,
        "coverage_ratio": (
            covered_pages / coverage_denominator if coverage_denominator else None
        ),
        "ground_truth_document_count": sum(
            1 for result in results if result["ground_truth_supplied"]
        ),
        "cer_document_count": len(cer_rows),
        "mean_cer": statistics.fmean(cer_values) if cer_values else None,
        "weighted_cer": edit_distance / reference_chars if reference_chars else None,
        "cer_reference_char_count": reference_chars,
        "cer_edit_distance": edit_distance,
    }


def evaluate_corpus(
    items: Sequence[CorpusItem],
    *,
    settings: Any,
    parser: Parser | None = None,
) -> dict[str, Any]:
    """Evaluate corpus items serially and return a complete report."""

    wall_started = time.perf_counter()
    results: list[dict[str, Any]] = []
    for index, item in enumerate(items, start=1):
        logger.info("Evaluating %d/%d: %s", index, len(items), item.document_id)
        result = evaluate_item(item, settings=settings, parser=parser)
        results.append(result)
        if result["success"]:
            logger.info(
                "Parsed %s in %.2fs: %s pages, %.1f%% coverage, %s chars",
                item.document_id,
                result["elapsed_seconds"],
                result["page_count"],
                (result["coverage_ratio"] or 0.0) * 100,
                result["text_char_count"],
            )
        else:
            logger.error(
                "Failed %s in %.2fs: %s",
                item.document_id,
                result["elapsed_seconds"],
                result["error"]["message"],
            )

    wall_elapsed = time.perf_counter() - wall_started
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "offline": True,
        "cer_normalization": CER_NORMALIZATION,
        "summary": summarize_results(
            results, wall_elapsed_seconds=wall_elapsed
        ),
        "documents": results,
    }


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Sundae Docling OCR locally without a database or network."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Corpus directory, JSON manifest, or one PDF/image.",
    )
    parser.add_argument(
        "--ground-truth-dir",
        type=Path,
        help="Optional mirror directory of .txt files for directory input.",
    )
    parser.add_argument("--output", type=Path, help="Write report JSON to this path.")
    parser.add_argument("--pretty", action="store_true", help="Indent report JSON.")
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="Exit with status 1 when any document fails after writing the report.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=_positive_int)
    parser.add_argument("--timeout", type=_positive_float)
    parser.add_argument("--max-pages", type=_positive_int)
    parser.add_argument("--native-batch-size", type=_positive_int)
    parser.add_argument("--scanned-batch-size", type=_positive_int)
    parser.add_argument("--embedding-model")
    parser.add_argument("--artifacts-path")
    parser.add_argument("--paddleocr-detection-model-dir")
    parser.add_argument("--paddleocr-recognition-model-dir")
    parser.add_argument("--paddleocr-confidence-threshold", type=float)
    parser.add_argument("--paddleocr-recognition-batch-size", type=_positive_int)
    parser.add_argument("--verbose", action="store_true")
    return parser


def _build_parser_settings(arguments: argparse.Namespace) -> Any:
    # Settings is imported only for an actual corpus run. Dummy Supabase values
    # satisfy application-wide validation; no client is created and no DB call
    # is made by this evaluator.
    from app.core.config import Settings

    values: dict[str, Any] = {
        "supabase_url": "http://127.0.0.1:1",
        "supabase_service_role_key": "offline-ocr-evaluator",
        "supabase_jwt_secret": "offline-ocr-evaluator",
        "document_parser_mode": "docling",
    }
    option_to_setting = {
        "device": "docling_device",
        "threads": "docling_num_threads",
        "timeout": "docling_timeout_seconds",
        "max_pages": "docling_max_pages",
        "native_batch_size": "docling_native_batch_size",
        "scanned_batch_size": "docling_scanned_batch_size",
        "embedding_model": "embedding_model",
        "artifacts_path": "docling_artifacts_path",
        "paddleocr_detection_model_dir": (
            "docling_paddleocr_detection_model_directory"
        ),
        "paddleocr_recognition_model_dir": (
            "docling_paddleocr_recognition_model_directory"
        ),
        "paddleocr_confidence_threshold": (
            "docling_paddleocr_confidence_threshold"
        ),
        "paddleocr_recognition_batch_size": (
            "docling_paddleocr_recognition_batch_size"
        ),
    }
    for option, setting in option_to_setting.items():
        value = getattr(arguments, option)
        if value is not None:
            values[setting] = value
    return Settings(**values)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_argument_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if arguments.verbose else logging.INFO,
        format="%(levelname)s | %(message)s",
    )
    configure_offline_runtime()

    try:
        items = load_corpus(
            arguments.input,
            ground_truth_directory=arguments.ground_truth_dir,
        )
        settings = _build_parser_settings(arguments)
    except (ManifestError, ValueError) as exc:
        logger.error("%s", exc)
        return 2

    report = evaluate_corpus(items, settings=settings)
    rendered = json.dumps(
        report,
        ensure_ascii=False,
        indent=2 if arguments.pretty else None,
    )
    if arguments.output:
        output_path = arguments.output.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
        logger.info("Wrote OCR evaluation report to %s", output_path)
    else:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        print(rendered)

    if arguments.fail_on_error and report["summary"]["failed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
