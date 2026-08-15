"""Bridge Sundae page output to the optional docling-eval CLI."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from evaluation.core.models import MetricResult, OutcomeStatus

from .base import AdapterResult, AdapterStatus, module_available, package_version, skipped_result


EXPECTED_VERSION = "1.4.2"


class DoclingEvalAdapter:
    name = "docling-eval"
    distribution = "docling-eval"

    def availability(self):
        package = module_available("docling_eval", self.distribution)
        executable = shutil.which("docling-eval") or shutil.which("docling_eval")
        if package.available or executable:
            return package.__class__(
                name=self.distribution,
                version=package.version or "executable-only",
                available=True,
                reason=None,
            )
        return package

    @staticmethod
    def export_page_output(
        pages: Iterable[Mapping[str, Any]],
        destination: str | Path,
        *,
        document_id: str | None = None,
        document_name: str | None = None,
        parser: str | None = None,
    ) -> Path:
        """Write a small prediction bridge; no benchmark data is downloaded."""

        payload = {
            "schema_version": "sundae-docling-bridge-1",
            "document": {
                "document_id": document_id,
                "document_name": document_name,
                "parser": parser,
            },
            "pages": [dict(page) for page in pages],
            "benchmark_data_bundled": False,
        }
        output = Path(destination)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return output

    @staticmethod
    def smoke_command() -> list[str] | None:
        executable = shutil.which("docling-eval") or shutil.which("docling_eval")
        return [executable, "--help"] if executable else None

    def run(
        self,
        *,
        prediction_path: str | Path | None = None,
        ground_truth_path: str | Path | None = None,
        execute: bool = False,
    ) -> AdapterResult:
        availability = self.availability()
        if not availability.available:
            return skipped_result(self.name, availability)
        command = self.smoke_command()
        metadata = {
            "dataset_downloaded": False,
            "prediction_path": str(prediction_path) if prediction_path else None,
            "ground_truth_path": str(ground_truth_path) if ground_truth_path else None,
            "supported_dimensions": ["text_fidelity", "layout", "reading_order", "table_structure"],
        }
        if not execute or not prediction_path or not ground_truth_path:
            return AdapterResult(
                adapter=self.name,
                status=AdapterStatus.SKIPPED,
                version=availability.version,
                message="docling-eval bridge is ready; supply local prediction and ground-truth paths for evaluation",
                metadata=metadata,
            )
        if command is None:
            return AdapterResult(
                adapter=self.name,
                status=AdapterStatus.UNAVAILABLE,
                version=availability.version,
                message="docling-eval package is importable but its CLI is not on PATH",
                metadata=metadata,
            )
        try:  # pragma: no cover - optional runtime
            help_result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=30)
            if help_result.returncode != 0:
                raise RuntimeError(help_result.stderr.strip() or "docling-eval --help failed")
            return AdapterResult(
                adapter=self.name,
                status=AdapterStatus.AVAILABLE,
                version=availability.version,
                metrics=[
                    MetricResult(
                        metric_id="docling_eval.cli_smoke",
                        owner="docling-eval",
                        status=OutcomeStatus.PASS,
                        score=1.0,
                        reason="docling-eval CLI responded to --help",
                    )
                ],
                message="docling-eval CLI is available; benchmark-specific command remains explicit",
                metadata=metadata,
            )
        except Exception as exc:
            return AdapterResult(
                adapter=self.name,
                status=AdapterStatus.FAILED,
                version=package_version(self.distribution),
                message=f"docling-eval smoke failed: {exc}",
                metadata=metadata,
            )


__all__ = ["DoclingEvalAdapter", "EXPECTED_VERSION"]
