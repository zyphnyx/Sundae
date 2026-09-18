"""Shared execution plumbing for E1 framework runners."""

from __future__ import annotations

import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .foundation import BASELINES, read_json, verify_frozen_inputs, load_frozen_inputs


RUNS_ROOT = BASELINES.parent / "e1" / "runs"


def artifact_paths(timestamp: str) -> dict[str, Path]:
    return {
        "interchange": BASELINES / f"e1-interchange-dataset-{timestamp}.json",
        "eligibility": BASELINES / f"e1-metric-eligibility-{timestamp}.json",
        "subset": BASELINES / f"e1-calibration-subset-{timestamp}.json",
        "thresholds": BASELINES / f"e1-threshold-calibration-{timestamp}.json",
    }


def load_execution_inputs(timestamp: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    paths = artifact_paths(timestamp)
    missing = [str(path) for key, path in paths.items() if key != "thresholds" and not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing frozen E1 artifacts: {missing}")
    baseline, _clusters = load_frozen_inputs()
    verify_frozen_inputs(baseline)
    return read_json(paths["interchange"]), read_json(paths["eligibility"]), read_json(paths["subset"])


def selected_cases(interchange: dict[str, Any], subset: dict[str, Any], phase: str) -> list[dict[str, Any]]:
    if phase == "full":
        return list(interchange["cases"])
    wanted = set(subset["case_ids"])
    return [case for case in interchange["cases"] if case["case_id"] in wanted]


def eligibility_index(matrix: dict[str, Any], framework: str) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (row["metric"], row["case_id"]): row
        for row in matrix["rows"]
        if row["framework"] == framework
    }


def run_output_path(timestamp: str, framework: str, phase: str, repetition: int | None) -> Path:
    root = RUNS_ROOT / timestamp
    root.mkdir(parents=True, exist_ok=True)
    suffix = f"-r{repetition}" if repetition is not None else ""
    return root / f"{framework}-{phase}{suffix}.json"


def write_new_json(path: Path, payload: Any) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite E1 run artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def metric_case_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["metric"]), []).append(row)
    result: dict[str, Any] = {}
    for metric, metric_rows in grouped.items():
        values = [float(row["value"]) for row in metric_rows if isinstance(row.get("value"), (int, float))]
        latencies = [float(row["latency_seconds"]) for row in metric_rows if isinstance(row.get("latency_seconds"), (int, float))]
        statuses: dict[str, int] = {}
        for row in metric_rows:
            status = str(row.get("status"))
            statuses[status] = statuses.get(status, 0) + 1
        result[metric] = {
            "row_count": len(metric_rows),
            "numeric_count": len(values),
            "mean": statistics.fmean(values) if values else None,
            "median": statistics.median(values) if values else None,
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "status_counts": statuses,
            "latency_seconds": {
                "total": sum(latencies),
                "mean": statistics.fmean(latencies) if latencies else None,
                "median": statistics.median(latencies) if latencies else None,
            },
        }
    return result


def base_run_payload(
    *,
    timestamp: str,
    framework: str,
    version: str,
    phase: str,
    repetition: int | None,
    cases: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": "e1-framework-run-1",
        "e1_timestamp": timestamp,
        "framework": framework,
        "framework_version": version,
        "phase": phase,
        "repetition": repetition,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": f"e1-interchange-dataset-{timestamp}.json",
        "case_count": len(cases),
        "production_rag_executed": False,
        "local_judge_only": True,
        "remote_private_data_egress": False,
        "rows": [],
    }
