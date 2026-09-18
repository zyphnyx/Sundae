"""Freeze E1 interchange, eligibility, and calibration artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from evaluation.e1.foundation import (  # noqa: E402
    BASELINES,
    FRAMEWORK_VERSIONS,
    build_calibration_subset,
    build_eligibility_matrix,
    build_interchange,
    load_frozen_inputs,
    sha256_file,
    validate_contracts,
    verify_frozen_inputs,
)


def write_new(path: Path, value: Any) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite prior E1 artifact: {path}")
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timestamp", help="shared artifact timestamp (YYYYMMDDTHHMMSSZ)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    timestamp = args.timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    baseline, clusters = load_frozen_inputs()
    freeze = verify_frozen_inputs(baseline)
    interchange = build_interchange(baseline, clusters)
    eligibility = build_eligibility_matrix(interchange)
    subset = build_calibration_subset(interchange)
    contracts = validate_contracts(baseline, interchange, eligibility, subset)

    outputs = {
        "interchange": BASELINES / f"e1-interchange-dataset-{timestamp}.json",
        "eligibility": BASELINES / f"e1-metric-eligibility-{timestamp}.json",
        "subset": BASELINES / f"e1-calibration-subset-{timestamp}.json",
        "contracts": BASELINES / f"e1-adapter-contract-tests-{timestamp}.json",
        "freeze": BASELINES / f"e1-freeze-audit-{timestamp}.json",
    }
    for path, value in (
        (outputs["interchange"], interchange),
        (outputs["eligibility"], eligibility),
        (outputs["subset"], subset),
        (outputs["contracts"], contracts),
        (
            outputs["freeze"],
            {
                "schema_version": "e1-freeze-audit-1",
                "timestamp": timestamp,
                "framework_targets": FRAMEWORK_VERSIONS,
                "checks": freeze,
            },
        ),
    ):
        write_new(path, value)

    print(json.dumps({
        "timestamp": timestamp,
        "case_count": interchange["case_count"],
        "reference_count": sum(case["reference_answer"] is not None for case in interchange["cases"]),
        "context_count": sum(bool(case["retrieval_context_ordered"]) for case in interchange["cases"]),
        "calibration_case_ids": subset["case_ids"],
        "artifacts": {name: str(path) for name, path in outputs.items()},
        "sha256": {name: sha256_file(path) for name, path in outputs.items()},
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
