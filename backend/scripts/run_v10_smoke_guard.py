"""Rerun the immutable V10 smoke manifest as a separate guard."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from evaluation.runners.live import run_live_evaluation
from evaluation.semantics import EVALUATION_SEMANTICS_VERSION


BACKEND = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = BACKEND / "evaluation" / "datasets" / "live_smoke_v2.json"
DEFAULT_OUT = BACKEND / "artifacts" / "evaluation" / "heterogeneous"
EXPECTED_HASH = "D8717F3786372FF4024F27527423FDAD807876F151A9B8B3B77EBCE6ABDE824B"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    actual_hash = _sha256(DEFAULT_MANIFEST)
    if actual_hash != EXPECTED_HASH:
        raise SystemExit(f"V10 smoke manifest hash changed: {actual_hash}")
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output or DEFAULT_OUT / f"v10-smoke-guard-{now}.json"
    traces = DEFAULT_OUT / "v10-smoke-guard-traces" / now
    artifact = run_live_evaluation(manifest_path=DEFAULT_MANIFEST, output=output, trace_directory=traces)
    if artifact.external_evaluations:
        raise RuntimeError("V10 guard unexpectedly executed an external evaluator")
    payload = {
        "manifest": str(DEFAULT_MANIFEST.resolve()),
        "manifest_sha256": actual_hash,
        "artifact": str(output.resolve()),
        "trace_directory": str(traces.resolve()),
        "evaluation_semantics_version": EVALUATION_SEMANTICS_VERSION,
        "case_count": len(artifact.cases),
        "aggregate": artifact.aggregate_metrics,
        "outcome": artifact.outcome.model_dump(mode="json"),
        "external_evaluation_count": len(artifact.external_evaluations),
        "expected_v10_baseline_sha256": "11BD4A0E2801194EC19E246A63DAB85C1000181742B46E1BD0CB736B96220C97",
    }
    print(json.dumps(payload, ensure_ascii=False))
    if artifact.aggregate_metrics.get("execution_valid") is not True:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
