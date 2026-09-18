"""Run the frozen H1 manifest through the unchanged live runner."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from evaluation.runners.live import run_live_evaluation
from evaluation.semantics import EVALUATION_SEMANTICS_VERSION


BACKEND = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1.json"
DEFAULT_ARTIFACT_DIR = BACKEND / "artifacts" / "evaluation" / "heterogeneous"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trace-directory", type=Path)
    parser.add_argument("--expected-manifest-sha256", default="")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("frozen_before_scored_run") is not True:
        raise SystemExit("refusing to score an unfrozen H1 manifest")
    actual_hash = _sha256(args.manifest)
    if args.expected_manifest_sha256 and actual_hash != args.expected_manifest_sha256.upper():
        raise SystemExit(f"manifest hash changed before run: {actual_hash}")
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output or DEFAULT_ARTIFACT_DIR / f"heterogeneous-framework-baseline-{now}-h1.json"
    traces = args.trace_directory or DEFAULT_ARTIFACT_DIR / "live-traces" / f"h1-{now}"
    artifact = run_live_evaluation(
        manifest_path=args.manifest,
        output=output,
        trace_directory=traces,
    )
    if artifact.external_evaluations:
        raise RuntimeError("H1 live run unexpectedly executed an external evaluator")
    payload = {
        "artifact": str(output.resolve()),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": actual_hash,
        "evaluation_semantics_version": EVALUATION_SEMANTICS_VERSION,
        "case_count": len(artifact.cases),
        "aggregate": artifact.aggregate_metrics,
        "outcome": artifact.outcome.model_dump(mode="json"),
        "external_evaluation_count": len(artifact.external_evaluations),
        "trace_directory": str(traces.resolve()),
    }
    print(json.dumps(payload, ensure_ascii=False))
    if artifact.aggregate_metrics.get("execution_valid") is not True:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
