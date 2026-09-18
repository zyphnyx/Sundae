"""Run Sundae qualification preflight or an explicitly authorized gate.

Examples (from any working directory)::

    python backend/scripts/run_qualification.py prepare
    python backend/scripts/run_qualification.py run-v10 --authorized --candidate-lock <path>
    python backend/scripts/run_qualification.py run-h1-1 --authorized --candidate-lock <path> --v10-result <path>

The prepare command never executes benchmark cases.  V10 and H1.1 are
separate commands so a passing V10 cannot silently consume an H1.1 run.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from evaluation.qualification import (  # noqa: E402
    DEFAULT_OUTPUT_DIR,
    QualificationPaths,
    _write_append_only,
    build_preflight,
    candidate_lock_from_preflight,
    run_h11,
    run_v10,
    supersede_invalid_v10,
)


def _paths(output_dir: Path | None = None) -> QualificationPaths:
    defaults = QualificationPaths()
    return QualificationPaths(output_dir=output_dir or defaults.output_dir)


def _prepare(args: argparse.Namespace) -> int:
    paths = _paths(args.output_dir)
    try:
        preflight = build_preflight(
            paths=paths,
            rerun_h11_replay=not args.skip_h11_replay,
        )
    except Exception as exc:
        # A malformed/missing frozen input is itself an invalid precondition.
        # Persist that fact so a failed prepare is auditable and can never be
        # mistaken for a benchmark result.
        preflight = {
            "schema_version": "sundae-qualification-preflight-1",
            "timestamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            "phase": "prepare",
            "execution_status": "INVALID_PRECONDITION",
            "preflight_pass": False,
            "candidate_id": None,
            "error": f"{type(exc).__name__}: {exc}",
            "constraints": {
                "production_rag_execution": False,
                "retrieval_executed": False,
                "generation_executed": False,
                "expected_facts_visible_to_production": False,
                "holdout_opened": False,
            },
        }
    timestamp = preflight["timestamp"]
    preflight_path = paths.output_dir / f"qualification-preflight-{timestamp}.json"
    _write_append_only(preflight_path, preflight)
    supersession_path = None
    if paths.invalid_v10_artifact.exists():
        supersession_path = supersede_invalid_v10(
            paths.invalid_v10_artifact,
            output=paths.output_dir / f"v10-invalid-supersession-{timestamp}.json",
        )
    lock_path = None
    if preflight["preflight_pass"]:
        lock_path = paths.output_dir / f"qualification-candidate-lock-{timestamp}.json"
        _write_append_only(lock_path, candidate_lock_from_preflight(preflight))
    summary = {
        "preflight": str(preflight_path.resolve()),
        "candidate_lock": str(lock_path.resolve()) if lock_path else None,
        "invalid_v10_supersession": str(supersession_path.resolve()) if supersession_path else None,
        "candidate_id": preflight.get("candidate_id"),
        "preflight_pass": preflight.get("preflight_pass"),
        "execution_status": preflight.get("execution_status"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if preflight["preflight_pass"] else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="run read-only preflight and captured replay gates")
    prepare.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    prepare.add_argument(
        "--skip-h11-replay",
        action="store_true",
        help="use the existing captured H1.1 replay artifact; intended for unit tests only",
    )

    v10 = subparsers.add_parser("run-v10", help="run one explicitly authorized V10 qualification")
    v10.add_argument("--authorized", action="store_true", help="explicitly authorize the live V10 execution")
    v10.add_argument("--candidate-lock", type=Path, required=True)
    v10.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)

    h11 = subparsers.add_parser("run-h1-1", help="run one separately authorized H1.1 qualification")
    h11.add_argument("--authorized", action="store_true", help="explicitly authorize the live H1.1 execution")
    h11.add_argument("--candidate-lock", type=Path, required=True)
    h11.add_argument("--v10-result", type=Path, required=True)
    h11.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare":
        return _prepare(args)
    if not args.authorized:
        print("execution is blocked: pass --authorized for this live benchmark", file=sys.stderr)
        return 2
    paths = _paths(args.output_dir)
    if args.command == "run-v10":
        code, result = run_v10(
            lock_path=args.candidate_lock,
            paths=paths,
            output_dir=args.output_dir,
            authorized=True,
        )
    else:
        code, result = run_h11(
            lock_path=args.candidate_lock,
            v10_result_path=args.v10_result,
            paths=paths,
            output_dir=args.output_dir,
            authorized=True,
        )
    print(json.dumps({"result": str(result.resolve()), "exit_code": code}, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
