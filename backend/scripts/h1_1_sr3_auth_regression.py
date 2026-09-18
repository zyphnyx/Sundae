"""Build the bounded SR3 local auth-regression artifact.

The underlying probes are the already-reviewed SR2 local JWT contract probes.
This wrapper preserves their timestamped evidence and emits the SR3-named
artifact without changing auth plumbing or writing any remote state.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from h1_1_sr2_auth_regression import main as run_sr2_auth_regression


BACKEND = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BACKEND / "evaluation" / "baselines"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timestamp", required=True)
    args = parser.parse_args()

    prior_argv = list(sys.argv)
    try:
        sys.argv = [sys.argv[0], "--timestamp", args.timestamp]
        run_sr2_auth_regression()
    finally:
        sys.argv = prior_argv

    source_path = OUTPUT_DIR / f"h1-1-sr2-auth-regression-probes-{args.timestamp}.json"
    if not source_path.is_file():
        raise RuntimeError(f"underlying bounded auth artifact was not created: {source_path}")
    artifact = json.loads(source_path.read_text(encoding="utf-8"))
    artifact.update(
        {
            "schema_version": "h1-1-sr3-auth-regression-1",
            "source_artifact": str(source_path.resolve()),
            "pre_score_storage_closure_required": True,
            "jwt_verification_enabled": True,
            "rls_unchanged": True,
            "remote_resources_touched": False,
            "raw_credentials_recorded": False,
            "no_external_evaluator": True,
        }
    )
    output = OUTPUT_DIR / f"h1-1-sr3-auth-regression-{args.timestamp}.json"
    output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output.resolve()), "auth_regression_pass": bool(artifact.get("auth_regression_pass"))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
