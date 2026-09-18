"""Freeze a validated H1 manifest before the first scored run."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("validation_report", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    validation = json.loads(args.validation_report.read_text(encoding="utf-8"))
    if not validation.get("passed"):
        raise SystemExit("refusing to freeze an H1 manifest with a failed fixture validation report")
    if manifest.get("frozen_before_scored_run") is True:
        raise SystemExit("H1 manifest is already frozen")
    manifest["frozen_before_scored_run"] = True
    manifest["freeze_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["freeze_validation_artifact"] = str(args.validation_report.resolve())
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(args.manifest.resolve()), "frozen_before_scored_run": True}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

