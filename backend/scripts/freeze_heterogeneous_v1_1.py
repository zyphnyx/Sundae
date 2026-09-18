"""Freeze H1.1 only after its source-truth and immutability gate passes."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _value_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest().upper()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("validation_report", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    validation = json.loads(args.validation_report.read_text(encoding="utf-8"))
    if manifest.get("version") != "heterogeneous-1.1":
        raise SystemExit("refusing to freeze a non-H1.1 manifest")
    if manifest.get("frozen_before_scored_run") is True:
        raise SystemExit("H1.1 manifest is already frozen")
    if not validation.get("passed"):
        raise SystemExit("refusing to freeze H1.1 after a failed validation report")
    expected_hash = str(validation.get("checks", {}).get("manifest_sha256_before_freeze") or "").upper()
    actual_hash = _file_hash(args.manifest)
    if expected_hash and expected_hash != actual_hash:
        raise SystemExit(f"manifest changed after validation: expected {expected_hash}, actual {actual_hash}")
    manifest["frozen_before_scored_run"] = True
    manifest["freeze_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["freeze_validation_artifact"] = str(args.validation_report.resolve())
    manifest["pre_freeze_manifest_sha256"] = actual_hash
    manifest["pre_freeze_case_payload_sha256"] = _value_hash(manifest.get("cases", []))
    manifest["pre_freeze_expectation_payload_sha256"] = _value_hash([
        {
            "case_id": item.get("case_id"),
            "query": item.get("query"),
            "expected_behavior": item.get("expected_behavior"),
            "document_profile": item.get("document_profile"),
            "document_ids": item.get("document_ids"),
            "metadata_live": (item.get("metadata") or {}).get("live"),
        }
        for item in manifest.get("cases", [])
    ])
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "manifest": str(args.manifest.resolve()),
        "frozen_before_scored_run": True,
        "pre_freeze_manifest_sha256": actual_hash,
        "pre_freeze_case_payload_sha256": manifest["pre_freeze_case_payload_sha256"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
