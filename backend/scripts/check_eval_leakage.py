#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation Leakage Detector for Sundae
======================================
Scans production code (backend/app/**/*.py) using Python AST to detect any
hardcoded benchmark test literals, factual anchors, or evaluation ground-truth phrases.

Ensures coding agents and engineers do not overfit to benchmark datasets.
"""

import argparse
import ast
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


class LeakageScanError(RuntimeError):
    """Raised when a complete leakage scan cannot be trusted."""


def _policy_entries(path: Path) -> list[tuple[str, str]]:
    if not path.exists():
        return []
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        phrase, _, explanation = line.partition("#")
        if phrase.strip():
            entries.append((phrase.strip().casefold(), explanation.strip()))
    return entries


def validate_leakage_policy(eval_dir: Path) -> None:
    """Explicit bans cannot be waived; generic exemptions need a reason."""
    allow = _policy_entries(eval_dir / "leakage_allowlist.txt")
    deny = {phrase for phrase, _ in _policy_entries(eval_dir / "leakage_denylist.txt")}
    if any(not explanation for _, explanation in allow):
        raise LeakageScanError("every allowlist entry needs an inline explanation")
    if any(phrase in deny for phrase, _ in allow):
        raise LeakageScanError("allowlist entries cannot overlap the explicit denylist")


def load_banned_phrases(
    eval_dir: Path,
) -> Tuple[Set[str], Set[str], Set[str]]:
    """Build a comprehensive set of banned benchmark phrases.

    Returns:
        (banned_phrases, denylist_phrases, allowlist_phrases)
    """
    banned: Set[str] = set()
    denylist: Set[str] = set()
    allowlist: Set[str] = set()

    # 1. Load explicit allowlist
    allowlist_file = eval_dir / "leakage_allowlist.txt"
    if allowlist_file.exists():
        allowlist.update(phrase for phrase, _ in _policy_entries(allowlist_file))

    # 2. Load explicit denylist
    denylist_file = eval_dir / "leakage_denylist.txt"
    if denylist_file.exists():
        denylist.update(phrase for phrase, _ in _policy_entries(denylist_file))
        banned.update(denylist)

    # 3. Extract explicit factual anchors from datasets. Do not synthesize
    # ground-truth trigrams: generic Thai prose created broad false positives.
    dataset_dirs = [
        eval_dir / "datasets",
        eval_dir / "answer_acceptance",
    ]
    configured_holdout = os.getenv("SUNDAE_HOLDOUT_PATH")
    private_path = Path(configured_holdout).resolve() if configured_holdout else None

    for d in dataset_dirs:
        if not d.exists():
            continue
        for json_file in d.rglob("*.json"):
            # Avoid node_modules, .venv, etc.
            if any(part.startswith(".") for part in json_file.relative_to(d).parts):
                continue
            # The development scan must never expose or tune against private
            # qualification cases, including a configured file with a neutral name.
            if any("holdout" in part.casefold() for part in json_file.relative_to(eval_dir).parts):
                continue
            if private_path is not None and json_file.resolve() == private_path:
                continue
            try:
                content = json.loads(json_file.read_text(encoding="utf-8"))
            except Exception as exc:
                raise LeakageScanError(f"could not parse evaluation dataset {json_file}: {exc}") from exc

            cases = content if isinstance(content, list) else content.get("cases", []) if isinstance(content, dict) else []
            for item in cases:
                if not isinstance(item, dict):
                    continue

                # Rule 1: key_factual_anchors with len >= 4
                for anchor in item.get("key_factual_anchors", []):
                    if isinstance(anchor, str):
                        clean_a = anchor.strip().casefold()
                        if len(clean_a) >= 4:
                            banned.add(clean_a)

    # Filter out any phrase in allowlist
    final_banned = {p for p in banned if p not in allowlist and len(p) >= 3} | denylist
    return final_banned, denylist, allowlist


def find_leakages(
    app_dir: Path,
    banned_phrases: Set[str],
) -> List[Dict[str, str]]:
    """Scan all Python files in app_dir for any AST string constant matching banned phrases."""
    findings: List[Dict[str, str]] = []

    for py_file in sorted(app_dir.rglob("*.py")):
        # Skip hidden files or caches
        if any(
            part.startswith(".") or part == "__pycache__"
            for part in py_file.relative_to(app_dir).parts
        ):
            continue

        try:
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_file))
        except Exception as exc:
            raise LeakageScanError(f"could not parse production source {py_file}: {exc}") from exc

        rel_path = py_file.relative_to(app_dir).as_posix()

        for node in ast.walk(tree):
            imports = (
                [alias.name for alias in node.names] if isinstance(node, ast.Import)
                else [node.module or ""] if isinstance(node, ast.ImportFrom)
                else []
            )
            for module in imports:
                if any(part in {"evaluation", "tests"} for part in module.split(".")):
                    findings.append({
                        "file": rel_path,
                        "line": str(node.lineno),
                        "banned_phrase": "production imports evaluation/test code",
                        "snippet": module,
                    })
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                literal = node.value.strip().casefold()
                if not literal:
                    continue

                for phrase in banned_phrases:
                    # Check for literal inclusion
                    if phrase in literal:
                        findings.append({
                            "file": rel_path,
                            "line": str(getattr(node, "lineno", 1)),
                            "banned_phrase": phrase,
                            "snippet": node.value[:80].replace("\n", " "),
                        })

    return findings


def main():
    parser = argparse.ArgumentParser(description="Check for evaluation benchmark leakage in backend/app")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Print findings without exiting with non-zero status code",
    )
    parser.add_argument(
        "--app-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "app",
        help="Path to production application directory",
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "evaluation",
        help="Path to evaluation directory containing datasets and denylist",
    )
    args = parser.parse_args()

    app_dir: Path = args.app_dir
    eval_dir: Path = args.eval_dir

    if not app_dir.exists():
        print(f"❌ Error: app_dir {app_dir} does not exist", file=sys.stderr)
        sys.exit(1)

    print("=" * 70)
    print("🔍 Sundae Benchmark Leakage Detector (AST Static Scan)")
    print(f"Target App Directory: {app_dir}")
    print(f"Evaluation Directory: {eval_dir}")
    print("=" * 70)

    try:
        validate_leakage_policy(eval_dir)
        banned, denylist, allowlist = load_banned_phrases(eval_dir)
        findings = find_leakages(app_dir, banned)
    except LeakageScanError as exc:
        print(f"❌ Scan incomplete: {exc}", file=sys.stderr)
        sys.exit(2)
    print(f"Loaded {len(denylist)} explicit denylist entries, {len(allowlist)} allowlist entries.")
    print(f"Total banned benchmark phrases (explicit entries and factual anchors): {len(banned)}")

    if findings:
        print(f"\n❌ FOUND {len(findings)} BENCHMARK LEAKAGE INSTANCES IN PRODUCTION CODE:\n")
        print(f"{'File:Line':<45} | {'Banned Phrase':<25} | {'Literal Snippet'}")
        print("-" * 100)
        for f in findings:
            loc = f"{f['file']}:{f['line']}"
            print(f"{loc:<45} | {f['banned_phrase']:<25} | {f['snippet']}")
        print("-" * 100)
        print("💡 Action: Production code must never contain hardcoded test cases or answers.")
        print("          Remove fixture-specific code; explicit denylist entries cannot be exempted.")

        if args.report_only:
            print("\n⚠️ --report-only enabled: Exiting with status 0.")
            sys.exit(0)
        else:
            sys.exit(1)
    else:
        print("\n✅ CLEAN! No benchmark leakage detected in production code.")
        sys.exit(0)


if __name__ == "__main__":
    main()
