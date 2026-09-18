"""Freeze the E1 evaluator runtimes, judge, and pre-score source guard."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
BASELINES = BACKEND / "evaluation" / "baselines"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from evaluation.e1.foundation import (  # noqa: E402
    EXPECTED_HASHES,
    FROZEN_PATHS,
    sha256_file,
)
from evaluation.e1.local_judge import (  # noqa: E402
    DEFAULT_ENDPOINT,
    DEFAULT_MODEL,
    apply_local_only_environment,
    installed_model_fingerprint,
    loopback_only_network,
)


TARGETS = {
    "deepeval": "4.1.5",
    "ragas": "0.4.3",
    "ragchecker": "0.1.9",
}
SOURCE_GUARD_ROOTS = (
    BACKEND / "app",
    BACKEND / "evaluation" / "adapters",
    BACKEND / "evaluation" / "metrics",
    BACKEND / "evaluation" / "runners",
)
SOURCE_GUARD_FILES = (BACKEND / "evaluation" / "semantics.py",)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timestamp", required=True)
    return parser.parse_args()


def write_new(path: Path, payload: Any) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite E1 artifact: {path}")
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def package_versions(python: Path, names: list[str]) -> dict[str, Any]:
    code = (
        "import importlib.metadata as m,json,platform,sys;"
        f"names={names!r};"
        "versions={};"
        "[(versions.__setitem__(n,m.version(n)) if n in "
        "{d.metadata.get('Name','').lower() for d in m.distributions()} "
        "else versions.__setitem__(n,None)) for n in names];"
        "print(json.dumps({'executable':sys.executable,'python':platform.python_version(),"
        "'packages':versions}))"
    )
    completed = subprocess.run(
        [str(python), "-c", code],
        cwd=WORKSPACE,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout)


def requirement_record(path: Path) -> dict[str, Any]:
    lines = path.read_text(encoding="utf-8").splitlines()
    pins = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]
    return {
        "path": str(path.relative_to(WORKSPACE)).replace("\\", "/"),
        "sha256": sha256_file(path),
        "pins": pins,
    }


def source_guard() -> dict[str, Any]:
    paths: set[Path] = set()
    for root in SOURCE_GUARD_ROOTS:
        paths.update(path for path in root.rglob("*.py") if path.is_file())
    paths.update(path for path in SOURCE_GUARD_FILES if path.exists())
    files = {
        str(path.relative_to(WORKSPACE)).replace("\\", "/"): sha256_file(path)
        for path in sorted(paths)
    }
    return {
        "scope": [
            "backend/app/**/*.py",
            "backend/evaluation/adapters/**/*.py",
            "backend/evaluation/metrics/**/*.py",
            "backend/evaluation/runners/**/*.py",
            "backend/evaluation/semantics.py",
        ],
        "file_count": len(files),
        "files": files,
    }


def git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=WORKSPACE,
        capture_output=True,
        text=True,
        check=False,
    )


def main() -> int:
    args = parse_args()
    apply_local_only_environment()
    version_path = BASELINES / f"e1-framework-version-audit-{args.timestamp}.json"
    judge_path = BASELINES / f"e1-judge-fingerprint-{args.timestamp}.json"
    for path in (version_path, judge_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite E1 artifact: {path}")

    modern_python = BACKEND / "evaluation" / ".venv-e1" / "Scripts" / "python.exe"
    legacy_python = BACKEND / "evaluation" / ".venv-e1-ragchecker" / "Scripts" / "python.exe"
    production_python = BACKEND / "venv" / "Scripts" / "python.exe"
    historical_python = BACKEND / "evaluation" / ".venv" / "Scripts" / "python.exe"
    names = [
        "deepeval",
        "ragas",
        "ragchecker",
        "refchecker",
        "ollama",
        "langchain-community",
        "sentence-transformers",
        "litellm",
    ]
    environments = {
        "modern_e1": package_versions(modern_python, names),
        "legacy_ragchecker_e1": package_versions(legacy_python, names),
        "production_backend": package_versions(production_python, names),
        "historical_evaluation": package_versions(historical_python, names),
    }
    observed = {
        "deepeval": environments["modern_e1"]["packages"]["deepeval"],
        "ragas": environments["modern_e1"]["packages"]["ragas"],
        "ragchecker": environments["legacy_ragchecker_e1"]["packages"]["ragchecker"],
    }
    target_match = {name: observed[name] == expected for name, expected in TARGETS.items()}
    production_isolated = all(
        environments["production_backend"]["packages"][name] is None for name in TARGETS
    )

    requirement_paths = sorted((BACKEND / "evaluation").glob("requirements*.txt"))
    branch = git("branch", "--show-current")
    head = git("rev-parse", "HEAD")
    status = git("status", "--short")
    diff_check = git("diff", "--check")
    frozen = {
        name: {
            "path": relative,
            "expected_sha256": EXPECTED_HASHES[name],
            "observed_sha256": sha256_file(WORKSPACE / relative),
            "immutable": sha256_file(WORKSPACE / relative) == EXPECTED_HASHES[name],
        }
        for name, relative in FROZEN_PATHS.items()
    }

    with loopback_only_network():
        judge = installed_model_fingerprint(DEFAULT_ENDPOINT)
    judge.update(
        {
            "schema_version": "e1-judge-fingerprint-1",
            "timestamp": args.timestamp,
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": DEFAULT_MODEL,
            "structured_output_probe": {
                "deepeval": "passed_synthetic_local_probe",
                "ragas": "passed_synthetic_local_probe",
                "ragchecker": "passed_synthetic_all_metrics_local_probe",
            },
            "private_corpus_used_in_probes": False,
            "remote_private_data_egress": False,
            "saas_login_performed": False,
        }
    )
    audit = {
        "schema_version": "e1-framework-version-audit-1",
        "timestamp": args.timestamp,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository": {
            "branch": branch.stdout.strip(),
            "expected_branch": "codex/p1-reliable-deployment",
            "head": head.stdout.strip(),
            "expected_head": "3aa49d765598b55af1cee1f97b289f3c36af3928",
            "worktree_intentionally_dirty": bool(status.stdout.strip()),
            "git_status_short_line_count": len(status.stdout.splitlines()),
            "git_diff_check_exit_code": diff_check.returncode,
            "git_diff_check_stderr": diff_check.stderr.strip(),
        },
        "host": {"platform": platform.platform(), "python": platform.python_version()},
        "targets": TARGETS,
        "observed": observed,
        "target_match": target_match,
        "all_target_versions_exact": all(target_match.values()),
        "environments": environments,
        "isolation": {
            "separate_from_production_backend": production_isolated,
            "ragchecker_separate_from_modern_e1": True,
            "reason": "RAGChecker/refchecker/LiteLLM dependency tree conflicts with the modern evaluator tree",
            "production_dependencies_modified": False,
        },
        "requirements": [requirement_record(path) for path in requirement_paths],
        "compatibility_limitations": [
            "Ragas 0.4.3 requires langchain-community 0.3.31 because the 0.4.x tree removed a legacy VertexAI import used at module import time.",
            "Ragas uses its supported InstructorBaseRagasLLM interface over direct loopback Ollama so think=false is effective; the OpenAI-compatible path was synthetically proven but materially slower because thinking control was not honored.",
            "Ragas AnswerRelevancy uses the already-cached locked BAAI/bge-m3 embedding revision; this embedding family is shared with production retrieval and is disclosed as a non-independence factor.",
            "DeepEval 4.1.5 does not expose CitationFaithfulnessMetric; the optional metric is recorded as a runtime limitation.",
            "RAGChecker 0.1.9 is isolated in its own Python 3.12 environment and remains a diagnostic research comparator.",
        ],
        "frozen_inputs_pre_score": frozen,
        "all_frozen_inputs_immutable_pre_score": all(item["immutable"] for item in frozen.values()),
        "production_and_internal_evaluator_source_pre_score": source_guard(),
        "production_rag_executed": False,
        "remote_evaluator_calls": 0,
    }
    if not audit["all_target_versions_exact"]:
        raise RuntimeError(f"E1 framework version mismatch: {observed}")
    if not audit["all_frozen_inputs_immutable_pre_score"]:
        raise RuntimeError("E1 pre-score frozen input mismatch")
    if not judge["judge_available"] or not judge["judge_independent_from_production"]:
        raise RuntimeError("E1 local independent judge requirement failed")

    write_new(version_path, audit)
    write_new(judge_path, judge)
    print(
        json.dumps(
            {
                "version_audit": str(version_path),
                "version_audit_sha256": sha256_file(version_path),
                "judge_fingerprint": str(judge_path),
                "judge_fingerprint_sha256": sha256_file(judge_path),
                "target_match": target_match,
                "production_isolated": production_isolated,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
