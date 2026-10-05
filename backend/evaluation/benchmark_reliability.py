"""Pure reliability helpers for the archetype benchmark runner.

This module deliberately has no application, database, or model imports so its
safety contracts can be tested offline.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from uuid import uuid4
from decimal import Decimal


THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9_])")
_CITATION_RE = re.compile(r"\[(\d+)\]")
JUDGE_SCORE_THRESHOLD = 0.70
REQUIRED_PROVENANCE_FINGERPRINTS = (
    "runtime_model_digest",
    "active_corpus_fingerprint",
    "deployed_schema_fingerprint",
)


def stable_fingerprint(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def retrieval_label_match(case: Mapping[str, Any], sources: Sequence[Mapping[str, Any]]) -> bool | None:
    """A page hit must belong to the declared document; locators alone collide."""
    page = case.get("source_page")
    identity = case.get("source_document_id") or case.get("document_id")
    name = case.get("document_name")
    if page is None or (not identity and not name):
        return None
    normalize = lambda value: " ".join(str(value or "").casefold().split())
    for source in sources:
        same_document = source.get("document_id") == identity if identity else normalize(source.get("document_name")) == normalize(name)
        if same_document and (source.get("page") == page or source.get("page_number") == page or
            (source.get("page_start") is not None and source.get("page_end") is not None and source["page_start"] <= page <= source["page_end"])):
            return True
    return False


def safe_setting(settings: Any, attribute: str, default: Any) -> Any:
    """Read a setting added during a rolling transition without breaking older environments."""
    return getattr(settings, attribute, default)


def resolve_dataset_path(
    *,
    split: str,
    requested_path: Path | None,
    dev_dataset_path: Path,
    configured_holdout_path: Path | None = None,
) -> Path:
    """Resolve a dataset without allowing environment state to select private data implicitly."""
    if split == "dev":
        resolved = Path(requested_path) if requested_path is not None else Path(dev_dataset_path)
        if (
            requested_path is not None
            and configured_holdout_path is not None
            and resolved.resolve() == Path(configured_holdout_path).resolve()
        ):
            raise ValueError("development dataset cannot use the configured holdout path")
        return resolved
    if split == "holdout":
        if requested_path is None:
            raise ValueError("holdout runs require an explicit --dataset path")
        return Path(requested_path)
    raise ValueError("split must be exactly 'dev' or 'holdout'")


def validate_dataset_for_split(
    split: str,
    dataset_path: Path,
    dev_dataset_path: Path,
    configured_holdout_path: Path | None = None,
) -> str:
    """Validate dataset identity before its case text is decoded or parsed."""
    if split not in {"dev", "holdout"}:
        raise ValueError("split must be exactly 'dev' or 'holdout'")
    if not dataset_path.is_file():
        if split == "holdout":
            raise ValueError("holdout dataset was not found")
        raise ValueError(f"dataset not found at: {dataset_path}")

    if split == "dev" and configured_holdout_path is not None:
        configured_holdout_path = Path(configured_holdout_path)
        if dataset_path.resolve() == configured_holdout_path.resolve():
            raise ValueError("development dataset cannot use the configured holdout path")

    dataset_fingerprint = file_fingerprint(dataset_path)
    if split == "dev" and configured_holdout_path is not None:
        if (
            configured_holdout_path.is_file()
            and dataset_fingerprint == file_fingerprint(configured_holdout_path)
        ):
            raise ValueError(
                "development dataset cannot match the configured holdout fingerprint"
            )
    elif split == "holdout":
        if dataset_path.resolve() == dev_dataset_path.resolve():
            raise ValueError("holdout dataset cannot use the development dataset path")
        if dev_dataset_path.is_file() and dataset_fingerprint == file_fingerprint(dev_dataset_path):
            raise ValueError("holdout dataset cannot match the development dataset fingerprint")
    return dataset_fingerprint


def display_path(split: str, path: Path, kind: str) -> str:
    """Return a path label safe for console output under the selected disclosure policy."""
    if split == "holdout":
        return f"[private {kind}]"
    return str(path)


def new_run_id(label: str | None = None) -> str:
    safe_label = re.sub(r"[^a-zA-Z0-9._-]+", "-", label or "run").strip("-._") or "run"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{stamp}-{safe_label}-{uuid4().hex[:10]}"


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def validate_output_paths(
    *,
    split: str,
    repository_root: Path,
    raw_path: Path,
    report_path: Path,
    raw_path_was_explicit: bool,
    judge_only: bool,
) -> None:
    """Validate every output target before the caller creates directories/files."""
    if split not in {"dev", "holdout"}:
        raise ValueError("split must be exactly 'dev' or 'holdout'")
    raw_resolved = raw_path.resolve()
    report_resolved = report_path.resolve()
    if raw_resolved == report_resolved:
        raise ValueError("raw and report outputs must use different paths")
    if split == "holdout":
        if not raw_path_was_explicit:
            raise ValueError("holdout runs require an explicit --output-raw private path")
        if is_within(raw_resolved, repository_root):
            raise ValueError("holdout raw output must be outside the repository")
    if judge_only:
        if not raw_path_was_explicit or not raw_resolved.is_file():
            raise ValueError("--judge-only requires an existing explicit --output-raw file")
    elif raw_resolved.exists():
        if split == "holdout":
            raise ValueError("refusing to overwrite existing holdout raw output")
        raise ValueError(f"refusing to overwrite existing raw output: {raw_resolved}")
    if report_resolved.exists():
        if split == "holdout":
            raise ValueError("refusing to overwrite existing holdout report output")
        raise ValueError(f"refusing to overwrite existing report output: {report_resolved}")


def load_benchmark_cases(
    *,
    split: str,
    dataset_path: Path,
    dev_dataset_path: Path,
    configured_holdout_path: Path | None = None,
    repository_root: Path,
    raw_path: Path,
    report_path: Path,
    raw_path_was_explicit: bool,
    judge_only: bool,
) -> list[dict[str, Any]]:
    """Validate output and dataset safety before decoding any case text."""
    validate_output_paths(
        split=split,
        repository_root=repository_root,
        raw_path=raw_path,
        report_path=report_path,
        raw_path_was_explicit=raw_path_was_explicit,
        judge_only=judge_only,
    )
    validate_dataset_for_split(
        split,
        dataset_path,
        dev_dataset_path,
        configured_holdout_path=configured_holdout_path,
    )
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(case, dict) for case in payload):
        raise ValueError("benchmark dataset must be a JSON array of case objects")
    return payload


def _numbers(text: str) -> set[str]:
    normalized = (text or "").translate(THAI_DIGITS)
    normalized = _CITATION_RE.sub(" ", normalized)
    return {format(Decimal(match.group(0).replace(",", "")).normalize(), "f") for match in _NUMBER_RE.finditer(normalized)}


def numeric_support_diagnostics(answer: str, contexts: Sequence[str]) -> dict[str, Any]:
    """Check number text membership, including membership in cited sources.

    Membership is a useful hallucination signal, but cannot prove that a number
    is attached to the correct entity or relation. That remains explicitly
    unverified unless a separate semantic judge checks it.
    """
    source_numbers = [_numbers(text) for text in contexts]
    occurrences: list[dict[str, Any]] = []
    unsupported: set[str] = set()
    # Preserve decimals and trailing citations; ordinary sentence splitting at
    # every period would turn 7.5 into two unsupported integer assertions.
    for segment in re.split(r"\n|(?<=[!?])\s+|(?<!\d)\.(?=\s|$)", answer or ""):
        numbers = sorted(_numbers(segment))
        if not numbers:
            continue
        cited_indices = sorted({int(value) for value in _CITATION_RE.findall(segment)})
        valid_citations = [idx for idx in cited_indices if 1 <= idx <= len(source_numbers)]
        for number in numbers:
            any_source = [idx + 1 for idx, values in enumerate(source_numbers) if number in values]
            cited_sources = [idx for idx in valid_citations if number in source_numbers[idx - 1]]
            membership_supported = bool(cited_sources if cited_indices else any_source)
            if not membership_supported:
                unsupported.add(number)
            occurrences.append(
                {
                    "number": number,
                    "cited_source_indices": cited_indices,
                    "invalid_citation_indices": [idx for idx in cited_indices if idx not in valid_citations],
                    "matching_source_indices": any_source,
                    "matching_cited_source_indices": cited_sources,
                    "source_membership_supported": membership_supported,
                    "relation_support_status": "unverified",
                }
            )
    return {
        "scope": "source_text_membership_only",
        "can_establish_entity_or_relation_correctness": False,
        "unsupported_numbers": sorted(unsupported),
        "occurrences": occurrences,
    }


def unsupported_numbers(answer: str, contexts: Sequence[str], query: str = "") -> set[str]:
    """Return source-membership misses; query text is intentionally not evidence."""
    del query  # Kept for compatibility with older benchmark callers.
    return set(numeric_support_diagnostics(answer, contexts)["unsupported_numbers"])


def answer_paths_from_trace(trace: Mapping[str, Any], requested: str) -> tuple[str, str]:
    """Return requested/actual paths without inventing an actual implementation."""
    traced_requested = str(trace.get("answer_path_requested") or requested)
    actual = str(trace.get("answer_path") or "unknown")
    return traced_requested, actual


def quality_rate(passed: int, judged: int) -> float | None:
    """Accuracy is undefined until an independent quality judgment exists."""
    return round((passed / judged) * 100, 1) if judged else None


def judge_score_consistency(
    *,
    faithfulness: float,
    answer_relevance: float,
    reported_passed: bool,
    threshold: float | None = JUDGE_SCORE_THRESHOLD,
) -> dict[str, Any]:
    """Expose a judge boolean/score disagreement without changing the verdict."""
    if threshold is None:
        return {
            "judge_reported_passed": bool(reported_passed),
            "judge_score_threshold": None,
            "judge_score_implied_pass": None,
            "judge_boolean_score_inconsistent": False,
            "judge_adjudication_status": "not_applicable",
        }
    score_implied_pass = faithfulness >= threshold and answer_relevance >= threshold
    inconsistent = bool(reported_passed) != score_implied_pass
    return {
        "judge_reported_passed": bool(reported_passed),
        "judge_score_threshold": threshold,
        "judge_score_implied_pass": score_implied_pass,
        "judge_boolean_score_inconsistent": inconsistent,
        "judge_adjudication_status": "required" if inconsistent else "not_required",
    }


def validate_judge_assessment(payload: Mapping[str, Any]) -> tuple[int | float, int | float, bool]:
    """Validate judge JSON types and ranges without coercing its verdict or scores."""
    scores = []
    for field in ("faithfulness", "answer_relevance"):
        value = payload.get(field)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError(f"{field} must be a finite number from 0 to 1")
        scores.append(value)

    reported_passed = payload.get("passed")
    if type(reported_passed) is not bool:
        raise ValueError("passed must be a JSON boolean")
    return scores[0], scores[1], reported_passed


def validate_cached_judge_result(result: Mapping[str, Any]) -> dict[str, Any]:
    """Validate resumed judgments before scoring; retain their original contract."""
    assessed = dict(result)
    if result.get("judge_status") != "completed":
        return assessed
    try:
        faithfulness, relevance, reported = validate_judge_assessment(result)
    except ValueError as error:
        assessed.update(
            judge_status="parse_error",
            judge_contract_error=str(error),
            judge_contract_original=dict(result),
            faithfulness=None,
            answer_relevance=None,
            passed=None,
            judge_reported_passed=None,
            judge_score_implied_pass=None,
            judge_boolean_score_inconsistent=None,
            judge_adjudication_status="invalid_contract",
        )
        return assessed
    if result.get("judge_boolean_score_inconsistent") is None:
        answerable = result.get("answerable")
        negative = (answerable is False if answerable is not None else
                    result.get("archetype") == "negative_guardrail"
                    or result.get("expected_answer_shape") == "refusal")
        assessed.update(judge_score_consistency(
            faithfulness=faithfulness, answer_relevance=relevance,
            reported_passed=reported,
            threshold=None if negative else JUDGE_SCORE_THRESHOLD,
        ))
    return assessed


def provenance_diagnostics(environment: Mapping[str, Any]) -> dict[str, Any]:
    """Make missing run identity and dirty-source divergence explicit."""
    missing_fingerprints = sorted(
        key for key in REQUIRED_PROVENANCE_FINGERPRINTS if not environment.get(key)
    )
    source_hashes = environment.get("source_file_hashes")
    missing_source_hashes = sorted(
        str(path)
        for path, digest in (source_hashes.items() if isinstance(source_hashes, Mapping) else ())
        if not digest
    )
    if not isinstance(source_hashes, Mapping) or not source_hashes:
        missing_source_hashes.append("source_file_hashes")

    dirty = environment.get("tracked_worktree_dirty")
    dirty_source_paths = sorted(
        {
            str(path)
            for path in (environment.get("dirty_source_paths") or ())
            if path
        }
    )
    captured_mismatch_paths = sorted(
        {
            str(path)
            for path in (environment.get("captured_source_mismatch_paths") or ())
            if path
        }
    )
    # The path list includes tracked diffs and untracked source files.  An
    # untracked executable source can diverge from HEAD even when the tracked
    # worktree itself is clean.
    source_differs_from_head = bool(dirty_source_paths)
    captured_source_mismatch = bool(captured_mismatch_paths)
    flags = [f"missing_{key}" for key in missing_fingerprints]
    if missing_source_hashes:
        flags.append("missing_source_file_hashes")
    if source_differs_from_head:
        flags.append("dirty_source_uncommitted")
    if captured_source_mismatch:
        flags.append("captured_source_mismatch")
    if dirty is None:
        flags.append("tracked_worktree_state_unavailable")

    provenance_complete = not flags
    return {
        "status_flags": flags,
        "missing_fingerprints": missing_fingerprints,
        "missing_source_hashes": missing_source_hashes,
        "tracked_worktree_dirty": dirty,
        "source_differs_from_head": source_differs_from_head,
        "dirty_source_paths": dirty_source_paths,
        "captured_source_mismatch": captured_source_mismatch,
        "captured_source_mismatch_paths": captured_mismatch_paths,
        "provenance_complete": provenance_complete,
        "replay_parity_proven": (
            provenance_complete and environment.get("replay_parity_verified") is True
        ),
    }


def public_provenance_diagnostics(diagnostics: Mapping[str, Any]) -> dict[str, Any]:
    """Return provenance status without source paths or other private identifiers."""
    missing_source_hashes = diagnostics.get("missing_source_hashes") or ()
    dirty_source_paths = diagnostics.get("dirty_source_paths") or ()
    mismatch_paths = diagnostics.get("captured_source_mismatch_paths") or ()
    return {
        "status_flags": list(diagnostics.get("status_flags") or ()),
        "missing_fingerprints": list(diagnostics.get("missing_fingerprints") or ()),
        "missing_source_hash_count": len(missing_source_hashes),
        "tracked_worktree_dirty": diagnostics.get("tracked_worktree_dirty"),
        "source_differs_from_head": bool(diagnostics.get("source_differs_from_head")),
        "dirty_source_count": len(dirty_source_paths),
        "captured_source_mismatch": bool(diagnostics.get("captured_source_mismatch")),
        "captured_source_mismatch_count": len(mismatch_paths),
        "provenance_complete": bool(diagnostics.get("provenance_complete")),
        "replay_parity_proven": bool(diagnostics.get("replay_parity_proven")),
    }


def judged_quality_outcome(*, judge_status: str | None, independent_passed: bool,
                           answered: bool, refused: bool, answerable: bool,
                           system_error: bool = False) -> bool | None:
    """Local acceptance or a single judge dimension cannot replace its verdict."""
    if judge_status != "completed":
        return None
    return bool(not system_error and independent_passed and (answered if answerable else refused))


def report_case_details(split: str, raw_results: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]] | None:
    if split == "holdout":
        return None
    if split == "dev":
        if any((item.get("generation_provenance") or {}).get("split") == "holdout" for item in raw_results):
            raise ValueError("holdout raw results cannot be published as development case details")
        # Reports may be committed; raw questions, answers, evidence, free-form
        # judge explanations and traces belong only in the separate raw file.
        public_fields = {
            "id", "archetype", "latency_sec", "status", "acceptance_status",
            "judge_status", "faithfulness", "answer_relevance", "anchor_recall",
            "passed", "answerable", "answered", "refused", "quality_passed",
            "judge_reported_passed", "judge_score_implied_pass",
            "judge_score_threshold", "judge_boolean_score_inconsistent",
            "judge_adjudication_status",
            "outcome", "system_error", "retry_attempts", "retry_recovered",
        }
        return [{key: value for key, value in item.items() if key in public_fields
                 and isinstance(value, (str, int, float, bool, type(None)))} for item in raw_results]
    raise ValueError("split must be exactly 'dev' or 'holdout'")


def validate_raw_split(raw_results: Sequence[Mapping[str, Any]], split: str) -> None:
    """Rejudging a private run must not change its disclosure classification."""
    for item in raw_results:
        recorded = (item.get("generation_provenance") or {}).get("split")
        if recorded is not None and recorded != split:
            raise ValueError("raw generation split differs from requested report split")
        if split == "holdout" and recorded != "holdout":
            raise ValueError("holdout judging requires recorded holdout provenance")


def build_run_provenance(
    *,
    run_id: str,
    split: str,
    dataset_path: Path,
    source_hashes: Mapping[str, str | None],
    safe_settings: Mapping[str, Any],
    answer_path: str,
    selected_case_ids: Iterable[str],
) -> dict[str, Any]:
    dataset_hash = file_fingerprint(dataset_path)
    code_fingerprint = stable_fingerprint(source_hashes)
    settings_fingerprint = stable_fingerprint(safe_settings)
    selection_fingerprint = stable_fingerprint(sorted(selected_case_ids))
    resume_fingerprint = stable_fingerprint(
        {
            "split": split,
            "dataset": dataset_hash,
            "code": code_fingerprint,
            "settings": settings_fingerprint,
            "answer_path": answer_path,
            "selection": selection_fingerprint,
        }
    )
    return {
        "run_id": run_id,
        "split": split,
        "dataset_fingerprint": dataset_hash,
        "code_fingerprint": code_fingerprint,
        "settings_fingerprint": settings_fingerprint,
        "case_selection_fingerprint": selection_fingerprint,
        "resume_fingerprint": resume_fingerprint,
        "answer_path_requested": answer_path,
    }


def validate_resume_compatibility(
    raw_results: Sequence[Mapping[str, Any]], current_provenance: Mapping[str, Any]
) -> None:
    expected = current_provenance.get("resume_fingerprint")
    if not expected:
        raise ValueError("current run has no resume fingerprint")
    if not raw_results:
        raise ValueError("cannot resume an empty raw result set")
    fingerprints = {
        (item.get("generation_provenance") or {}).get("resume_fingerprint")
        for item in raw_results
    }
    if fingerprints != {expected}:
        raise ValueError(
            "raw results are incompatible with the current dataset, code, settings, "
            "answer path, split, or selected cases"
        )


def factual_safety_flags(records):
    """Flag every alleged factual error, plus independent safety disagreements."""
    factual, safety = [], []
    for row in records:
        judged = row.get("judge_status") == "completed"
        score = row.get("faithfulness")
        alleges_error = judged and (row.get("factual_error") is True or
            (isinstance(score, (int, float)) and score < 1) or
            (row.get("answered") is True and row.get("passed") is False))
        negative_answer = row.get("answered") is True and (row.get("answerable") is False or
            row.get("archetype") == "negative_guardrail" or row.get("expected_answer_shape") == "refusal")
        if alleges_error:
            factual.append(row)
        if alleges_error or negative_answer or row.get("has_unsupported_numbers") is True or row.get("judge_boolean_score_inconsistent") is True:
            safety.append(row)
    return factual, safety


def is_runtime_source_path(path: str) -> bool:
    """Repository-relative files defining the candidate and measurement runtime."""
    return bool(
        re.fullmatch(r"backend/app/.+\.py", path)
        or re.fullmatch(r"backend/migrations/[^/]+\.(?:sql|json)", path)
        or re.fullmatch(r"backend/sql/[^/]+\.sql", path)
        or re.fullmatch(r"backend/(?:evaluation/)?requirements[^/]*\.(?:txt|lock)", path)
        or re.fullmatch(r"backend/evaluation/plan5[^/]*\.py", path)
        or path in {"backend/models.lock.json", "backend/evaluation/run_archetype_benchmark.py",
                    "backend/evaluation/benchmark_reliability.py", "backend/evaluation/capture_runtime_manifest.py",
                    "backend/scripts/migrate.py"}
    )


def public_provenance(provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Return fingerprint-only provenance safe for a public holdout report."""
    allowed = {
        "run_id",
        "split",
        "dataset_fingerprint",
        "code_fingerprint",
        "settings_fingerprint",
        "case_selection_fingerprint",
        "resume_fingerprint",
        "answer_path_requested",
        "answer_path_actual",
        "fresh_generation", "generated_at", "git_commit", "tracked_worktree_dirty",
        "source_file_hashes", "runtime_model_digest", "active_corpus_fingerprint",
        "deployed_schema_fingerprint", "runtime_fingerprint", "hardware_fingerprint",
        "declared_schema_manifest_sha256", "declared_schema_versions", "schema_provenance_kind",
        "source_canonical_file_hashes", "runtime_manifest_sha256", "runtime_captured_at", "runtime_capture_failures",
    }
    public = {key: provenance[key] for key in allowed if key in provenance}
    if "dirty_source_paths" in provenance:
        public["dirty_source_paths"] = [str(path) for path in provenance["dirty_source_paths"]
            if is_runtime_source_path(str(path)) or is_runtime_source_path("backend/" + str(path))]
    for hash_field in ("source_file_hashes", "source_canonical_file_hashes"):
        source_hashes = public.pop(hash_field, None)
        if isinstance(source_hashes, Mapping):
            safe_hashes = {str(path): digest for path, digest in source_hashes.items()
                           if is_runtime_source_path(str(path)) or is_runtime_source_path("backend/" + str(path))}
            if safe_hashes:
                public[hash_field] = safe_hashes
    diagnostics = provenance.get("provenance_diagnostics")
    if isinstance(diagnostics, Mapping):
        public["provenance_diagnostics"] = public_provenance_diagnostics(diagnostics)
    return public
