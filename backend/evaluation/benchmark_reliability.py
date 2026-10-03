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
        raise ValueError(f"refusing to overwrite existing raw output: {raw_resolved}")
    if report_resolved.exists():
        raise ValueError(f"refusing to overwrite existing report output: {report_resolved}")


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


def judged_quality_outcome(*, judge_status: str | None, independent_passed: bool,
                           answered: bool, refused: bool, answerable: bool) -> bool | None:
    """Local acceptance or a single judge dimension cannot replace its verdict."""
    if judge_status != "completed":
        return None
    return bool(independent_passed and (answered if answerable else refused))


def report_case_details(split: str, raw_results: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]] | None:
    if split == "holdout":
        return None
    if split == "dev":
        if any((item.get("generation_provenance") or {}).get("split") == "holdout" for item in raw_results):
            raise ValueError("holdout raw results cannot be published as development case details")
        return list(raw_results)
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
    }
    return {key: provenance[key] for key in allowed if key in provenance}
