"""Fail-safe presentation synthesis for already-verified Lean claims."""
from __future__ import annotations

import re
import time
from typing import Any

import httpx

from app.core.config import get_settings

_THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_CITATION_RE = re.compile(r"\[(\d+)\]")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_THAI_CHAR_RE = re.compile(r"[\u0e00-\u0e7f]")
_QUOTATION_RE = re.compile(
    r"\b(?:quote|verbatim|exact\s+wording)\b|ยกข้อความตรง|คัดลอกข้อความตรง",
    re.IGNORECASE,
)
_PREAMBLE_PREFIXES = (
    "here is",
    "here's",
    "sure,",
    "sure!",
    "rewritten",
    "นี่คือคำตอบที่เรียบเรียง",
    "คำตอบที่เรียบเรียง",
)
_REFUSAL_PHRASES = (
    "ไม่พบข้อมูลในเอกสาร",
    "could not find supporting information",
)

_PROSE_SYSTEM_PROMPT = (
    "Rewrite ONLY the provided verified claims into a clear, cohesive, natural direct answer "
    "to the user's question. Open the first sentence directly answering what the user asked "
    "(explicitly naming the subject and requested aspect), then weave the remaining verified points smoothly.\n"
    "Strict rules:\n"
    "1. Use ONLY facts explicitly present in the verified claims. Do NOT add, infer, generalize, or extrapolate any fact.\n"
    "2. Preserve EVERY citation marker like [1], [2] attached to the facts it supports, and never invent new citation numbers.\n"
    "3. Keep every number, date, percentage, monetary amount, unit, code, and proper name accurate.\n"
    "4. Write strictly in the requested language without meta-commentary, greetings, or apologies."
)


def _extract_numbers(text: str) -> set[str]:
    stripped = _CITATION_RE.sub("", text or "").translate(_THAI_DIGITS)
    nums: set[str] = set()
    for token in _NUMBER_RE.findall(stripped):
        normalized = token.replace(",", "") if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", token) else token
        nums.add(normalized)
    return nums


def validate_rendered_prose(
    query: str,
    source_bullets: str,
    rendered: str,
    *,
    response_language: str | None = None,
) -> tuple[bool, str]:
    """Deterministically validate rendered prose against verified source claims."""
    src_clean = (source_bullets or "").strip()
    rendered_clean = (rendered or "").strip()
    if not rendered_clean:
        return False, "empty_output"
    if len(rendered_clean) < max(15, int(len(src_clean) * 0.35)):
        return False, "too_short"
    if len(rendered_clean) > max(2500, int(len(src_clean) * 1.65) + 300):
        return False, "too_long"

    lowered = rendered_clean.casefold()
    if any(lowered.startswith(prefix) for prefix in _PREAMBLE_PREFIXES):
        return False, "meta_preamble"

    src_cites = set(_CITATION_RE.findall(src_clean))
    out_cites = set(_CITATION_RE.findall(rendered_clean))
    if out_cites != src_cites:
        return False, "citation_mismatch"

    src_nums = _extract_numbers(src_clean)
    q_nums = _extract_numbers(query or "")
    out_nums = _extract_numbers(rendered_clean)
    if out_nums - (src_nums | q_nums):
        return False, "fabricated_number"
    if src_nums:
        min_ratio = 1.0 if len(src_nums) <= 6 else 0.85
        if len(src_nums & out_nums) / len(src_nums) < min_ratio:
            return False, "dropped_number"

    if response_language == "th":
        expect_thai = True
    elif response_language == "en":
        expect_thai = False
    else:
        expect_thai = bool(_THAI_CHAR_RE.search(query or ""))

    if expect_thai and not _THAI_CHAR_RE.search(rendered_clean):
        return False, "language_mismatch"
    if not expect_thai and not _THAI_CHAR_RE.search(src_clean) and _THAI_CHAR_RE.search(rendered_clean):
        return False, "language_mismatch"

    src_lower = src_clean.casefold()
    for phrase in _REFUSAL_PHRASES:
        if phrase not in src_lower and phrase in lowered:
            return False, "refusal_injected"

    return True, "ok"


async def render_verified_prose(
    query: str,
    source_bullets: str,
    *,
    response_language: str | None = None,
    trace: dict[str, Any] | None = None,
) -> str:
    """Synthesize cohesive prose from verified claims, falling back safely on any violation."""
    src_clean = (source_bullets or "").strip()
    if not src_clean:
        if trace is not None:
            trace["lean_prose_synthesis"] = {"status": "skipped", "reason": "empty_source"}
        return source_bullets
    if _QUOTATION_RE.search(query or ""):
        if trace is not None:
            trace["lean_prose_synthesis"] = {"status": "skipped", "reason": "quotation_request"}
        return source_bullets

    settings = get_settings()
    if response_language == "th" or (response_language is None and _THAI_CHAR_RE.search(query or "")):
        lang_label = "Thai (ภาษาไทย)"
    else:
        lang_label = "English"

    user_content = (
        f"Question: {query.strip()}\n"
        f"Requested language: {lang_label}\n\n"
        f"Verified claims:\n{src_clean}"
    )
    payload = {
        "model": settings.llm_model,
        "messages": [
            {"role": "system", "content": _PROSE_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0.0,
            "num_ctx": settings.ollama_num_ctx,
            "num_predict": min(1536, max(512, len(src_clean) * 2)),
        },
    }
    started = time.perf_counter()
    timeout_s = min(60.0, float(settings.rag_lean_timeout_seconds))
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            response = await client.post(f"{settings.ollama_base_url}/api/chat", json=payload)
            response.raise_for_status()
            rendered = response.json().get("message", {}).get("content", "")
    except httpx.TimeoutException:
        if trace is not None:
            trace["lean_prose_synthesis"] = {
                "status": "fallback",
                "reason": "timeout",
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        return source_bullets
    except (httpx.HTTPError, ValueError, TypeError):
        if trace is not None:
            trace["lean_prose_synthesis"] = {
                "status": "fallback",
                "reason": "http_error",
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        return source_bullets

    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    ok, reason = validate_rendered_prose(
        query,
        src_clean,
        rendered,
        response_language=response_language,
    )
    if not ok:
        if trace is not None:
            trace["lean_prose_synthesis"] = {
                "status": "fallback",
                "reason": reason,
                "latency_ms": latency_ms,
            }
        return source_bullets

    if trace is not None:
        trace["lean_prose_synthesis"] = {
            "status": "applied",
            "reason": "ok",
            "latency_ms": latency_ms,
        }
    return rendered.strip()
