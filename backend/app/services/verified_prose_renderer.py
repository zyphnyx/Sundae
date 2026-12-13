"""Fail-safe presentation synthesis for already-verified Lean claims."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
import re
import time
from typing import Any, Sequence

import httpx

from app.core.config import get_settings

_THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_CITATION_RE = re.compile(r"\[(\d+)\]")
_FULLWIDTH_BRACKET_CITE_RE = re.compile(
    r"[【［]\s*([0-9๐-๙]+(?:\s*(?:[,;]|[-–—])\s*[0-9๐-๙]+)*)\s*[】］]"
)
_LABELLED_CITATION_RE = re.compile(
    r"\[\s*(?:source|ref\.?|citation|อ้างอิง|แหล่งที่มา)\s*([0-9๐-๙]+)\s*\]",
    re.IGNORECASE,
)
_SPACED_OR_THAI_CITATION_RE = re.compile(r"\[\s*([0-9๐-๙]+)\.?\s*\]")
_MIXED_CITATION_RE = re.compile(
    r"\[\s*([0-9๐-๙]+(?:\s*(?:[,;]|[-–—])\s*[0-9๐-๙]+)+)\s*\]"
)
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_THAI_CHAR_RE = re.compile(r"[\u0e00-\u0e7f]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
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
_UNGROUNDED_GENERALIZATION_RE = re.compile(
    r"คล้ายคลึงกัน(?:ใน)?ทุกด้าน|เหมือนกัน(?:ใน)?ทุก(?:ด้าน|ประการ)|"
    r"\b(?:identical|same|similar)\s+in\s+(?:all|every)\s+(?:aspects?|respects?|ways?)\b|"
    r"\bcompletely\s+identical\b",
    re.IGNORECASE,
)
_CITE_CLUSTER_RE = re.compile(r"\s*(\[\d+\](?:\s*\[\d+\])*)")
_LIST_DELIM_RE = re.compile(r"([,;、])")
_QUESTION_LABEL_RE = re.compile(r"^(?:question|คำถาม)\s*[:：]\s*", re.IGNORECASE)
_LEADING_MARKUP_RE = re.compile(r"^[\s#>*•\-–—\"'“”‘’]+")

_PROSE_SYSTEM_PROMPT = (
    "Rewrite ONLY the provided verified claims into a clear, cohesive, natural direct answer "
    "to the user's question. Open the first sentence directly answering what the user asked "
    "(explicitly naming the subject and requested aspect), then weave ALL remaining verified "
    "points, conditions, and qualifications smoothly without omitting any supported detail.\n"
    "Strict rules:\n"
    "1. Use ONLY facts explicitly present in the verified claims. Do NOT add, infer, generalize, or extrapolate any fact.\n"
    "2. Preserve EVERY citation marker like [1], [2] attached to the facts it supports, and never invent new citation numbers.\n"
    "3. Keep every number, date, percentage, monetary amount, unit, code, and proper name accurate.\n"
    "4. Write strictly in the requested language without meta-commentary, greetings, or apologies.\n"
    "5. Never repeat, quote, or restate the user's question as a heading or opening line; start directly with the declarative answer."
)
_MULTI_DOC_COMPARISON_PROSE_GUIDANCE = (
    "\n6. For multi-document comparisons, organize the response under clean Markdown section headings "
    "(e.g. '### จุดที่คล้ายกัน' / '### จุดที่ต่างกัน' in Thai, or '### Similarities' / '### Differences' in English) "
    "using `- **Label:** ...` bullets — never cram many separate clauses into one run-on sentence.\n"
    "7. When consecutive items in a list share the exact same citation source(s), group them cleanly and place "
    "the citation marker(s) ONCE at the end of that grouped phrase or bullet instead of repeating identical markers.\n"
    "8. Never invent sweeping or absolutist generalizations (such as 'ในทุกด้าน', 'เหมือนกันทุกประการ', "
    "'in all aspects', or 'completely identical') that are not explicitly stated in the verified claims.\n"
    "9. NEVER attach a blanket cluster of citation markers to a generic intro/heading line before a colon "
    "(e.g. 'ในประเด็นต่อไปนี้ [1] [2] [3]:'); place citation markers only on the specific factual bullets they support.\n"
    "10. NEVER write 'ทั้งสองฉบับ' or 'both documents' for any point whose citations belong to only a single source document."
)


def _expand_grouped_citations(text: str) -> str:
    normalized = _FULLWIDTH_BRACKET_CITE_RE.sub(
        lambda m: f"[{m.group(1).translate(_THAI_DIGITS)}]",
        text or "",
    )
    normalized = _LABELLED_CITATION_RE.sub(
        lambda m: f"[{m.group(1).translate(_THAI_DIGITS)}]",
        normalized,
    )
    normalized = _SPACED_OR_THAI_CITATION_RE.sub(
        lambda m: f"[{m.group(1).translate(_THAI_DIGITS)}]",
        normalized,
    )

    def _replace_mixed(match: re.Match[str]) -> str:
        tokens: list[str] = []
        inner = match.group(1).translate(_THAI_DIGITS)
        for raw_part in re.split(r"[,;]", inner):
            part = raw_part.strip()
            if not part:
                continue
            range_match = re.fullmatch(r"(\d+)\s*[-–—]\s*(\d+)", part)
            if range_match:
                start, end = int(range_match.group(1)), int(range_match.group(2))
                if 1 <= start < end <= 20 and (end - start) <= 10:
                    tokens.extend(f"[{n}]" for n in range(start, end + 1))
                    continue
                return match.group(0)
            if part.isdigit():
                tokens.append(f"[{part}]")
                continue
            return match.group(0)
        return " ".join(tokens) if tokens else match.group(0)

    return _MIXED_CITATION_RE.sub(_replace_mixed, normalized)


def _consolidate_repeated_list_citations(text: str) -> str:
    """Collapse consecutive identical citation clusters across comma-separated list items."""

    def _cite_key(cluster: str) -> tuple[str, ...]:
        return tuple(sorted(set(_CITATION_RE.findall(cluster)), key=int))

    out_lines: list[str] = []
    for line in (text or "").splitlines():
        tokens = _LIST_DELIM_RE.split(line)
        if len(tokens) < 3:
            out_lines.append(line)
            continue
        segs = tokens[0::2]
        delims = tokens[1::2]
        tail_matches: list[tuple[tuple[str, ...], str] | None] = []
        for idx, seg in enumerate(segs):
            if idx < len(segs) - 1:
                m = re.search(r"(\s*(?:\[\d+\](?:\s*\[\d+\])*))\s*$", seg)
                tail_matches.append((_cite_key(m.group(1)), m.group(1)) if m else None)
            else:
                tail_matches.append(None)

        updated = list(segs)
        i = 0
        while i < len(segs):
            tm = tail_matches[i]
            if tm is None:
                i += 1
                continue
            key = tm[0]
            j = i + 1
            while j < len(segs) - 1 and tail_matches[j] is not None and tail_matches[j][0] == key:
                j += 1
            # Check whether the following terminating segment begins with the same cluster
            final_matched = False
            if j < len(segs):
                next_seg = segs[j]
                m_head = _CITE_CLUSTER_RE.search(next_seg)
                if m_head and "." not in next_seg[: m_head.start()] and _cite_key(m_head.group(1)) == key:
                    final_matched = True
            run_len = (j - i) + (1 if final_matched else 0)
            min_len = 2 if len(key) >= 2 else 3
            if run_len >= min_len:
                drop_until = j if final_matched else (j - 1)
                for k in range(i, drop_until):
                    updated[k] = re.sub(r"\s*(?:\[\d+\](?:\s*\[\d+\])*)\s*$", "", updated[k])
            i = max(j, i + 1)

        rebuilt = updated[0]
        for d, seg in zip(delims, updated[1:]):
            rebuilt += d + seg
        rebuilt = re.sub(r"\s+([,;、])", r"\1", rebuilt)
        out_lines.append(rebuilt)
    return "\n".join(out_lines)


def _clean_markdown_and_intro_citations(text: str) -> str:
    """Normalize bullet markers and strip redundant citation dumps on intro lead-in lines."""
    normalized_lines = [
        re.sub(r"^([ \t]*)\*\s+", r"\1- ", line)
        for line in (text or "").splitlines()
    ]
    cleaned_lines: list[str] = []
    for idx, line in enumerate(normalized_lines):
        m = re.search(r"(\s*(?:\[\d+\](?:\s*\[\d+\])+))\s*([:：])\s*$", line)
        if m:
            cluster_nums = set(_CITATION_RE.findall(m.group(1)))
            other_nums = {
                c
                for other_idx, other_line in enumerate(normalized_lines)
                if other_idx != idx
                for c in _CITATION_RE.findall(other_line)
            }
            if cluster_nums and cluster_nums.issubset(other_nums):
                line = line[: m.start()] + m.group(2)
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def _normalize_number_token(token: str) -> str:
    cleaned = token.replace(",", "") if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", token) else token
    if re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
        try:
            formatted = format(Decimal(cleaned).normalize(), "f")
            return formatted.rstrip("0").rstrip(".") if "." in formatted else formatted
        except (InvalidOperation, ValueError):
            return cleaned
    return cleaned


def _extract_numbers(text: str) -> set[str]:
    stripped = _CITATION_RE.sub("", _expand_grouped_citations(text or "")).translate(_THAI_DIGITS)
    return {_normalize_number_token(token) for token in _NUMBER_RE.findall(stripped)}


def _normalize_for_echo(text: str) -> str:
    cleaned = _LEADING_MARKUP_RE.sub("", (text or "").strip())
    cleaned = _QUESTION_LABEL_RE.sub("", cleaned)
    cleaned = cleaned.rstrip(" \t\r\n?？:：.!*_\"'“”‘’")
    return " ".join(cleaned.split()).casefold()


def _is_question_echo_line(line: str, query: str) -> bool:
    line_clean = (line or "").strip()
    if not line_clean or _CITATION_RE.search(line_clean):
        return False
    norm_q = _normalize_for_echo(query or "")
    norm_l = _normalize_for_echo(line_clean)
    if not norm_q or not norm_l:
        return False
    if norm_l == norm_q:
        return True
    ends_with_qmark = line_clean.rstrip("*_\"'“”‘’ ").endswith(("?", "？"))
    if ends_with_qmark and len(norm_l) >= 8:
        if SequenceMatcher(None, norm_l, norm_q).ratio() >= 0.70 or norm_l in norm_q or norm_q in norm_l:
            return True
    return False


def _has_leading_question_echo(query: str, rendered_clean: str) -> bool:
    lines = [line for line in (rendered_clean or "").splitlines() if line.strip()]
    if not lines:
        return False
    first_line = lines[0]
    if _is_question_echo_line(first_line, query):
        return True
    qmarks = [idx for idx in (first_line.find("?"), first_line.find("？")) if idx != -1]
    if qmarks:
        prefix = first_line[: min(qmarks) + 1]
        if _CITATION_RE.search(prefix) is None:
            norm_q = _normalize_for_echo(query or "")
            norm_p = _normalize_for_echo(prefix)
            if len(norm_q) >= 12 and (
                norm_p == norm_q or SequenceMatcher(None, norm_p, norm_q).ratio() >= 0.85
            ):
                return True
    return False


def _strip_leading_question_echo(query: str, rendered: str) -> tuple[str, bool]:
    raw_clean = (rendered or "").strip()
    lines = raw_clean.splitlines()
    non_empty = [idx for idx, line in enumerate(lines) if line.strip()]
    if len(non_empty) >= 2 and _is_question_echo_line(lines[non_empty[0]], query):
        return "\n".join(lines[non_empty[1]:]).strip(), True
    return raw_clean, False


def validate_rendered_prose(
    query: str,
    source_bullets: str,
    rendered: str,
    *,
    response_language: str | None = None,
) -> tuple[bool, str]:
    """Deterministically validate rendered prose against verified source claims."""
    src_clean = (source_bullets or "").strip()
    rendered_clean = _expand_grouped_citations((rendered or "").strip())
    if not rendered_clean:
        return False, "empty_output"
    if len(rendered_clean) < max(15, int(len(src_clean) * 0.35)):
        return False, "too_short"
    if len(rendered_clean) > max(2500, int(len(src_clean) * 1.65) + 300):
        return False, "too_long"

    lowered = rendered_clean.casefold()
    if any(lowered.startswith(prefix) for prefix in _PREAMBLE_PREFIXES):
        return False, "meta_preamble"
    if _has_leading_question_echo(query, rendered_clean):
        return False, "question_echo"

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
        thai_chars = len(_THAI_CHAR_RE.findall(rendered_clean))
        latin_chars = len(_LATIN_CHAR_RE.findall(rendered_clean))
        if latin_chars == 0 or (thai_chars > 0 and thai_chars / (thai_chars + latin_chars) > 0.20):
            return False, "language_mismatch"

    src_lower = src_clean.casefold()
    for phrase in _REFUSAL_PHRASES:
        if phrase not in src_lower and phrase in lowered:
            return False, "refusal_injected"
    if _UNGROUNDED_GENERALIZATION_RE.search(rendered_clean) and not _UNGROUNDED_GENERALIZATION_RE.search(src_clean):
        return False, "unsupported_generalization"

    return True, "ok"


_RETRYABLE_PROSE_REASONS = frozenset({"citation_mismatch", "dropped_number"})


def _build_prose_retry_instruction(
    src_clean: str,
    candidate: str,
    reason: str,
    lang_label: str,
) -> str:
    """Build a targeted single-turn repair prompt for recoverable citation or number omissions."""
    if reason == "citation_mismatch":
        src_cites = set(_CITATION_RE.findall(src_clean))
        out_cites = set(_CITATION_RE.findall(candidate))
        required = sorted(src_cites, key=int)
        missing = sorted(src_cites - out_cites, key=int)
        extra = sorted(out_cites - src_cites, key=int)
        parts = []
        if required:
            parts.append("Required citation markers: " + " ".join(f"[{c}]" for c in required) + ".")
        if missing:
            parts.append("Missing required citation markers: " + " ".join(f"[{c}]" for c in missing) + ".")
        if extra:
            parts.append("Remove unauthorized citation markers: " + " ".join(f"[{c}]" for c in extra) + ".")
        detail = " ".join(parts) or "Ensure citation markers match the required list exactly."
        return (
            f"Citation validation failed. {detail} "
            f"Rewrite cleanly in {lang_label} preserving ALL required citation markers attached to their supported facts. "
            "Reuse the exact required markers from the list (e.g. [1]) across multiple facts from the same source using ASCII brackets; "
            "never invent extra citation numbers, and keep every number and verified fact accurate without adding new facts."
        )
    missing_nums = sorted(_extract_numbers(src_clean) - _extract_numbers(candidate))[:12]
    detail = f"Dropped number(s) from verified claims: {', '.join(missing_nums)}." if missing_nums else "Every number from the verified claims must be preserved."
    return (
        f"Numeric completeness validation failed. {detail} "
        f"Rewrite cleanly in {lang_label} preserving every number, unit, and required citation marker "
        "from the verified claims accurately without adding any new facts."
    )


def _prose_trace_entry(
    *,
    status: str,
    reason: str,
    latency_ms: float,
    stripped_echo: bool = False,
    retried: bool = False,
    initial_reason: str | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "status": status,
        "reason": reason,
        "latency_ms": latency_ms,
    }
    if stripped_echo:
        entry["stripped_question_echo"] = True
    if retried:
        entry["retried"] = True
        if initial_reason is not None:
            entry["initial_reason"] = initial_reason
    return entry


async def render_verified_prose(
    query: str,
    source_bullets: str,
    *,
    response_language: str | None = None,
    partial_limitation: str | None = None,
    source_documents: Sequence[str] | None = None,
    field_groups: Sequence[tuple[str, Sequence[int]]] | None = None,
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

    required_cites = sorted(set(_CITATION_RE.findall(src_clean)), key=int)
    cite_line = (
        f"Required citation markers (preserve all): {' '.join(f'[{c}]' for c in required_cites)}\n"
        if required_cites
        else ""
    )
    limitation_line = (
        f"Partial-answer note (do NOT contradict this or claim all aspects match): {partial_limitation.strip()}\n"
        if partial_limitation and partial_limitation.strip()
        else ""
    )
    source_docs_block = (
        "Source documents:\n" + "\n".join(source_documents) + "\n"
        if source_documents
        else ""
    )
    field_groups_block = (
        "Claim grouping (organize sections by these labels):\n"
        + "\n".join(
            f"- {label}: claims {', '.join(str(idx) for idx in indices)}"
            for label, indices in field_groups
            if indices
        )
        + "\n"
        if field_groups
        else ""
    )
    user_content = (
        f"Question: {query.strip()}\n"
        f"Requested language: {lang_label}\n"
        f"{cite_line}"
        f"{limitation_line}"
        f"{source_docs_block}"
        f"{field_groups_block}\n"
        f"Verified claims:\n{src_clean}"
    )
    use_comparison_prose = bool(source_documents or field_groups or partial_limitation)
    system_prompt = _PROSE_SYSTEM_PROMPT + (_MULTI_DOC_COMPARISON_PROSE_GUIDANCE if use_comparison_prose else "")
    payload = {
        "model": settings.llm_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0.0,
            "seed": 42,
            "top_k": 1,
            "top_p": 1.0,
            "presence_penalty": 0.0,
            "num_ctx": settings.ollama_num_ctx,
            "num_predict": min(1536, max(512, len(src_clean) * 2)),
        },
    }
    started = time.perf_counter()
    timeout_s = min(90.0, float(settings.rag_lean_timeout_seconds))
    retried = False
    initial_reason: str | None = None
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            response = await client.post(f"{settings.ollama_base_url}/api/chat", json=payload)
            response.raise_for_status()
            rendered = response.json().get("message", {}).get("content", "")
            candidate, stripped_echo = _strip_leading_question_echo(query, rendered)
            candidate = _expand_grouped_citations(candidate)
            if use_comparison_prose:
                candidate = _clean_markdown_and_intro_citations(
                    _consolidate_repeated_list_citations(candidate)
                )
            ok, reason = validate_rendered_prose(
                query,
                src_clean,
                candidate,
                response_language=response_language,
            )
            if (
                not ok
                and reason in _RETRYABLE_PROSE_REASONS
                and not getattr(settings, "rag_lean_lite_mode", False)
            ):
                retried = True
                initial_reason = reason
                retry_payload = {
                    **payload,
                    "messages": [
                        *payload["messages"],
                        {"role": "assistant", "content": rendered},
                        {
                            "role": "user",
                            "content": _build_prose_retry_instruction(
                                src_clean, candidate, reason, lang_label
                            ),
                        },
                    ],
                }
                retry_response = await client.post(
                    f"{settings.ollama_base_url}/api/chat", json=retry_payload
                )
                retry_response.raise_for_status()
                rendered = retry_response.json().get("message", {}).get("content", "")
                candidate, retry_stripped_echo = _strip_leading_question_echo(query, rendered)
                stripped_echo = retry_stripped_echo
                candidate = _expand_grouped_citations(candidate)
                if use_comparison_prose:
                    candidate = _clean_markdown_and_intro_citations(
                        _consolidate_repeated_list_citations(candidate)
                    )
                ok, reason = validate_rendered_prose(
                    query,
                    src_clean,
                    candidate,
                    response_language=response_language,
                )
    except httpx.TimeoutException:
        if trace is not None:
            trace["lean_prose_synthesis"] = _prose_trace_entry(
                status="fallback",
                reason="timeout",
                latency_ms=round((time.perf_counter() - started) * 1000, 1),
                retried=retried,
                initial_reason=initial_reason,
            )
        return source_bullets
    except (httpx.HTTPError, ValueError, TypeError):
        if trace is not None:
            trace["lean_prose_synthesis"] = _prose_trace_entry(
                status="fallback",
                reason="http_error",
                latency_ms=round((time.perf_counter() - started) * 1000, 1),
                retried=retried,
                initial_reason=initial_reason,
            )
        return source_bullets

    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    if not ok:
        if trace is not None:
            trace["lean_prose_synthesis"] = _prose_trace_entry(
                status="fallback",
                reason=reason,
                latency_ms=latency_ms,
                retried=retried,
                initial_reason=initial_reason,
            )
        return source_bullets

    if trace is not None:
        trace["lean_prose_synthesis"] = _prose_trace_entry(
            status="applied",
            reason="ok",
            latency_ms=latency_ms,
            stripped_echo=stripped_echo,
            retried=retried,
            initial_reason=initial_reason,
        )
    return candidate
