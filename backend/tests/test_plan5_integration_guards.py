import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_outcome import AnswerOutcome
from app.services.answer_presentation import answer_message, lean_error_message
from app.services.grounded_answer import finalize_response_for_path
from app.services.semantic_query_planner import AuthorizedDocument
from app.services.title_identity import SourceTitleIdentity, extract_source_title_identities, matching_document_ids
from tests.test_lean_answer import draft, planned, reviewer


@pytest.mark.parametrize("source", ["Private harbor permit evidence", "Private laboratory release evidence"])
def test_public_channel_trace_excludes_claims_quotes_and_reconstruction(source):
    from app.services.grounded_answer import grounded_trace_metadata
    from app.services.evidence_slots import RepairTrace
    claim = SimpleNamespace(claims=(SimpleNamespace(text=source),), completeness="complete")
    canonical = SimpleNamespace(claims=(SimpleNamespace(text=source),), disposition="answered")
    trace = {"_lean_private_generation": source, "_lean_private_evidence": source,
        "lean_ollama": [{"stage": "generation", "eval_count": 12, "content": source}],
        "lean_budget": [{"stage": "review", "status": "within_budget", "prompt": source}]}
    public = grounded_trace_metadata(planned(source), claim_answer=claim,
        repair_trace=RepairTrace(), canonical_draft=canonical, generation_trace=trace)
    assert source not in json.dumps(public)
    assert public["claim_evidence"]["claim_count"] == 1
    assert public["lean_ollama"][0]["eval_count"] == 12


@pytest.mark.parametrize("title", ["Harbor Emergency Guide", "Laboratory Release Manual"])
def test_stale_title_never_enters_planner_or_server_matching(title):
    document = AuthorizedDocument("doc", "opaque.pdf", "ready", "new-run",
        (SourceTitleIdentity(title, "first_page_heading", 1, ("p1:b1",), ingestion_run_id="old-run"),))
    assert document.prompt_dict()["verified_titles"] == []
    assert matching_document_ids("Summarize " + title, (document,)) == ()


@pytest.mark.parametrize("title", ["Harbor Emergency Guide", "Laboratory Release Manual"])
def test_first_page_body_text_cannot_become_a_title_alias(title):
    segments = [SimpleNamespace(text=title, page_start=1, source_block_ids=("p1:b1",)),
                SimpleNamespace(text="Unmarked body prose about routine work", page_start=1, source_block_ids=("p1:b2",)),
                SimpleNamespace(text="Unproven metadata", page_start=1, source_block_ids=())]
    assert [item.title for item in extract_source_title_identities(segments)] == [title]


@pytest.mark.asyncio
@pytest.mark.parametrize("domain", ["Harbor", "Laboratory"])
async def test_unresolved_ellipsis_cannot_bypass_semantic_review(monkeypatch, domain):
    settings = lean.get_settings()
    monkeypatch.setattr(lean, "get_settings", lambda: SimpleNamespace(rag_lean_semantic_review=False,
        rag_lean_max_claims=12, ollama_num_ctx=settings.ollama_num_ctx))
    source = f"{domain} release is conditional. Access remains controlled."
    result = await lean.finalize_lean_response(draft(f"{domain} release is authorized.",
        f"{domain} release is conditional ... invented fragment ... Access remains controlled."), planned(source))
    assert not result.answer and result.rejection_reason == "lean_ellipsis_review_required"


@pytest.mark.asyncio
async def test_ellipsis_expansion_respects_evidence_limit_before_review():
    source = "Harbor inspection passed. Laboratory assay completed."
    quote = {"source": 1, "quote": "Harbor inspection passed ... Laboratory assay completed."}
    raw = json.dumps({"evidence": [quote] * 13, "claims": [{"text": "Inspection and assay completed.", "evidence": list(range(1, 14))}], "status": "answered", "missing_fields": []})
    review = reviewer(True)
    result = await lean.finalize_lean_response(raw, planned(source), review_fn=review)
    assert not result.answer and result.rejection_reason == "lean_evidence_limit"
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_malformed_reviewer_cardinality_is_an_operational_error(monkeypatch):
    source = "Harbor access remains controlled."
    monkeypatch.setattr(lean, "review_lean_claims", reviewer())
    result = await finalize_response_for_path(draft(source, source), planned(source), generation_trace={})
    assert result.outcome is AnswerOutcome.SYSTEM_ERROR
    assert result.rejection_reason == "lean_review_malformed_response"


@pytest.mark.parametrize("query", ["Explain laboratory limits", "อธิบายข้อจำกัดของห้องทดลอง"])
def test_error_messages_distinguish_timeout_capacity_transport_and_malformed(query):
    codes = ["lean_generation_timeout", "lean_prompt_budget_exceeded", "lean_review_budget_exceeded",
             "lean_generation_transport_error", "lean_invalid_schema"]
    assert len({lean_error_message(code, query) for code in codes}) == len(codes)
    assert answer_message("refused", query) not in {lean_error_message(code, query) for code in codes}
