"""End-to-end regressions for pipeline unlocking: record fallback, identifier gate,
refusals, ambiguous locators, and evaluator judge error handling.
"""

import json
from unittest.mock import MagicMock, patch

import httpx
import pytest

from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.citation_utils import (
    GroundedAnswerStrategy,
    _canonical_supporting_spans,
    finalize_grounded_answer_detailed,
)
from app.services.grounded_answer import (
    FinalizedGeneratedAnswer,
    finalize_generated_answer,
)
from app.services.llm_generator import (
    NO_EVIDENCE_MESSAGE,
    _is_raw_json,
    _resolve_record_mode_candidate,
    _record_prompt,
    _record_output_schema,
)
from app.services.locator_navigation import (
    LocatorResolutionStatus,
    StructuralNavigationResult,
    StructuralNavigationStatus,
    StructuralReasonCode,
)
from app.services.locator_resolver import LocatorMention, LocatorPlan
from app.services.query_orchestrator import (
    PlannedRetrieval,
    QueryClassification,
    QueryIntent,
    QueryPlan,
    plan_and_retrieve,
)
from app.services.rag_pipeline import RerankedResult
from app.services.refusal_utils import (
    is_pure_refusal,
    scope_tail_is_query_owned,
    strip_refusal_citations,
)
from app.services.vector_search import RetrievedParentChunk
from evaluation.run_archetype_benchmark import (
    compute_judge_fingerprint,
    evaluate_with_gemini,
)


# ═══════════════════════════════════════════════════════════════════
# 1. Record Fallback & Raw JSON Rejection
# ═══════════════════════════════════════════════════════════════════


def test_raw_json_detection():
    assert _is_raw_json('{"key": "value"}') is True
    assert _is_raw_json('[{"record": 1}]') is True
    assert _is_raw_json("This is readable prose. [1]") is False
    assert _is_raw_json("- รายการที่ 1: รายละเอียด [1]") is False


def test_record_prompt_uses_concrete_requested_keys_in_one_record():
    spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORD,
        requested_fields=(
            RequestedField(key="signatory", description="ผู้ลงนาม"),
            RequestedField(key="date", description="วันที่ประกาศ"),
        ),
        scope={"subject": "สถาบันตัวอย่าง"},
    )
    prompt = _record_prompt(spec)
    schema = json.loads(prompt.split("[Concrete output schema: replace null only with source-supported values and quotes]\n", 1)[1].split("\n[Answer Specification]", 1)[0])
    assert schema["records"] == [{
        "fields": {"signatory": None, "date": None},
        "evidence": {
            "signatory": {"source": None, "quote": None},
            "date": {"source": None, "quote": None},
        },
        "semantic_evidence": {
            "scope.subject": {"source": None, "quote": None}
        },
    }]
    assert '"field_key"' not in prompt
    output_schema = _record_output_schema(spec)
    assert isinstance(output_schema, dict)
    record = output_schema["properties"]["records"]["items"]
    assert record["properties"]["fields"]["required"] == ["signatory", "date"]
    source_schema = record["properties"]["evidence"]["properties"]["signatory"]["anyOf"][0]["properties"]["source"]
    assert source_schema == {"type": "integer", "minimum": 1}


def test_resolve_record_mode_candidate_prefers_valid_rendered_records():
    mock_validation = MagicMock()
    mock_spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORDS,
        operation="list",
        cardinality="many",
        record_type="items",
        requested_fields=(RequestedField("name", "name", True),),
    )
    with patch(
        "app.services.llm_generator.render_structured_records",
        return_value="- Item 1 [1]",
    ):
        res = _resolve_record_mode_candidate(
            assistant_message="fallback prose [1]",
            validation=mock_validation,
            spec=mock_spec,
            retrieved_contexts=["Source text"],
            user_query="list items",
            structured_acquisition_trace={},
            evidence_slot_plan=None,
            retrieved_sources=None,
            target_model="test-model",
        )
        assert res == "- Item 1 [1]"


def test_resolve_record_mode_candidate_falls_back_to_cited_prose():
    mock_validation = MagicMock()
    mock_validation.status = "schema_error"
    mock_spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORDS,
        operation="list",
        cardinality="many",
        record_type="items",
        requested_fields=(RequestedField("name", "name", True),),
    )
    trace = {}
    with patch(
        "app.services.llm_generator.render_structured_records",
        return_value=None,
    ):
        res = _resolve_record_mode_candidate(
            assistant_message="- นโยบายการเบิกจ่ายกำหนดไว้ 5,000 บาท [1]",
            validation=mock_validation,
            spec=mock_spec,
            retrieved_contexts=["ข้อกำหนดระบุการเบิกจ่าย 5,000 บาท"],
            user_query="ขอวงเงินเบิกจ่าย",
            structured_acquisition_trace=trace,
            evidence_slot_plan=None,
            retrieved_sources=None,
            target_model="test-model",
        )
        assert res == "- นโยบายการเบิกจ่ายกำหนดไว้ 5,000 บาท [1]"
        assert trace.get("record_fallback_selected") is True
        assert trace.get("record_fallback_reason") == "schema_error"


def test_resolve_record_mode_candidate_rejects_raw_json():
    mock_validation = MagicMock()
    mock_validation.status = "render_failed"
    mock_spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORDS,
        operation="list",
        cardinality="many",
        record_type="items",
        requested_fields=(RequestedField("name", "name", True),),
    )
    trace = {}
    with patch(
        "app.services.llm_generator.render_structured_records",
        return_value=None,
    ):
        res = _resolve_record_mode_candidate(
            assistant_message='[{"name": "Malformed JSON output", "citation": 1}]',
            validation=mock_validation,
            spec=mock_spec,
            retrieved_contexts=["Source text"],
            user_query="list items",
            structured_acquisition_trace=trace,
            evidence_slot_plan=None,
            retrieved_sources=None,
            target_model="test-model",
        )
        assert res == NO_EVIDENCE_MESSAGE
        assert trace.get("record_fallback_selected") is False


# ═══════════════════════════════════════════════════════════════════
# 2. Reversed Identifier Gate & Unsupported Question Tokens
# ═══════════════════════════════════════════════════════════════════


def test_source_with_extra_identifiers_supports_concise_claim():
    source = "Project Alpha (code PA-100) led by Dr. Jane Doe approved budget 50000 THB."
    claim = "Project Alpha has an approved budget of 50000 THB."
    spans = _canonical_supporting_spans(
        claim_text=claim,
        source_indices=[1],
        source_texts=[source],
        query_text="What is the approved budget of Project Alpha?",
    )
    assert len(spans) > 0


def test_unsupported_identifier_from_question_fails_grounding():
    # User mentions "Project PB-100" in question, but source only mentions "Project PA-100"
    source = "Project PA-100 has an approved budget of 50000 THB."
    claim = "Project PB-100 has an approved budget of 50000 THB."
    spans = _canonical_supporting_spans(
        claim_text=claim,
        source_indices=[1],
        source_texts=[source],
        query_text="What is the approved budget of Project PB-100?",
    )
    assert len(spans) == 0


def test_unsupported_number_repeated_from_question_fails_grounding():
    source = "The allowance is 3,000 THB per day."
    claim = "The allowance is 5,000 THB per day."
    spans = _canonical_supporting_spans(
        claim_text=claim,
        source_indices=[1],
        source_texts=[source],
        query_text="Is the allowance 5,000 THB per day?",
    )
    assert len(spans) == 0


# ═══════════════════════════════════════════════════════════════════
# 3. Scoped Refusals & Hallucinated Tail Disqualification
# ═══════════════════════════════════════════════════════════════════


def test_valid_scoped_refusal_recognition():
    query = "สวัสดิการทันตกรรมสำหรับพนักงานชั่วคราวมีอะไรบ้าง"
    refusal = "ขออภัยครับ ไม่พบข้อมูลในเอกสารเกี่ยวกับ สวัสดิการทันตกรรมสำหรับพนักงานชั่วคราว [1]"

    assert is_pure_refusal(refusal, citation_count=1, query_text=query) is True
    cleaned = strip_refusal_citations(refusal)
    assert "[1]" not in cleaned
    assert "ไม่พบข้อมูลในเอกสารเกี่ยวกับ สวัสดิการทันตกรรมสำหรับพนักงานชั่วคราว" in cleaned


def test_scoped_refusal_with_hallucinated_entity_fails_recognition():
    query = "มีข้อมูลเกี่ยวกับโบนัสประจำปีหรือไม่"
    # Refusal asserts an unmentioned entity "XYZ Corp" and year "2099"
    refusal = "ไม่พบข้อมูลในเอกสารเกี่ยวกับ โบนัสประจำปี 2099 ของบริษัท XYZ Corp"
    assert is_pure_refusal(refusal, citation_count=1, query_text=query) is False


def test_mixed_refusal_and_factual_assertion_not_pure_refusal():
    query = "ระเบียบการลาป่วยและการลาพักผ่อน"
    mixed = "ไม่พบข้อมูลเกี่ยวกับการลาป่วย แต่ระบุว่าการลาพักผ่อนให้ได้ 10 วันต่อปี [1]"
    assert is_pure_refusal(mixed, citation_count=1, query_text=query) is False


def test_scoped_refusal_finalization_returns_valid_refusal_strategy():
    source = "เอกสารนี้ระบุเฉพาะการปฏิบัติงานของพนักงานประจำ"
    query = "สวัสดิการทันตกรรมของพนักงานชั่วคราว"
    refusal_answer = "ไม่พบข้อมูลในเอกสารเกี่ยวกับ สวัสดิการทันตกรรมของพนักงานชั่วคราว [1]"

    result = finalize_grounded_answer_detailed(
        refusal_answer,
        [source],
        query_text=query,
    )
    assert result.strategy is GroundedAnswerStrategy.VALID_REFUSAL
    assert result.answer is not None
    assert "[1]" not in result.answer
    assert result.rejection_reason is None
    assert result.acceptance.status.value == "pass"


# ═══════════════════════════════════════════════════════════════════
# 4. Ambiguous Locators Recover Through Hybrid Search
# ═══════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_initial_ambiguous_locator_continues_to_hybrid_retrieval():
    mock_nav_result = StructuralNavigationResult(
        status=StructuralNavigationStatus.AMBIGUOUS,
        reason="multiple_sections_matched",
        reason_code=StructuralReasonCode.LOCATOR_AMBIGUOUS,
        context_budget_chars=4000,
    )

    from dataclasses import replace
    from app.services.query_orchestrator import build_query_plan
    from app.services.evidence_slots import SlotEvidenceBinding

    query_plan = build_query_plan("ดูข้อมูลในหัวข้อสัญญา")
    query_plan = replace(
        query_plan,
        locator_plan=LocatorPlan(
            mentions=(LocatorMention(raw_text="หัวข้อสัญญา", span=(0, 11), kind="section", name="สัญญา"),),
            status=LocatorResolutionStatus.AMBIGUOUS,
        ),
    )

    slot_id = query_plan.evidence_slot_plan.required_slots[0].slot_id
    binding = SlotEvidenceBinding(
        slot_id=slot_id,
        evidence_id="ev-1",
        source_unit_id="unit-1",
        parent_id="chunk-1",
        start_offset=0,
        end_offset=len("Section Content verified by hybrid search"),
        raw_surface="Section Content verified by hybrid search",
    )
    parent_chunk = RetrievedParentChunk(
        id="chunk-1",
        document_id="doc-1",
        document_name="Test Doc",
        text="Section Content verified by hybrid search",
        slot_evidence_bindings=(binding,),
    )
    hybrid_result = RerankedResult(
        parent_chunks=[parent_chunk],
        surviving_texts=[parent_chunk.text],
        decision="reranked",
        retrieval_count=1,
        evidence_count=1,
    )

    with (
        patch(
            "app.services.query_orchestrator.navigate_locator_plan",
            return_value=mock_nav_result,
        ),
        patch(
            "app.services.query_orchestrator.retrieve_and_rerank",
            return_value=hybrid_result,
        ),
    ):
        retrieval = await plan_and_retrieve(
            user_query="ดูข้อมูลในหัวข้อสัญญา",
            organization_id="org-1",
            bot_id="bot-1",
            query_plan=query_plan,
            load_history=False,
            supabase=None,
        )

        assert retrieval.structural_navigation.status is StructuralNavigationStatus.AMBIGUOUS
        # Must retain budgeted hybrid chunks rather than returning empty parent_chunks
        assert len(retrieval.rag_result.parent_chunks) > 0
        assert retrieval.rag_result.parent_chunks[0].text == "Section Content verified by hybrid search"


# ═══════════════════════════════════════════════════════════════════
# 5. Evaluator Judge: Quota, Auth, Parse Errors, and Checkpointing
# ═══════════════════════════════════════════════════════════════════


def test_evaluator_judge_success():
    case_result = {
        "id": "TEST-01",
        "query": "query",
        "ground_truth_answer": "truth",
        "generated_answer": "answer",
        "archetype": "plain_text",
        "retrieved_contexts": ["context"],
    }
    mock_client = MagicMock(spec=httpx.Client)
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": json.dumps({
                        "faithfulness": 0.95,
                        "answer_relevance": 0.90,
                        "passed": True,
                        "explanation": "Well grounded",
                    })
                }
            }
        ]
    }
    mock_client.post.return_value = mock_resp

    with patch("evaluation.run_archetype_benchmark.GEMINI_API_KEY", "fake-key"):
        metrics = evaluate_with_gemini(case_result, mock_client)
        assert metrics["judge_status"] == "completed"
        assert metrics["faithfulness"] == 0.95
        assert metrics["answer_relevance"] == 0.90
        assert metrics["passed"] is True


def test_evaluator_judge_quota_error():
    case_result = {
        "id": "TEST-01",
        "query": "query",
        "ground_truth_answer": "truth",
        "generated_answer": "answer",
        "archetype": "plain_text",
        "retrieved_contexts": ["context"],
    }
    mock_client = MagicMock(spec=httpx.Client)
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 429
    mock_resp.text = "Rate limit exceeded"
    mock_client.post.return_value = mock_resp

    with patch("evaluation.run_archetype_benchmark.GEMINI_API_KEY", "fake-key"):
        metrics = evaluate_with_gemini(case_result, mock_client)
        assert metrics["judge_status"] == "quota_error"
        assert metrics["passed"] is False


def test_evaluator_judge_auth_error():
    case_result = {
        "id": "TEST-01",
        "query": "query",
        "ground_truth_answer": "truth",
        "generated_answer": "answer",
        "archetype": "plain_text",
        "retrieved_contexts": ["context"],
    }
    mock_client = MagicMock(spec=httpx.Client)

    # Clear every credential source when a concurrent runner supports key
    # rotation; retain compatibility with revisions using a single key.
    with patch("evaluation.run_archetype_benchmark.GEMINI_API_KEY", None), patch(
        "evaluation.run_archetype_benchmark.GEMINI_API_KEYS", [], create=True
    ):
        metrics = evaluate_with_gemini(case_result, mock_client)
        assert metrics["judge_status"] == "auth_error"
        mock_client.post.assert_not_called()
        assert metrics["passed"] is False


def test_evaluator_judge_parse_error():
    case_result = {
        "id": "TEST-01",
        "query": "query",
        "ground_truth_answer": "truth",
        "generated_answer": "answer",
        "archetype": "plain_text",
        "retrieved_contexts": ["context"],
    }
    mock_client = MagicMock(spec=httpx.Client)
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "Not a valid JSON string"}}]
    }
    mock_client.post.return_value = mock_resp

    with patch("evaluation.run_archetype_benchmark.GEMINI_API_KEY", "fake-key"):
        metrics = evaluate_with_gemini(case_result, mock_client)
        assert metrics["judge_status"] == "parse_error"
        assert metrics["passed"] is False


def test_fingerprint_matching_for_resume():
    case_1 = {
        "query": "Q1",
        "ground_truth_answer": "GT1",
        "generated_answer": "A1",
        "archetype": "T1",
        "retrieved_contexts": ["C1"],
    }
    case_2 = dict(case_1)
    case_3 = dict(case_1, generated_answer="A2")

    fp1 = compute_judge_fingerprint(case_1)
    fp2 = compute_judge_fingerprint(case_2)
    fp3 = compute_judge_fingerprint(case_3)

    assert fp1 == fp2
    assert fp1 != fp3
