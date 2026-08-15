from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import fitz
import pytest
from pydantic import ValidationError

from app.services.answer_acceptance import (
    AnswerAcceptance,
    AnswerAcceptanceStatus,
    SourceQuality,
    failed_answer_acceptance,
)
from app.services.citation_utils import GroundedAnswerStrategy
from app.services.grounded_answer import (
    GroundedAnswerTimings,
    GroundedTurnResult,
)
from app.services.llm_generator import NO_EVIDENCE_MESSAGE
from app.services.quality_gate import (
    CorpusBinding,
    FailureCode,
    QualityManifest,
    build_quality_report,
    evaluate_quality_case,
    render_markdown_report,
    verify_quality_suite_lock,
)
from app.services.query_orchestrator import PlannedRetrieval, build_query_plan
from app.services.query_transformer import TransformedQuery
from app.services.rag_pipeline import RerankedResult
from app.services.vector_search import RetrievedParentChunk
from scripts.evaluate_ocr_corpus import load_manifest as load_ocr_manifest
from scripts.evaluate_quality import EXIT_INVALID_INPUT, _ocr_subprocess_args, run as run_quality


def test_numeric_quality_match_ignores_only_layout_whitespace():
    from app.services.quality_gate import _contains, _contains_identifier

    assert _contains("ภายใน 7วันทำการ", "7 วัน")
    assert _contains_identifier("ภายใน 7วันทำการ", "7 วัน")
    assert not _contains_identifier("ภายใน 17วันทำการ", "7 วัน")


def test_ocr_quality_subprocess_inherits_parser_configuration(tmp_path):
    from types import SimpleNamespace

    settings = SimpleNamespace(
        docling_device="cpu",
        docling_num_threads=3,
        docling_timeout_seconds=90.0,
        docling_max_pages=80,
        docling_native_batch_size=10,
        docling_scanned_batch_size=1,
        embedding_model="BAAI/bge-m3",
        docling_paddleocr_confidence_threshold=0.35,
        docling_paddleocr_recognition_batch_size=6,
        docling_artifacts_path=None,
        docling_paddleocr_detection_model_directory="C:/models/det",
        docling_paddleocr_recognition_model_directory="C:/models/rec",
    )

    arguments = _ocr_subprocess_args(
        manifest_path=tmp_path / "ocr.json",
        output_path=tmp_path / "report.json",
        settings=settings,
    )

    assert arguments[1:3] == ["-m", "scripts.evaluate_ocr_corpus"]
    assert arguments[arguments.index("--threads") + 1] == "3"
    assert arguments[arguments.index("--paddleocr-detection-model-dir") + 1] == (
        "C:/models/det"
    )
    assert arguments[arguments.index("--paddleocr-recognition-model-dir") + 1] == (
        "C:/models/rec"
    )
from scripts.evaluate_accuracy import run_rag_pipeline as run_legacy_rag_pipeline


def _manifest(*, behavior: str = "answer") -> QualityManifest:
    case = {
        "id": "TH-001",
        "question": "ทุนจดทะเบียนของบริษัทเท่าไร",
        "behavior": behavior,
        "expected_intent": "FACT_QA",
        "expected_answer_contract": "DIRECT",
        "evidence_targets": (
            [{"document_alias": "company", "pages": [2]}]
            if behavior == "answer"
            else []
        ),
        "required_keywords": ["16,000,000,000 บาท"] if behavior == "answer" else [],
        "forbidden_keywords": ["20,000,000,000 บาท"],
        "exact_identifiers": ["16,000,000,000"] if behavior == "answer" else [],
        "min_citations": 1 if behavior == "answer" else 0,
        "critical": True,
        "smoke": True,
    }
    return QualityManifest.model_validate(
        {
            "suite_name": "thai-quality",
            "suite_version": "1.0.0",
            "corpus": [{"alias": "company", "filename": "company.pdf", "expected_pages": 3}],
            "cases": [case],
        }
    )


def _turn(*, answer: str = "ทุนจดทะเบียน 16,000,000,000 บาท [1]") -> GroundedTurnResult:
    query = "ทุนจดทะเบียนของบริษัทเท่าไร"
    plan = build_query_plan(query)
    parent = RetrievedParentChunk(
        id="chunk-1",
        document_id="doc-1",
        document_name="company.pdf",
        chunk_index=1,
        text="บริษัทมีทุนจดทะเบียน 16,000,000,000 บาท",
        page_start=2,
        page_end=2,
        best_child_similarity=0.91,
    )
    planned = PlannedRetrieval(
        plan=plan,
        transformed_query=TransformedQuery(
            original_query=query,
            canonical_query=query,
            lexical_query=query,
            keywords=[],
            used_llm=False,
            transform_reason="test",
        ),
        query_embedding=[0.1],
        rag_result=RerankedResult(
            parent_chunks=[parent],
            surviving_texts=[parent.text],
            decision="reranked",
            retrieval_count=1,
            evidence_count=1,
        ),
    )
    return GroundedTurnResult(
        answer=answer,
        planned=planned,
        parent_chunks=(parent,),
        answer_strategy=GroundedAnswerStrategy.VALIDATED_MODEL,
        answer_rejection_reason=None,
        timings=GroundedAnswerTimings(0.1, 0.2, 0.01, 0.31),
        answer_acceptance=AnswerAcceptance(
            grounded=True,
            citation_valid=True,
            query_satisfied=True,
            scope_covered=True,
            answer_coherent=True,
            source_quality=SourceQuality.ACCEPTABLE,
            status=AnswerAcceptanceStatus.PASS,
        ),
    )


def _bindings() -> dict[str, CorpusBinding]:
    return {
        "company": CorpusBinding(
            alias="company",
            document_id="doc-1",
            filename="company.pdf",
            page_count=3,
            status="ready",
        )
    }


def test_manifest_rejects_unknown_corpus_alias():
    payload = _manifest().model_dump(mode="json")
    payload["cases"][0]["evidence_targets"][0]["document_alias"] = "missing"

    with pytest.raises(ValidationError, match="unknown corpus aliases"):
        QualityManifest.model_validate(payload)


@pytest.mark.asyncio
async def test_legacy_evaluator_cannot_bypass_the_canonical_quality_path():
    with pytest.raises(RuntimeError, match="Legacy evaluator path is retired"):
        await run_legacy_rag_pipeline("question", "organization")


def test_manifest_requires_answer_cases_to_have_citations_and_evidence():
    payload = _manifest().model_dump(mode="json")
    payload["cases"][0]["min_citations"] = 0

    with pytest.raises(ValidationError, match="at least one citation"):
        QualityManifest.model_validate(payload)


def test_evaluate_quality_case_passes_grounded_page_fact_and_citation():
    manifest = _manifest()

    result = evaluate_quality_case(manifest.cases[0], _turn(), _bindings())

    assert result.passed is True
    assert result.failure_codes == []
    assert result.checks["evidence_hits"] == 1
    assert result.checks["citation_ok"] is True


def test_evaluate_quality_case_taxonomizes_retrieval_generation_and_finalizer():
    manifest = _manifest()
    turn = _turn(answer=NO_EVIDENCE_MESSAGE)
    planned = replace(
        turn.planned,
        rag_result=RerankedResult(
            parent_chunks=[],
            surviving_texts=[],
            decision="below_evidence_threshold",
            retrieval_count=2,
            evidence_count=0,
        ),
    )
    turn = replace(
        turn,
        planned=planned,
        parent_chunks=(),
        answer_strategy=GroundedAnswerStrategy.NO_EVIDENCE,
        answer_rejection_reason="missing_or_invalid_citation",
        answer_acceptance=failed_answer_acceptance("missing_or_invalid_citation"),
    )

    result = evaluate_quality_case(manifest.cases[0], turn, _bindings())

    assert result.passed is False
    assert FailureCode.RETRIEVAL_MISS in result.failure_codes
    assert FailureCode.EVIDENCE_GATE_REJECTED in result.failure_codes
    assert FailureCode.GENERATION_MISS in result.failure_codes
    assert FailureCode.CITATION_MISMATCH in result.failure_codes
    assert FailureCode.REFUSAL_MISMATCH in result.failure_codes
    assert FailureCode.FINALIZER_REJECTED in result.failure_codes
    assert FailureCode.ANSWER_QUALITY_REJECTED in result.failure_codes


def test_grounded_cited_but_irrelevant_answer_fails_answer_quality_gate():
    manifest = _manifest()
    irrelevant = AnswerAcceptance(
        grounded=True,
        citation_valid=True,
        query_satisfied=False,
        scope_covered=True,
        answer_coherent=True,
        source_quality=SourceQuality.ACCEPTABLE,
        status=AnswerAcceptanceStatus.FAIL,
        failure_reason="query_not_satisfied",
    )
    turn = replace(
        _turn(answer="กรรมการมีหน้าที่กำกับดูแลบริษัท [1]"),
        answer_acceptance=irrelevant,
    )

    result = evaluate_quality_case(manifest.cases[0], turn, _bindings())

    assert result.passed is False
    assert FailureCode.ANSWER_QUALITY_REJECTED in result.failure_codes
    assert result.checks["query_satisfied"] is False
    assert result.answer_acceptance["failure_reason"] == "query_not_satisfied"


def test_degraded_source_cannot_cleanly_pass_answer_quality_gate():
    manifest = _manifest()
    degraded = AnswerAcceptance(
        grounded=True,
        citation_valid=True,
        query_satisfied=True,
        scope_covered=True,
        answer_coherent=True,
        source_quality=SourceQuality.DEGRADED,
        status=AnswerAcceptanceStatus.DEGRADED,
        failure_reason="source_quality_degraded",
        source_quality_reasons=("mixed_script_corruption",),
    )
    turn = replace(_turn(), answer_acceptance=degraded)

    result = evaluate_quality_case(manifest.cases[0], turn, _bindings())

    assert result.passed is False
    assert FailureCode.SOURCE_QUALITY_DEGRADED in result.failure_codes
    assert result.checks["source_quality"] == "degraded"


def test_noncritical_valid_extractive_recovery_is_measured_not_misreported():
    payload = _manifest().model_dump(mode="json")
    payload["cases"][0]["critical"] = False
    manifest = QualityManifest.model_validate(payload)
    turn = replace(
        _turn(),
        answer_strategy=GroundedAnswerStrategy.EXTRACTIVE_FALLBACK,
        answer_rejection_reason="claim_not_exactly_grounded",
    )

    result = evaluate_quality_case(manifest.cases[0], turn, _bindings())

    assert result.passed is True
    assert result.failure_codes == []
    assert result.checks["finalizer_recovered"] is True

    report = build_quality_report(
        manifest=manifest,
        mode="full",
        corpus=list(_bindings().values()),
        results=[result],
    )
    assert report.metrics.finalizer_recovery_rate == 1.0
    assert any(
        "finalizer_recovery_rate" in violation
        for violation in report.violations
    )


def test_exact_numeric_identifier_does_not_accept_a_longer_number_suffix():
    manifest = _manifest()
    result = evaluate_quality_case(
        manifest.cases[0],
        _turn(answer="ทุนจดทะเบียน 116,000,000,000 บาท [1]"),
        _bindings(),
    )

    assert result.passed is False
    assert result.checks["identifiers_missing"] == ["16,000,000,000"]
    assert FailureCode.GENERATION_MISS in result.failure_codes


def test_refusal_case_requires_canonical_refusal_and_no_sources():
    manifest = _manifest(behavior="refuse")
    turn = _turn(answer=NO_EVIDENCE_MESSAGE)
    turn = replace(turn, parent_chunks=(), answer_strategy=GroundedAnswerStrategy.NO_EVIDENCE)

    result = evaluate_quality_case(manifest.cases[0], turn, _bindings())

    assert result.passed is True
    assert result.checks["behavior_ok"] is True


def test_report_enforces_thresholds_and_renders_failure_summary():
    manifest = _manifest()
    result = evaluate_quality_case(
        manifest.cases[0],
        _turn(answer="ทุนจดทะเบียน 20,000,000,000 บาท [1]"),
        _bindings(),
    )

    report = build_quality_report(
        manifest=manifest,
        mode="full",
        corpus=list(_bindings().values()),
        results=[result],
    )

    assert report.passed is False
    assert report.metrics.forbidden_keyword_violations == 1
    markdown = render_markdown_report(report)
    assert "Sundae Quality Gate: FAIL" in markdown
    assert "TH-001" in markdown
    assert "GENERATION_MISS" in markdown


def test_versioned_quality_v1_assets_are_complete_and_hash_pinned():
    root = Path(__file__).resolve().parents[1] / "evaluation" / "quality_v1"
    manifest = QualityManifest.model_validate_json(
        (root / "manifest.json").read_text(encoding="utf-8")
    )

    assert manifest.suite_version == "1.0.1"
    assert len(manifest.corpus) == 5
    assert len(manifest.cases) == 60
    assert Counter(case.behavior.value for case in manifest.cases) == {
        "answer": 39,
        "refuse": 15,
        "clarify": 6,
    }
    assert any(case.smoke for case in manifest.cases)
    assert manifest.ocr_manifest == "ocr_manifest.json"
    assert len(load_ocr_manifest(root / manifest.ocr_manifest)) == 5
    baseline = json.loads((root / "ocr_baseline.json").read_text(encoding="utf-8"))
    assert (
        manifest.thresholds.ocr_baseline_weighted_cer
        == baseline["summary"]["weighted_cer"]
    )

    page_limits = {document.alias: document.expected_pages for document in manifest.corpus}
    for case in manifest.cases:
        for target in case.evidence_targets:
            assert all(page <= page_limits[target.document_alias] for page in target.pages)

    for document in manifest.corpus:
        pdf_path = root / "corpus" / document.filename
        assert hashlib.sha256(pdf_path.read_bytes()).hexdigest() == document.sha256
        assert baseline["corpus_sha256"][document.alias] == document.sha256
        with fitz.open(pdf_path) as pdf:
            assert pdf.page_count == document.expected_pages

    lock = verify_quality_suite_lock(root / "manifest.json")
    assert lock.suite_version == "1.0.1"
    assert lock.manifest_sha256 == hashlib.sha256(
        (root / "manifest.json").read_bytes()
    ).hexdigest()


def test_frozen_quality_suite_rejects_manifest_mutation(tmp_path):
    source = Path(__file__).resolve().parents[1] / "evaluation" / "quality_v1"
    copied = tmp_path / "quality_v1"
    import shutil

    shutil.copytree(source, copied)
    manifest_path = copied / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["cases"][0]["question"] += " เพิ่มเติม"
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="manifest hash mismatch"):
        verify_quality_suite_lock(manifest_path)


def test_p0_1_holdout_is_separate_and_never_smoke_selected():
    root = Path(__file__).resolve().parents[1] / "evaluation" / "quality_holdout"
    manifest = QualityManifest.model_validate_json(
        (root / "manifest.json").read_text(encoding="utf-8")
    )

    assert manifest.holdout is True
    assert manifest.suite_version == "1.0.1-holdout"
    assert len(manifest.cases) == 13
    assert verify_quality_suite_lock(root / "manifest.json").suite_version == (
        "1.0.1-holdout"
    )
    assert manifest.cases_for_mode("full") == manifest.cases
    with pytest.raises(ValueError, match="no smoke cases"):
        manifest.cases_for_mode("smoke")


@pytest.mark.asyncio
async def test_holdout_runner_requires_explicit_opt_in(tmp_path):
    root = Path(__file__).resolve().parents[1] / "evaluation" / "quality_holdout"
    output = tmp_path / "holdout.json"

    code = await run_quality(
        manifest_path=root / "manifest.json",
        organization_id="00000000-0000-0000-0000-000000000000",
        bot_id="00000000-0000-0000-0000-000000000000",
        mode="full",
        output=output,
    )

    assert code == EXIT_INVALID_INPUT
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["error_type"] == "manifest_invalid"
    assert "--allow-holdout" in report["error"]


def test_quality_v1_corpus_covers_native_scanned_and_mixed_pdfs():
    root = Path(__file__).resolve().parents[1] / "evaluation" / "quality_v1" / "corpus"

    with fitz.open(root / "employee-policy-th.pdf") as native_pdf:
        assert all(page.get_text().strip() for page in native_pdf)
    with fitz.open(root / "finance-policy-th.pdf") as scanned_pdf:
        assert all(not page.get_text().strip() for page in scanned_pdf)
    with fitz.open(root / "sundae-product-guide-th.pdf") as mixed_pdf:
        has_text = [bool(page.get_text().strip()) for page in mixed_pdf]
        assert has_text == [True, False, True, False]


def test_report_enforces_ocr_success_coverage_and_cer_thresholds():
    manifest = _manifest()
    result = evaluate_quality_case(manifest.cases[0], _turn(), _bindings())

    report = build_quality_report(
        manifest=manifest,
        mode="full",
        corpus=list(_bindings().values()),
        results=[result],
        ocr_summary={
            "success_rate": 0.8,
            "coverage_ratio": 0.9,
            "weighted_cer": 0.25,
        },
    )

    assert report.passed is False
    assert any("ocr_success_rate" in violation for violation in report.violations)
    assert any("ocr_page_coverage" in violation for violation in report.violations)
    assert any("ocr_weighted_cer" in violation for violation in report.violations)
