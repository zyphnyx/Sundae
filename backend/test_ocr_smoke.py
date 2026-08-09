"""Model-free guards for the single PP-OCRv5 production ingestion path.

Real OCR quality is evaluated with ``scripts.evaluate_ocr_corpus`` and a
versioned corpus; this file intentionally does not claim model-quality coverage.
"""

from __future__ import annotations

import inspect

from app.core.config import Settings
from app.services import document_ingestion


def _settings() -> Settings:
    return Settings(
        supabase_url="http://localhost:54321",
        supabase_service_role_key="test-service-role-key",
        supabase_jwt_secret="test-jwt-secret",
    )


def test_production_ocr_defaults_to_docling_only() -> None:
    settings = _settings()

    assert settings.document_parser_mode == "docling"
    assert settings.docling_enable_heading_recovery is False
    assert settings.docling_paddleocr_confidence_threshold == 0.35


def test_ingestion_has_no_fallback_document_parser() -> None:
    source = inspect.getsource(document_ingestion)

    assert "ocr_service" not in source
    assert "extract_text_from_pdf" not in source
