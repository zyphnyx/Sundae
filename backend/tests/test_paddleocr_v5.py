from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from docling.datamodel.accelerator_options import (
    AcceleratorDevice,
    AcceleratorOptions,
)

from app.core.config import Settings
from app.services.docling_parser import _build_document_converter
from app.services.paddleocr_v5 import (
    PaddleOcrV5ThaiOptions,
    PaddleOcrV5ThaiPdfPipeline,
    _box_from_value,
    _prediction_rows,
    _reader_kwargs,
)


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "supabase_url": "http://localhost:54321",
        "supabase_service_role_key": "test-service-role-key",
        "supabase_jwt_secret": "test-jwt-secret",
    }
    values.update(overrides)
    return Settings(**values)


def test_reader_is_pinned_to_thai_ppocrv5() -> None:
    options = PaddleOcrV5ThaiOptions()
    accelerator = AcceleratorOptions(
        num_threads=4,
        device=AcceleratorDevice.CPU,
    )

    kwargs = _reader_kwargs(options, accelerator)

    assert "lang" not in kwargs
    assert "ocr_version" not in kwargs
    assert kwargs["text_detection_model_name"] == "PP-OCRv5_mobile_det"
    assert kwargs["text_recognition_model_name"] == "th_PP-OCRv5_mobile_rec"
    assert kwargs["device"] == "cpu"
    assert kwargs["engine"] == "paddle_static"
    assert kwargs["enable_mkldnn"] is False
    assert kwargs["cpu_threads"] == 4
    assert kwargs["use_doc_orientation_classify"] is False
    assert kwargs["use_doc_unwarping"] is False
    assert kwargs["use_textline_orientation"] is False


def test_prediction_rows_read_paddle_json_and_normalize_thai_text() -> None:
    result = SimpleNamespace(
        json={
            "res": {
                "rec_texts": ["ก\u0e4d\u0e32หนด cafe\u0301", "ignored"],
                "rec_scores": [0.91, 0.2],
                "rec_boxes": [[10, 20, 110, 45], [10, 50, 80, 75]],
            }
        }
    )

    rows = list(_prediction_rows([result]))

    # NFC composes Latin accents while preserving Thai's valid decomposed
    # Nikhahit + Sara Aa sequence instead of dropping either code point.
    assert rows[0][0] == "ก\u0e4d\u0e32หนด café"
    assert rows[0][1] == 0.91
    assert _box_from_value(rows[0][2]) == (10.0, 20.0, 110.0, 45.0)


def test_polygon_boxes_are_reduced_to_bounding_rectangles() -> None:
    assert _box_from_value([[8, 4], [20, 5], [19, 12], [7, 11]]) == (
        7.0,
        4.0,
        20.0,
        12.0,
    )
    assert _box_from_value([1, 2, 1, 8]) is None


def test_docling_converter_uses_custom_ppocr_pipeline_for_pdf_and_images() -> None:
    with patch("docling.document_converter.DocumentConverter") as constructor:
        constructor.return_value = object()
        _build_document_converter(
            _settings(
                docling_paddleocr_confidence_threshold=0.42,
                docling_paddleocr_recognition_batch_size=8,
            )
        )

    format_options = constructor.call_args.kwargs["format_options"]
    for option in format_options.values():
        assert option.pipeline_cls is PaddleOcrV5ThaiPdfPipeline
        assert isinstance(option.pipeline_options.ocr_options, PaddleOcrV5ThaiOptions)
        assert option.pipeline_options.ocr_options.confidence_threshold == 0.42
        assert option.pipeline_options.ocr_options.text_recognition_batch_size == 8
