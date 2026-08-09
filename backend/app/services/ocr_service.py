"""Optional same-engine OCR helper for bounded heading recovery.

The canonical ingestion engine is PP-OCRv5 Thai.  This helper deliberately
uses the same model and exists only for the disabled-by-default heading repair
pass in ``docling_parser``; it is not a fallback document parser.
"""

from __future__ import annotations

from typing import Any

from app.core.config import get_settings


def ocr_page_image(image: Any) -> str:
    """Return PP-OCRv5 Thai text from one PIL image."""

    from docling.datamodel.accelerator_options import (
        AcceleratorDevice,
        AcceleratorOptions,
    )

    from app.services.paddleocr_v5 import (
        PaddleOcrV5ThaiOptions,
        ocr_image_text,
    )

    settings = get_settings()
    requested_device = settings.docling_device.lower()
    device = (
        AcceleratorDevice.CUDA
        if requested_device == "cuda"
        else AcceleratorDevice.CPU
    )
    accelerator_options = AcceleratorOptions(
        num_threads=settings.docling_num_threads,
        device=device,
    )
    options = PaddleOcrV5ThaiOptions(
        lang=["th", "en"],
        confidence_threshold=settings.docling_paddleocr_confidence_threshold,
        text_detection_model_dir=(
            settings.docling_paddleocr_detection_model_directory
        ),
        text_recognition_model_dir=(
            settings.docling_paddleocr_recognition_model_directory
        ),
        text_recognition_batch_size=(
            settings.docling_paddleocr_recognition_batch_size
        ),
        force_full_page_ocr=True,
    )
    return ocr_image_text(
        image,
        options=options,
        accelerator_options=accelerator_options,
    )
