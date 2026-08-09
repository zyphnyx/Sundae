"""PP-OCRv5 Thai adapter for Docling's standard PDF pipeline.

Docling does not ship a PaddleOCR engine.  This module implements the small
``BaseOcrModel`` contract so Sundae can keep Docling's layout, table, and page
provenance stages while using the Thai-specific PP-OCRv5 recognition model.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import unicodedata
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy
from pydantic import ConfigDict, Field

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import Page
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import OcrOptions
from docling.models.base_ocr_model import BaseOcrModel
from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline
from docling.utils.accelerator_utils import decide_device
from docling.utils.profiling import TimeRecorder
from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.page import BoundingRectangle, TextCell

logger = logging.getLogger(__name__)


class PaddleOcrV5ThaiOptions(OcrOptions):
    """Validated configuration for the Thai/English PP-OCRv5 pipeline."""

    kind: ClassVar[Literal["paddleocr_v5_th"]] = "paddleocr_v5_th"
    lang: list[str] = Field(default_factory=lambda: ["th", "en"])
    confidence_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    text_detection_model_name: str = "PP-OCRv5_mobile_det"
    text_recognition_model_name: str = "th_PP-OCRv5_mobile_rec"
    text_detection_model_dir: str | None = None
    text_recognition_model_dir: str | None = None
    text_recognition_batch_size: int = Field(default=6, ge=1, le=128)

    model_config = ConfigDict(extra="forbid", protected_namespaces=())


def _paddle_device(accelerator_options: AcceleratorOptions) -> str:
    device = decide_device(accelerator_options.device)
    if not device.startswith("cuda"):
        return "cpu"
    try:
        import paddle

        if paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
            return "gpu:0"
    except Exception:  # pragma: no cover - platform/runtime-specific guard
        logger.warning("Unable to inspect Paddle CUDA support; using CPU OCR.")
    logger.warning(
        "CUDA was requested but the installed PaddlePaddle runtime has no CUDA; "
        "using CPU for PP-OCRv5."
    )
    return "cpu"


def _reader_kwargs(
    options: PaddleOcrV5ThaiOptions,
    accelerator_options: AcceleratorOptions,
) -> dict[str, Any]:
    device = _paddle_device(accelerator_options)
    kwargs: dict[str, Any] = {
        # Explicit names pin both stages. PaddleOCR ignores lang/ocr_version
        # when names are supplied, so do not pass those redundant selectors.
        "text_detection_model_name": options.text_detection_model_name,
        "text_recognition_model_name": options.text_recognition_model_name,
        "text_recognition_batch_size": options.text_recognition_batch_size,
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
        "device": device,
        "engine": "paddle_static",
        "cpu_threads": accelerator_options.num_threads,
    }
    if device == "cpu":
        # PaddlePaddle 3.3.1 on Windows can fail inside oneDNN while loading the
        # PP-OCRv5 detector. The plain Paddle static runner is slower but stable
        # and matches the Linux/Windows deployment contract.
        kwargs["enable_mkldnn"] = False
    if options.text_detection_model_dir:
        kwargs["text_detection_model_dir"] = options.text_detection_model_dir
    if options.text_recognition_model_dir:
        kwargs["text_recognition_model_dir"] = options.text_recognition_model_dir
    return kwargs


def _build_reader(
    options: PaddleOcrV5ThaiOptions,
    accelerator_options: AcceleratorOptions,
) -> Any:
    # Each isolated ingestion worker is short-lived. Avoid repeating PaddleX's
    # model-hoster connectivity probe; missing official models can still be
    # downloaded from its selected default source.
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "1")
    try:
        from paddleocr import PaddleOCR
    except ImportError as exc:  # pragma: no cover - deployment packaging guard
        raise ImportError(
            "PP-OCRv5 Thai requires paddleocr and paddlepaddle. "
            "Install backend/requirements.txt before starting ingestion."
        ) from exc
    return PaddleOCR(**_reader_kwargs(options, accelerator_options))


def _result_payload(result: Any) -> Mapping[str, Any]:
    raw = getattr(result, "json", result)
    if callable(raw):
        raw = raw()
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, Mapping):
        return {}
    nested = raw.get("res")
    return nested if isinstance(nested, Mapping) else raw


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return list(value)
    return []


def _box_from_value(value: Any) -> tuple[float, float, float, float] | None:
    points = _as_list(value)
    if len(points) == 4 and all(isinstance(item, (int, float)) for item in points):
        left, top, right, bottom = (float(item) for item in points)
    else:
        xy_points = [_as_list(point) for point in points]
        xy_points = [
            point
            for point in xy_points
            if len(point) >= 2
            and isinstance(point[0], (int, float))
            and isinstance(point[1], (int, float))
        ]
        if not xy_points:
            return None
        x_values = [float(point[0]) for point in xy_points]
        y_values = [float(point[1]) for point in xy_points]
        left, top, right, bottom = (
            min(x_values),
            min(y_values),
            max(x_values),
            max(y_values),
        )
    if not all(math.isfinite(item) for item in (left, top, right, bottom)):
        return None
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def _prediction_rows(results: Iterable[Any]) -> Iterator[tuple[str, float, Any]]:
    for result in results:
        payload = _result_payload(result)
        texts = _as_list(payload.get("rec_texts"))
        scores = _as_list(payload.get("rec_scores"))
        boxes = _as_list(payload.get("rec_boxes"))
        if not boxes:
            boxes = _as_list(payload.get("rec_polys"))
        for index, text in enumerate(texts):
            if index >= len(scores) or index >= len(boxes):
                break
            if not isinstance(text, str) or isinstance(scores[index], bool):
                continue
            try:
                score = float(scores[index])
            except (TypeError, ValueError):
                continue
            yield unicodedata.normalize("NFC", text).strip(), score, boxes[index]


class PaddleOcrV5ThaiModel(BaseOcrModel):
    """Run PP-OCRv5 Thai and return Docling-native OCR text cells."""

    def __init__(
        self,
        *,
        enabled: bool,
        artifacts_path: Path | None,
        options: PaddleOcrV5ThaiOptions,
        accelerator_options: AcceleratorOptions,
    ) -> None:
        super().__init__(
            enabled=enabled,
            artifacts_path=artifacts_path,
            options=options,
            accelerator_options=accelerator_options,
        )
        self.options: PaddleOcrV5ThaiOptions
        self.scale = 3.0  # 72 DPI PDF coordinates -> 216 DPI OCR input.
        self.reader = (
            _build_reader(options, accelerator_options) if self.enabled else None
        )

    def __call__(
        self,
        conv_res: ConversionResult,
        page_batch: Iterable[Page],
    ) -> Iterable[Page]:
        if not self.enabled:
            yield from page_batch
            return

        assert self.reader is not None
        for page in page_batch:
            assert page._backend is not None
            if not page._backend.is_valid():
                yield page
                continue

            with TimeRecorder(conv_res, "ocr"):
                ocr_rects = self.get_ocr_rects(page)
                all_cells: list[TextCell] = []
                for ocr_rect in ocr_rects:
                    if ocr_rect.area() == 0:
                        continue
                    image = page._backend.get_page_image(
                        scale=self.scale,
                        cropbox=ocr_rect,
                    )
                    image_array = numpy.asarray(image.convert("RGB"))
                    predictions = self.reader.predict(image_array)
                    for text, confidence, raw_box in _prediction_rows(predictions):
                        if not text or confidence < self.options.confidence_threshold:
                            continue
                        box = _box_from_value(raw_box)
                        if box is None:
                            continue
                        left, top, right, bottom = box
                        page_box = BoundingBox(
                            l=(left / self.scale) + ocr_rect.l,
                            t=(top / self.scale) + ocr_rect.t,
                            r=(right / self.scale) + ocr_rect.l,
                            b=(bottom / self.scale) + ocr_rect.t,
                            coord_origin=CoordOrigin.TOPLEFT,
                        )
                        all_cells.append(
                            TextCell(
                                index=len(all_cells),
                                text=text,
                                orig=text,
                                from_ocr=True,
                                confidence=confidence,
                                rect=BoundingRectangle.from_bounding_box(page_box),
                            )
                        )
                    del image_array
                    del image

                self.post_process_cells(all_cells, page)
            yield page

    @classmethod
    def get_options_type(cls) -> type[OcrOptions]:
        return PaddleOcrV5ThaiOptions


class PaddleOcrV5ThaiPdfPipeline(StandardPdfPipeline):
    """Standard Docling pipeline with only its OCR stage replaced."""

    def _make_ocr_model(self, artifacts_path: Path | None) -> Any:
        options = self.pipeline_options.ocr_options
        if not isinstance(options, PaddleOcrV5ThaiOptions):
            raise TypeError("PaddleOcrV5ThaiPdfPipeline requires PaddleOcrV5ThaiOptions.")
        return PaddleOcrV5ThaiModel(
            enabled=self.pipeline_options.do_ocr,
            artifacts_path=artifacts_path,
            options=options,
            accelerator_options=self.pipeline_options.accelerator_options,
        )


_STANDALONE_READER_LOCK = threading.Lock()
_STANDALONE_READERS: dict[tuple[object, ...], Any] = {}


def ocr_image_text(
    image: Any,
    *,
    options: PaddleOcrV5ThaiOptions,
    accelerator_options: AcceleratorOptions,
) -> str:
    """OCR one PIL image for the optional same-engine heading repair pass."""

    key = (
        _paddle_device(accelerator_options),
        options.text_detection_model_name,
        options.text_recognition_model_name,
        options.text_detection_model_dir,
        options.text_recognition_model_dir,
        options.text_recognition_batch_size,
    )
    with _STANDALONE_READER_LOCK:
        reader = _STANDALONE_READERS.get(key)
        if reader is None:
            reader = _build_reader(options, accelerator_options)
            _STANDALONE_READERS[key] = reader

    rows = _prediction_rows(reader.predict(numpy.asarray(image.convert("RGB"))))
    return "\n".join(
        text
        for text, confidence, _ in rows
        if text and confidence >= options.confidence_threshold
    )
