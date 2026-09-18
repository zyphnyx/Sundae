# PROPOSED PLAN: Sundae System Upgrade (Native IBM Docling & UX Upgrade)

This plan outlines the integration of **Native IBM Docling** for high-quality document parsing and OCR in Sundae. This design utilizes your existing database schema, requiring **zero SQL migrations** while maximizing RAG quality through structured Markdown parsing.

---

## 1. Backend & OCR Engine Upgrade (IBM Docling Integration)

### 1.1 Dependency Changes (backend/requirements.txt)
* **Remove:** `rapidocr-onnxruntime>=1.2.0`
* **Add:** `docling>=2.18.0`
* **Hardware Acceleration (RAM 32GB, VRAM 8GB):**
  PyTorch (CPU version) is typically installed by default via pip. To utilize CUDA-based GPU acceleration on Windows for a massive throughput speedup (up to 6x), install the CUDA-enabled version of PyTorch in your virtual environment:
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`

### 1.2 OCR/Parsing Service Configuration (backend/app/services/ocr_service.py)
We will remove the deprecated RapidOCR code and implement a singleton `Docling` document converter service, configured to manage hardware resources safely:
```python
import torch
import logging
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, AcceleratorOptions, AcceleratorDevice, EasyOcrOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

logger = logging.getLogger(__name__)

# ── Hardware Accelerator Detection ─────────────────────────────────
if torch.cuda.is_available():
    device = AcceleratorDevice.CUDA
    logger.info("CUDA is available! Using GPU acceleration for IBM Docling.")
else:
    device = AcceleratorDevice.CPU
    logger.info("CUDA is not available. Falling back to CPU for IBM Docling.")

# ── Pipeline Options (Resource Constraints for Stability) ──────────
pipeline_options = PdfPipelineOptions()
pipeline_options.accelerator_options.device = device
pipeline_options.accelerator_options.num_threads = 4  # Limit threads to prevent CPU spikes on host system

# Configure EasyOCR within Docling to support Thai and English
ocr_options = EasyOcrOptions()
ocr_options.lang = ["th", "en"]
pipeline_options.ocr_options = ocr_options

# ── DocumentConverter Singleton ───────────────────────────────────
doc_converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
    }
)
```

---

## 2. Native Docling Parsing & Page Metadata Mapping

We will leverage Docling's **Provenance** (element origin mapping) to capture the physical page numbers for parsed sections and tables, inserting them into your existing `page_start` and `page_end` database columns:

### 2.1 Extraction and Page Index Mapping (ocr_service.py)
```python
from io import BytesIO
from docling.datamodel.base_models import DocumentStream

def convert_document_to_markdown_chunks(file_bytes: bytes, file_name: str) -> list[dict]:
    """Convert incoming document bytes to Markdown chunks using Docling.
    Maintains page references mapped to existing columns without schema modifications.
    """
    stream = DocumentStream(name=file_name, stream=BytesIO(file_bytes))
    result = doc_converter.convert(stream)
    doc = result.document
    
    chunks = []
    # Use Docling's HybridChunker for structured, semantic document splitting
    from docling.chunking import HybridChunker
    chunker = HybridChunker()
    
    doc_chunks = chunker.chunk(doc)
    
    for idx, chunk in enumerate(doc_chunks):
        # Serialize chunk into clean, structured Markdown (preserving tables, bullet lists, headers)
        text_content = chunker.serialize(chunk)
        
        page_start = 1
        page_end = 1
        
        if chunk.meta.doc_items:
            # Inspect first and last elements in this chunk to determine page range
            first_item = chunk.meta.doc_items[0]
            last_item = chunk.meta.doc_items[-1]
            
            if first_item.prov:
                page_start = first_item.prov[0].page_no
            if last_item.prov:
                page_end = last_item.prov[0].page_no
                
        chunks.append({
            "chunk_index": idx,
            "text": text_content,
            "page_start": page_start,
            "page_end": page_end
        })
        
    return chunks
```

---

## 3. Ingestion Pipeline Adjustments for Direct Image Uploads (document.py)

We will update the `/api/documents/upload` endpoint to support direct image files (PNG, JPG, etc.) alongside PDFs:
1. **MIME Types & Magic Bytes Verification:**
   * Allow `application/pdf`, `image/png`, `image/jpeg`, `image/jpg`, `image/webp`.
   * Add magic bytes checks for images (PNG: `\x89PNG\r\n\x1a\n`, JPEG: `\xff\xd8\xff`).
2. **Parsing Routing:**
   * Route incoming bytes through `convert_document_to_markdown_chunks()`, saving image files under `{organization_id}/{document_id}.<ext>` in Supabase storage bucket.

---

## 4. Frontend UI/UX & i18n Translations

We will update `frontend/src/pages/KnowledgeBasePage.tsx` and translation files:
* **Support New File Types:** Update the upload input tag `accept` attribute to: `.pdf, image/png, image/jpeg, image/jpg, image/webp`.
* **File Icon Indicators:** Detect `mime_type` and render image-specific icons (e.g., `PhotoImageIcon`) instead of PDF icons.
* **i18n Translations (th.json / en.json):** Update warning text and banners:
  * `"kb.pdfOnlyNotice"`: "Supports PDF documents (scanned/text-based) and PNG, JPG, JPEG, WEBP images"
  * `"kb.invalidFileTypeWarning"`: "Only PDF files and images (PNG, JPG, JPEG, WEBP) are supported."
  * `"kb.uploadFailed"`: "Failed to upload and parse document. Please try again."
  * `"kb.dragDrop"`: "Drag & drop PDF files or images here"
