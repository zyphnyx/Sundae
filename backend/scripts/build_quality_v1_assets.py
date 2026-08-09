"""Build the redacted Thai Quality Gate v1 corpus and 60-case manifest.

The generated corpus intentionally covers native, scanned, and mixed PDFs.
Set SUNDAE_THAI_FONT to a Thai-capable TTF/OTF on non-Windows hosts.

Suite v1.0.1 is frozen after its lock file is created. Any intentional fixture
change must be published as a new suite version instead of rewriting history.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import fitz
from PIL import Image, ImageDraw, ImageFont
from pythainlp.tokenize import word_tokenize


QUALITY_SUITE_VERSION = "1.0.1"


DOCUMENTS = {
    "employee": ("employee-policy-th.pdf", "นโยบายพนักงานซันเดย์", "native"),
    "finance": ("finance-policy-th.pdf", "นโยบายการเงินและจัดซื้อ", "scanned"),
    "security": (
        "security-engineering-policy-th.pdf",
        "นโยบายความปลอดภัยและวิศวกรรม",
        "native",
    ),
    "product": ("sundae-product-guide-th.pdf", "คู่มือผลิตภัณฑ์ Sundae", "mixed"),
    "rag": ("rag-quality-spec-th.pdf", "ข้อกำหนดคุณภาพ RAG", "native"),
}

ANSWER_RANGES = {
    "employee": range(1, 6),
    "finance": range(6, 11),
    "security": range(11, 17),
    "product": range(17, 25),
    "rag": range(25, 31),
}


def _font_path() -> Path:
    configured = os.getenv("SUNDAE_THAI_FONT")
    candidates = [
        Path(configured) if configured else None,
        Path(r"C:\Windows\Fonts\tahoma.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf"),
        Path("/usr/share/fonts/truetype/tlwg/Garuda.ttf"),
    ]
    for candidate in candidates:
        if candidate and candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Thai font not found. Set SUNDAE_THAI_FONT to a Thai-capable TTF/OTF."
    )


def _doc_alias(answer_number: int) -> str:
    for alias, numbers in ANSWER_RANGES.items():
        if answer_number in numbers:
            return alias
    raise ValueError(f"No corpus mapping for ANS-{answer_number:03d}")


def _page_for(answer_number: int, alias: str) -> int:
    start = min(ANSWER_RANGES[alias])
    return 1 + (answer_number - start) // 2


def _numeric_identifiers(keywords: list[str]) -> list[str]:
    identifiers: list[str] = []
    for keyword in keywords:
        if re.search(r"\d", keyword) and len(keyword.strip()) >= 3:
            identifiers.append(keyword.strip())
    return list(dict.fromkeys(identifiers))


def _extra_cases() -> list[dict]:
    return [
        {
            "id": "STRUCT-001",
            "question": "หมวดที่ 1 ของนโยบายพนักงานกล่าวถึงอะไรบ้าง?",
            "behavior": "answer",
            "expected_intent": "SECTION_LOOKUP",
            "expected_answer_contract": "DIRECT",
            "evidence_targets": [{"document_alias": "employee", "pages": [1]}],
            "required_keywords": ["ลาพักร้อน", "เวลาทำงาน"],
            "forbidden_keywords": [],
            "exact_identifiers": ["หมวดที่ 1"],
            "min_citations": 1,
            "critical": True,
            "smoke": True,
            "tags": ["section_lookup", "thai", "native"],
        },
        {
            "id": "STRUCT-002",
            "question": "ข้อ 17 ระบุข้อจำกัดของไฟล์ PDF ว่าอย่างไร?",
            "behavior": "answer",
            "expected_intent": "SECTION_LOOKUP",
            "expected_answer_contract": "DIRECT",
            "evidence_targets": [{"document_alias": "product", "pages": [1]}],
            "required_keywords": ["PDF", "50 MB"],
            "forbidden_keywords": ["ไม่จำกัดขนาด"],
            "exact_identifiers": ["ข้อ 17", "50 MB"],
            "min_citations": 1,
            "critical": True,
            "smoke": True,
            "tags": ["section_lookup", "identifier", "mixed_pdf"],
        },
        {
            "id": "STRUCT-003",
            "question": "เอกสารคู่มือผลิตภัณฑ์ Sundae ครอบคลุมหัวข้ออะไรบ้าง?",
            "behavior": "answer",
            "expected_intent": "DOCUMENT_OUTLINE",
            "expected_answer_contract": "DIRECT",
            "evidence_targets": [
                {"document_alias": "product", "pages": [1, 2, 3, 4]}
            ],
            "required_keywords": ["Knowledge Base", "บอท", "LINE", "Inbox"],
            "forbidden_keywords": [],
            "exact_identifiers": [],
            "min_citations": 2,
            "critical": True,
            "smoke": True,
            "tags": ["document_outline", "coverage", "mixed_pdf"],
        },
        {
            "id": "STRUCT-004",
            "question": "ช่วยบอกหน่อยว่า Sundae คืออะไร",
            "behavior": "answer",
            "expected_intent": "FACT_QA",
            "expected_answer_contract": "ENTITY_OVERVIEW",
            "evidence_targets": [{"document_alias": "product", "pages": [1]}],
            "required_keywords": ["ระบบจัดการความรู้", "เอกสาร"],
            "forbidden_keywords": ["ไอศกรีม"],
            "exact_identifiers": [],
            "min_citations": 1,
            "critical": True,
            "smoke": True,
            "tags": ["entity_overview", "native"],
        },
        {
            "id": "STRUCT-005",
            "question": "PDF แบบ native และ PDF แบบสแกนต่างกันอย่างไรใน Sundae?",
            "behavior": "answer",
            "expected_intent": "COMPARISON",
            "expected_answer_contract": "DIRECT",
            "evidence_targets": [{"document_alias": "product", "pages": [1]}],
            "required_keywords": ["native", "สแกน", "OCR"],
            "forbidden_keywords": ["รองรับเฉพาะ native"],
            "exact_identifiers": [],
            "min_citations": 1,
            "critical": True,
            "smoke": True,
            "tags": ["comparison", "ocr", "mixed_pdf"],
        },
    ]


def build_manifest(legacy_cases: list[dict]) -> tuple[dict, dict[str, dict[int, list[str]]]]:
    cases: list[dict] = []
    page_lines: dict[str, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))

    for item in legacy_cases:
        checks = item["eval_checks"]
        category = item["category"]
        if category == "answerable":
            number = int(item["id"].split("-")[1])
            alias = _doc_alias(number)
            page = _page_for(number, alias)
            evidence = [{"document_alias": alias, "pages": [page]}]
            behavior = "answer"
            page_lines[alias][page].append(
                f"ข้อ {number}. {item['expected_answer']}"
            )
        elif category == "unanswerable":
            number = int(item["id"].split("-")[1])
            evidence = []
            behavior = "refuse"
        else:
            number = int(item["id"].split("-")[1])
            ambiguous_map = {
                1: ["employee"],
                2: ["finance", "security", "employee"],
                3: ["product"],
                4: ["rag"],
                5: ["product"],
                6: ["product"],
                7: ["security"],
                8: ["product"],
                9: ["product"],
                10: ["rag"],
            }
            evidence = [
                {"document_alias": alias, "pages": []}
                for alias in ambiguous_map[number]
            ]
            behavior = "clarify"

        expected_keywords = checks["expected_keywords"] if behavior == "answer" else []
        cases.append(
            {
                "id": item["id"],
                "question": item["question"],
                "behavior": behavior,
                "expected_intent": "FACT_QA" if behavior == "answer" else None,
                "expected_answer_contract": "DIRECT" if behavior == "answer" else None,
                "evidence_targets": evidence,
                "required_keywords": expected_keywords,
                "forbidden_keywords": checks["forbidden_keywords"],
                "exact_identifiers": _numeric_identifiers(expected_keywords),
                "min_citations": 1 if behavior == "answer" else 0,
                "critical": (
                    bool(_numeric_identifiers(expected_keywords))
                    or item["id"] in {"UNANS-007", "UNANS-010", "UNANS-012", "UNANS-013"}
                ),
                "smoke": (
                    (category == "answerable" and number in {1, 4, 7, 11, 14, 17, 21, 25, 30})
                    or (category == "unanswerable" and number in {1, 7, 10})
                    or (category == "ambiguous" and number in {1, 2, 9})
                ),
                "tags": [category, "thai"],
            }
        )

    # Add explicit overview text and section headings used by structural cases.
    page_lines["employee"][1].insert(
        0, "หมวดที่ 1 สิทธิการลาและเวลาทำงาน ครอบคลุมลาพักร้อนและเวลาทำงานปกติ"
    )
    page_lines["product"][1].insert(
        0,
        "Sundae เป็นระบบจัดการความรู้จากเอกสารสำหรับตอบคำถามแบบอ้างอิงหลักฐาน "
        "รองรับ PDF แบบ native และ PDF แบบสแกน โดยไฟล์สแกนผ่านกระบวนการ OCR "
        "และจำกัดขนาดไฟล์ PDF สูงสุด 50 MB",
    )

    cases.extend(_extra_cases())
    manifest = {
        "schema_version": "1",
        "suite_name": "sundae-thai-rag-quality",
        "suite_version": QUALITY_SUITE_VERSION,
        "corpus": [
            {
                "alias": alias,
                "filename": filename,
                "expected_pages": max(page_lines[alias]),
                "required": True,
            }
            for alias, (filename, _title, _kind) in DOCUMENTS.items()
        ],
        "cases": cases,
        "thresholds": {
            "critical_pass_rate": 1.0,
            "intent_accuracy": 0.95,
            "page_recall_at_5": 0.95,
            "answer_accuracy": 0.95,
            "refusal_accuracy": 0.95,
            "citation_validity": 1.0,
            "exact_identifier_accuracy": 0.99,
            "max_forbidden_keyword_violations": 0,
            "ocr_success_rate": 1.0,
            "ocr_page_coverage": 1.0,
            "ocr_max_weighted_cer": 0.05,
            "ocr_baseline_weighted_cer": 0.013435114503816794,
            "ocr_max_cer_regression": 0.01,
        },
        "ocr_manifest": "ocr_manifest.json",
    }
    return manifest, page_lines


def _native_page_pdf(
    output: Path,
    *,
    title: str,
    page_number: int,
    lines: list[str],
    font_path: Path,
) -> None:
    document = fitz.open()
    page = document.new_page(width=595, height=842)
    font = fitz.Font(fontfile=str(font_path))

    def insert(text: str, x: float, y: float, size: float, color: tuple[float, float, float]) -> None:
        page.insert_text(
            (x, y),
            text,
            fontname="sundae-thai",
            fontfile=str(font_path),
            fontsize=size,
            color=color,
        )

    def wrap_native(text: str, size: float, width: float) -> list[str]:
        wrapped: list[str] = []
        current = ""
        for token in word_tokenize(text, engine="newmm", keep_whitespace=True):
            candidate = current + token
            if current and font.text_length(candidate, fontsize=size) > width:
                wrapped.append(current.rstrip())
                current = token.lstrip()
            else:
                current = candidate
        if current:
            wrapped.append(current.rstrip())
        return wrapped

    insert(title, 45, 65, 22, (0.42, 0.25, 0.11))
    insert(f"หน้า {page_number}", 45, 95, 13, (0.51, 0.33, 0.18))
    y = 132.0
    for paragraph in lines:
        for wrapped in wrap_native(paragraph, 11.5, 505):
            insert(wrapped, 45, y, 11.5, (0.09, 0.13, 0.16))
            y += 17
        y += 10
    if y > 775:
        raise ValueError(f"Native fixture page overflowed: {title} page {page_number}")
    document.save(output, garbage=4, deflate=True)
    document.close()


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    output: list[str] = []
    current = ""
    for token in word_tokenize(text, engine="newmm", keep_whitespace=True):
        candidate = current + token
        if current and draw.textlength(candidate, font=font) > width:
            output.append(current.rstrip())
            current = token.lstrip()
        else:
            current = candidate
    if current:
        output.append(current.rstrip())
    return output


def _scanned_page_pdf(
    output: Path,
    *,
    title: str,
    page_number: int,
    lines: list[str],
    font_path: Path,
) -> None:
    image = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(image)
    heading = ImageFont.truetype(str(font_path), 42)
    subheading = ImageFont.truetype(str(font_path), 27)
    body_font = ImageFont.truetype(str(font_path), 28)
    draw.text((80, 70), title, font=heading, fill="#6b3f1d")
    draw.text((80, 135), f"หน้า {page_number}", font=subheading, fill="#82552f")
    y = 205
    for paragraph in lines:
        for wrapped in _wrap(draw, paragraph, body_font, 1080):
            draw.text((80, y), wrapped, font=body_font, fill="#17202a")
            y += 43
        y += 22
    image.save(output, "PDF", resolution=150.0, quality=88)


def build_corpus(
    output_dir: Path,
    page_lines: dict[str, dict[int, list[str]]],
    font_path: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sundae-quality-") as temp_name:
        temp_dir = Path(temp_name)
        for alias, (filename, title, kind) in DOCUMENTS.items():
            page_paths: list[Path] = []
            for page_number in sorted(page_lines[alias]):
                page_path = temp_dir / f"{alias}-{page_number}.pdf"
                page_kind = kind
                if kind == "mixed":
                    page_kind = "native" if page_number % 2 else "scanned"
                renderer = _native_page_pdf if page_kind == "native" else _scanned_page_pdf
                renderer(
                    page_path,
                    title=title,
                    page_number=page_number,
                    lines=page_lines[alias][page_number],
                    font_path=font_path,
                )
                page_paths.append(page_path)

            merged = fitz.open()
            for page_path in page_paths:
                with fitz.open(page_path) as page_document:
                    merged.insert_pdf(page_document)
            merged.set_metadata(
                {
                    "title": title,
                    "subject": "Synthetic redacted corpus for Sundae Quality Gate v1",
                    "author": "Sundae",
                }
            )
            merged.save(output_dir / filename, garbage=4, deflate=True)
            merged.close()


def build_ocr_labels(
    output_dir: Path,
    page_lines: dict[str, dict[int, list[str]]],
) -> None:
    truth_dir = output_dir / "ground_truth"
    truth_dir.mkdir(parents=True, exist_ok=True)
    documents: list[dict] = []
    for alias, (filename, title, _kind) in DOCUMENTS.items():
        truth_lines: list[str] = []
        for page_number in sorted(page_lines[alias]):
            truth_lines.extend(
                [
                    title,
                    f"หน้า {page_number}",
                    *page_lines[alias][page_number],
                ]
            )
        truth_path = truth_dir / f"{alias}.txt"
        truth_path.write_text("\n".join(truth_lines) + "\n", encoding="utf-8")
        documents.append(
            {
                "id": alias,
                "path": f"corpus/{filename}",
                "ground_truth": f"ground_truth/{alias}.txt",
                "expected_page_count": max(page_lines[alias]),
            }
        )
    (output_dir / "ocr_manifest.json").write_text(
        json.dumps({"documents": documents}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Quality Gate v1 assets")
    parser.add_argument(
        "--legacy",
        type=Path,
        default=Path(__file__).with_name("eval_set_sundae_rag_quality.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "evaluation" / "quality_v1",
    )
    args = parser.parse_args()

    lock_path = args.output_dir / "SUITE.lock.json"
    if lock_path.exists():
        raise SystemExit(
            f"Quality suite is frozen by {lock_path}. "
            "Create a new suite version before rebuilding assets."
        )

    legacy_cases = json.loads(args.legacy.read_text(encoding="utf-8"))
    manifest, page_lines = build_manifest(legacy_cases)
    if len(manifest["cases"]) != 60:
        raise ValueError(f"Quality v1 must contain exactly 60 cases, got {len(manifest['cases'])}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir = args.output_dir / "corpus"
    build_corpus(corpus_dir, page_lines, _font_path())
    build_ocr_labels(args.output_dir, page_lines)
    for document in manifest["corpus"]:
        payload = (corpus_dir / document["filename"]).read_bytes()
        document["sha256"] = hashlib.sha256(payload).hexdigest()
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Built {len(manifest['cases'])} cases and {len(DOCUMENTS)} PDFs in {args.output_dir}")


if __name__ == "__main__":
    main()
