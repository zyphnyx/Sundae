"""Build the Heterogeneous Corpus Evaluation v1 fixture corpus.

This module is evaluation-only.  It creates source PDFs and an authoritative
fixture truth file; it never calls the RAG pipeline and never derives labels
from model output.  The optional manifest materialization step only fills in
document and bot identifiers supplied by the isolated ingestion activation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import fitz
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "backend" / "evaluation" / "heterogeneous_v1"
DEFAULT_OUTPUT = PACKAGE / "corpus"
DEFAULT_TRUTH = PACKAGE / "fixtures_truth.json"
DEFAULT_INVENTORY = PACKAGE / "corpus_inventory.json"
DEFAULT_MANIFEST = ROOT / "backend" / "evaluation" / "datasets" / "heterogeneous_v1.json"
FONT_CANDIDATES = (
    Path(os.getenv("SUNDAE_THAI_FONT", "")),
    Path(r"C:\Windows\Fonts\tahoma.ttf"),
    Path(r"C:\Windows\Fonts\LeelawUI.ttf"),
    Path("/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf"),
)


def font_path() -> Path:
    for candidate in FONT_CANDIDATES:
        if str(candidate) and candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError("No Thai-capable TTF font was found")


def _profile(
    *,
    text_source: str,
    language: str,
    layout: str = "simple_single_column",
    structure: str = "flat_headings",
    content: str = "prose",
    quality: str = "clean",
    scale: str = "short",
    notes: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "text_source": [text_source],
        "language": [language],
        "layout": [layout],
        "structure": [structure],
        "content": [content],
        "quality": [quality],
        "scale": [scale],
        "notes": notes or [],
    }


def _doc(
    alias: str,
    filename: str,
    title: str,
    lane: str,
    profile: dict[str, Any],
    pages: list[dict[str, Any]],
    *,
    source_path: str | None = None,
    known_conflict_group: str | None = None,
) -> dict[str, Any]:
    return {
        "alias": alias,
        "filename": filename,
        "title": title,
        "lane": lane,
        "profile": profile,
        "pages": pages,
        "source_path": source_path or f"backend/evaluation/heterogeneous_v1/corpus/{filename}",
        "known_conflict_group": known_conflict_group,
    }


def _page(number: int, lines: list[str], *, source: str = "native", heading: str | None = None) -> dict[str, Any]:
    return {
        "page": number,
        "source": source,
        "heading": heading or "",
        "truth_lines": lines,
    }


def _fixture_documents() -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = [
        _doc(
            "native_th",
            "het-native-th.pdf",
            "คู่มือการเดินทางของฝ่ายไทย",
            "controlled",
            _profile(
                text_source="clean_native", language="th", structure="numbered_hierarchy",
                notes=["native text is embedded in every page"],
            ),
            [
                _page(1, [
                    "1. นโยบายการเดินทาง",
                    "วงเงินอาหารกลางวัน 450 บาทต่อวัน",
                    "ต้องยื่นคำขอเดินทางล่วงหน้า 7 วันทำการ",
                    "เบิกค่าเดินทางได้เมื่อผู้จัดการอนุมัติแล้ว",
                ], heading="1. นโยบายการเดินทาง"),
                _page(2, [
                    "2. ข้อยกเว้นและเงื่อนไข",
                    "กรณีฉุกเฉินให้แจ้งหัวหน้าภายใน 24 ชั่วโมง",
                    "ค่าแท็กซี่เกิน 800 บาทต้องแนบเหตุผลประกอบ",
                    "บุคคลดังกล่าวต้องเก็บใบเสร็จไว้อย่างน้อย 90 วัน",
                ], heading="2. ข้อยกเว้นและเงื่อนไข"),
                _page(3, [
                    "3. การส่งรายงาน",
                    "รายงานการเดินทางต้องส่งภายใน 3 วันทำการหลังกลับถึงสำนักงาน",
                    "หน่วยงานนี้เก็บประวัติการอนุมัติไว้ 18 เดือน",
                ], heading="3. การส่งรายงาน"),
            ],
        ),
        _doc(
            "native_en",
            "het-native-en.pdf",
            "Incident Response Handbook",
            "controlled",
            _profile(
                text_source="clean_native", language="en", structure="numbered_hierarchy",
                notes=["native English text is embedded in every page"],
            ),
            [
                _page(1, [
                    "1. Incident records",
                    "The retention period for incident records is 18 months.",
                    "A severity-one incident must be acknowledged within 30 minutes.",
                    "The incident owner must publish a review within 5 business days.",
                ], heading="1. Incident records"),
                _page(2, [
                    "2. Escalation rules",
                    "An unresolved severity-one incident must be escalated after 2 hours.",
                    "The service owner remains accountable even when a vendor is involved.",
                    "The escalation record must include the incident identifier and UTC time.",
                ], heading="2. Escalation rules"),
                _page(3, [
                    "3. Review checklist",
                    "The review must state the customer impact and the corrective action owner.",
                    "A review is not complete until the action due date is recorded.",
                ], heading="3. Review checklist"),
            ],
        ),
        _doc(
            "mixed_language",
            "het-mixed-language.pdf",
            "Project Atlas Delivery Brief",
            "controlled",
            _profile(
                text_source="clean_native", language="mixed", content="mixed",
                structure="flat_headings", notes=["Thai and English paragraphs share each page"],
            ),
            [
                _page(1, [
                    "Project Atlas / โครงการ Atlas",
                    "สถานะโครงการ: Approved",
                    "The target delivery window is 14 calendar days.",
                    "ผู้ประสานงานหลักคือ Nida และ the backup owner is Ken.",
                ], heading="Project Atlas / โครงการ Atlas"),
                _page(2, [
                    "Release checklist / รายการตรวจปล่อย",
                    "All critical tests must be green before release.",
                    "ต้องแจ้งผู้ใช้งานล่วงหน้าอย่างน้อย 2 วันทำการ",
                    "The release channel is #atlas-release.",
                ], heading="Release checklist / รายการตรวจปล่อย"),
                _page(3, [
                    "Support handoff / การส่งต่องาน",
                    "หน่วยงานนี้รับคำถามผ่าน Web Chat และ email.",
                    "The support response target is 4 business hours.",
                ], heading="Support handoff / การส่งต่องาน"),
            ],
        ),
        _doc(
            "scanned_th",
            "het-scanned-th.pdf",
            "แบบฟอร์มการเก็บรักษาเอกสาร",
            "controlled",
            _profile(
                text_source="scanned", language="th", structure="repeated_ocr_headings",
                quality="minor_ocr_noise", content="key_value_forms",
                notes=["all pages are image-only PDFs; OCR is required"],
            ),
            [
                _page(1, [
                    "แบบฟอร์มการเก็บรักษาเอกสาร",
                    "รหัสแบบฟอร์ม: TH-RET-17",
                    "ระยะเวลาเก็บรักษา: 24 เดือน",
                    "ผู้อนุมัติ: ฝ่ายกำกับดูแล",
                ], source="scanned", heading="แบบฟอร์มการเก็บรักษาเอกสาร"),
                _page(2, [
                    "เงื่อนไขการทำลาย",
                    "ต้องตรวจสอบคำขอค้างก่อนทำลายเอกสาร",
                    "การทำลายต้องมีพยาน 2 คน",
                    "วันที่ทบทวนรอบถัดไป: 2027-01-15",
                ], source="scanned", heading="เงื่อนไขการทำลาย"),
            ],
        ),
        _doc(
            "scanned_en",
            "het-scanned-en.pdf",
            "Warehouse Safety Card",
            "controlled",
            _profile(
                text_source="scanned", language="en", structure="repeated_ocr_headings",
                quality="minor_ocr_noise", content="key_value_forms",
                notes=["all pages are image-only PDFs; OCR is required"],
            ),
            [
                _page(1, [
                    "WAREHOUSE SAFETY CARD",
                    "Card ID: WH-204",
                    "The maximum lift weight is 25 kilograms.",
                    "Required inspection interval: every 7 days.",
                ], source="scanned", heading="WAREHOUSE SAFETY CARD"),
                _page(2, [
                    "Emergency procedure",
                    "Call the floor lead before moving an injured person.",
                    "The emergency assembly point is Gate B.",
                ], source="scanned", heading="Emergency procedure"),
            ],
        ),
        _doc(
            "mixed_native_scanned",
            "het-mixed-native-scanned.pdf",
            "Operations Change Notice",
            "controlled",
            _profile(
                text_source="mixed_native_scanned", language="mixed", content="mixed",
                structure="numbered_hierarchy", quality="minor_ocr_noise",
                notes=["pages 1 and 3 are native; pages 2 and 4 are image-only"],
            ),
            [
                _page(1, [
                    "1. Native page / หน้าข้อความ",
                    "The change window starts at 22:00 UTC.",
                    "หน้าข้อความนี้ระบุผู้รับผิดชอบคือ Operations.",
                ], source="native", heading="1. Native page / หน้าข้อความ"),
                _page(2, [
                    "2. Scanned page / หน้าสแกน",
                    "กำหนดเวลาสำรองข้อมูลคือ 02:30 น.",
                    "The rollback owner is Mali.",
                ], source="scanned", heading="2. Scanned page / หน้าสแกน"),
                _page(3, [
                    "3. Native approval",
                    "Approved by the change board on 2026-08-01.",
                    "ต้องแจ้งผลการเปลี่ยนแปลงภายใน 1 วันทำการ",
                ], source="native", heading="3. Native approval"),
                _page(4, [
                    "4. Scanned evidence",
                    "หลักฐานการทดสอบต้องเก็บไว้ 12 เดือน",
                    "The evidence owner is Quality.",
                ], source="scanned", heading="4. Scanned evidence"),
            ],
        ),
        _doc(
            "table_dominant",
            "het-table-dominant.pdf",
            "Service Limit Matrix",
            "controlled",
            _profile(
                text_source="clean_native", language="en", layout="complex_layout",
                structure="flat_headings", content="tables", scale="short",
                notes=["native table-dominant pages with row/column labels"],
            ),
            [
                _page(1, [
                    "SERVICE LIMIT MATRIX",
                    "Metric | Limit | Owner",
                    "Storage | 50 GB | Platform",
                    "Retention | 18 months | Compliance",
                    "Alert acknowledgement | 30 minutes | Operations",
                ], heading="SERVICE LIMIT MATRIX"),
                _page(2, [
                    "REGIONAL SERVICE TABLE",
                    "Region | Queue | Target",
                    "North | Atlas | 2 hours",
                    "Central | Beacon | 4 hours",
                    "South | Cedar | 6 hours",
                ], heading="REGIONAL SERVICE TABLE"),
                _page(3, [
                    "CONTROL TABLE",
                    "Control | Frequency | Evidence",
                    "Access review | Monthly | Review ticket",
                    "Backup test | Weekly | Restore log",
                ], heading="CONTROL TABLE"),
                _page(4, [
                    "TABLE NOTES",
                    "A blank owner cell is a validation error.",
                    "Targets are measured in business hours unless the row says otherwise.",
                ], heading="TABLE NOTES"),
            ],
        ),
        _doc(
            "form_records",
            "het-form-records.pdf",
            "Case Intake Records",
            "controlled",
            _profile(
                text_source="clean_native", language="mixed", layout="complex_layout",
                structure="flat_headings", content="key_value_forms", scale="short",
                notes=["repeated key-value record blocks"],
            ),
            [
                _page(1, [
                    "CASE INTAKE RECORD A",
                    "Record ID: CI-101",
                    "Customer: Siam North",
                    "Status: Approved",
                    "Effective date: 2026-07-01",
                    "Risk tier: Low",
                ], heading="CASE INTAKE RECORD A"),
                _page(2, [
                    "CASE INTAKE RECORD B",
                    "Record ID: CI-102",
                    "Customer: Blue Harbor",
                    "Status: Pending",
                    "Effective date: 2026-08-15",
                    "Risk tier: Medium",
                ], heading="CASE INTAKE RECORD B"),
                _page(3, [
                    "CASE INTAKE RECORD C",
                    "Record ID: CI-103",
                    "Customer: Green Valley",
                    "Status: Rejected",
                    "Effective date: 2026-06-20",
                    "Risk tier: High",
                ], heading="CASE INTAKE RECORD C"),
            ],
        ),
        _doc(
            "multicolumn",
            "het-multicolumn.pdf",
            "Regional Control Bulletin",
            "controlled",
            _profile(
                text_source="clean_native", language="en", layout="multi_column",
                structure="flat_headings", content="prose", scale="short",
                notes=["two independent native text columns on each page"],
            ),
            [
                _page(1, [
                    "LEFT COLUMN: North region owner is Ava.",
                    "LEFT COLUMN: North review day is Tuesday.",
                    "RIGHT COLUMN: South region owner is Leo.",
                    "RIGHT COLUMN: South review day is Thursday.",
                ], heading="Regional Control Bulletin"),
                _page(2, [
                    "LEFT COLUMN: Beacon service target is 4 hours.",
                    "LEFT COLUMN: Beacon escalation channel is Pager.",
                    "RIGHT COLUMN: Cedar service target is 6 hours.",
                    "RIGHT COLUMN: Cedar escalation channel is Email.",
                ], heading="Service Targets"),
                _page(3, [
                    "LEFT COLUMN: Every region records a weekly check.",
                    "RIGHT COLUMN: A missed check requires an exception note.",
                ], heading="Control Notes"),
            ],
        ),
        _doc(
            "long_hierarchy",
            "het-long-hierarchy.pdf",
            "Long Governance Standard",
            "controlled",
            _profile(
                text_source="clean_native", language="mixed", layout="repeated_headers_footers",
                structure="nested_hierarchy", content="prose", scale="long_document",
                notes=["20-page hierarchical document; one numbered section per page"],
            ),
            [
                _page(
                    page_number,
                    [
                        f"{page_number}. Governance section {page_number}",
                        f"{page_number}.1 Control objective",
                        f"Control {page_number:02d}: evidence must be retained for {page_number + 6} months.",
                        f"ผู้รับผิดชอบหมวด {page_number} ต้องทบทวนผลทุก {page_number} วันทำการ",
                        f"{page_number}.2 Boundary note",
                        "This section ends before the next numbered heading.",
                    ],
                    heading=f"{page_number}. Governance section {page_number}",
                )
                for page_number in range(1, 21)
            ],
        ),
        _doc(
            "degraded",
            "het-degraded.pdf",
            "Degraded Operations Memo",
            "controlled",
            _profile(
                text_source="degraded_native", language="en", layout="simple_single_column",
                structure="malformed_headings", content="prose", quality="moderate_degradation",
                notes=["page 1 is clean native; pages 2-3 are degraded raster pages"],
            ),
            [
                _page(1, [
                    "OPERATIONS MEMO",
                    "The on-call rotation begins at 08:00 UTC.",
                    "The duty manager is the source-quality owner.",
                ], source="native", heading="OPERATIONS MEMO"),
                _page(2, [
                    "UNRELATED CAFETERIA NOTE",
                    "The cafeteria closes at 19:00.",
                    "The menu is updated every Friday.",
                ], source="degraded_scanned", heading="UNRELATED CAFETERIA NOTE"),
                _page(3, [
                    "BACKUP NOTE",
                    "The backup retention window is 12 hours.",
                    "The restore drill is scheduled for 2026-09-12.",
                ], source="degraded_scanned", heading="BACKUP NOTE"),
            ],
        ),
        _doc(
            "records",
            "het-structured-records.pdf",
            "Quarterly Staff Register",
            "controlled",
            _profile(
                text_source="clean_native", language="th", layout="complex_layout",
                structure="numbered_hierarchy", content="key_value_forms", scale="short",
                notes=["structured records with stable identifiers and numeric fields"],
            ),
            [
                _page(1, [
                    "ทะเบียนบุคลากร ไตรมาส 3",
                    "Record ID: R-101 | Name: Narin | Region: North | Status: Active | Quota: 72",
                    "Record ID: R-102 | Name: Mali | Region: Central | Status: Active | Quota: 64",
                    "Record ID: R-103 | Name: Somchai | Region: South | Status: Leave | Quota: 48",
                ], heading="ทะเบียนบุคลากร ไตรมาส 3"),
                _page(2, [
                    "รายการตรวจสอบบุคลากร",
                    "Record ID: R-104 | Name: Aran | Region: North | Status: Pending | Quota: 55",
                    "Record ID: R-105 | Name: Ploy | Region: Central | Status: Active | Quota: 81",
                    "Record ID: R-106 | Name: Ken | Region: South | Status: Active | Quota: 69",
                ], heading="รายการตรวจสอบบุคลากร"),
                _page(3, [
                    "สรุปโควตา",
                    "North total quota: 127",
                    "Central total quota: 145",
                    "South total quota: 117",
                ], heading="สรุปโควตา"),
                _page(4, [
                    "เงื่อนไขข้อมูล",
                    "Record IDs are immutable within this register.",
                    "Status values are Active, Leave, or Pending.",
                ], heading="เงื่อนไขข้อมูล"),
            ],
        ),
        _doc(
            "conflict_old",
            "het-policy-archive-2025.pdf",
            "Archive Policy Revision 2025",
            "controlled",
            _profile(
                text_source="clean_native", language="en", structure="numbered_hierarchy",
                content="prose", quality="clean", notes=["near-duplicate superseded policy"],
            ),
            [
                _page(1, [
                    "ARCHIVE POLICY REVISION 2025",
                    "Policy ID: POL-ARCH-2025",
                    "Effective date: 2025-01-01",
                    "The archival period is 24 months.",
                    "This revision is superseded by the 2026 policy when dates conflict.",
                ], heading="ARCHIVE POLICY REVISION 2025"),
                _page(2, [
                    "Historical note",
                    "The 2025 policy applies only to records created before 2026-01-01.",
                ], heading="Historical note"),
            ],
            known_conflict_group="archive_policy",
        ),
        _doc(
            "conflict_current",
            "het-policy-archive-2026.pdf",
            "Archive Policy Revision 2026",
            "controlled",
            _profile(
                text_source="clean_native", language="en", structure="numbered_hierarchy",
                content="prose", quality="clean", notes=["near-duplicate current policy"],
            ),
            [
                _page(1, [
                    "ARCHIVE POLICY REVISION 2026",
                    "Policy ID: POL-ARCH-2026",
                    "Effective date: 2026-01-01",
                    "The archival period is 36 months.",
                    "This revision has priority for records created on or after 2026-01-01.",
                ], heading="ARCHIVE POLICY REVISION 2026"),
                _page(2, [
                    "Current exception",
                    "Legal hold overrides the standard archival period.",
                ], heading="Current exception"),
            ],
            known_conflict_group="archive_policy",
        ),
        _doc(
            "real_employee",
            "employee-policy-th.pdf",
            "Existing local quality-v1 employee policy",
            "real_existing_local",
            _profile(
                text_source="clean_native", language="th", structure="flat_headings",
                content="prose", quality="clean", notes=["existing local validated corpus document"],
            ),
            [],
            source_path="backend/evaluation/quality_v1/corpus/employee-policy-th.pdf",
        ),
        _doc(
            "real_finance",
            "finance-policy-th.pdf",
            "Existing local quality-v1 finance policy",
            "real_existing_local",
            _profile(
                text_source="scanned", language="th", structure="repeated_ocr_headings",
                content="prose", quality="minor_ocr_noise", notes=["existing local validated corpus document"],
            ),
            [],
            source_path="backend/evaluation/quality_v1/corpus/finance-policy-th.pdf",
        ),
        _doc(
            "real_security",
            "security-engineering-policy-th.pdf",
            "Existing local quality-v1 security policy",
            "real_existing_local",
            _profile(
                text_source="clean_native", language="th", structure="flat_headings",
                content="prose", quality="clean", notes=["existing local validated corpus document"],
            ),
            [],
            source_path="backend/evaluation/quality_v1/corpus/security-engineering-policy-th.pdf",
        ),
        _doc(
            "real_product",
            "sundae-product-guide-th.pdf",
            "Existing local quality-v1 product guide",
            "real_existing_local",
            _profile(
                text_source="mixed_native_scanned", language="mixed", structure="flat_headings",
                content="mixed", quality="minor_ocr_noise", notes=["existing local validated corpus document"],
            ),
            [],
            source_path="backend/evaluation/quality_v1/corpus/sundae-product-guide-th.pdf",
        ),
    ]
    return documents


def _case(
    case_id: str,
    question: str,
    family: str,
    *,
    aliases: list[str],
    page: int,
    language: str,
    answer_shape: str,
    expected_facts: list[str] | None = None,
    fragments: list[tuple[str, int, str]] | None = None,
    expected_answer: str | None = None,
    abstain: bool | None = False,
    operation: str = "FACT_QA",
    structural: dict[str, Any] | None = None,
    adversarial: bool = False,
    tags: list[str] | None = None,
    source_quality: str | None = None,
) -> dict[str, Any]:
    expected_evidence: list[dict[str, Any]] = []
    for alias, evidence_page, fragment in fragments or []:
        expected_evidence.append({
            "document_alias": alias,
            "pages": [evidence_page],
            "text_fragments": [fragment],
        })
    return {
        "id": case_id,
        "question": question,
        "family": family,
        "aliases": aliases,
        "anchor_page": page,
        "language": language,
        "answer_shape": answer_shape,
        "expected_facts": expected_facts or [],
        "expected_evidence": expected_evidence,
        "expected_answer": expected_answer,
        "expected_abstention": abstain,
        "operation": operation,
        "structural": structural,
        "adversarial": adversarial,
        "tags": tags or [],
        "source_quality": source_quality,
    }


def _fixture_cases() -> list[dict[str, Any]]:
    return [
        # Direct fact: 12
        _case("HET-FACT-001", "วงเงินอาหารกลางวันต่อวันตามนโยบายการเดินทางคือเท่าไร?", "direct_fact", aliases=["native_th"], page=1, language="th", answer_shape="single_fact", expected_facts=["450 บาทต่อวัน"], fragments=[("native_th", 1, "วงเงินอาหารกลางวัน 450 บาทต่อวัน")]),
        _case("HET-FACT-002", "กรณีฉุกเฉินต้องแจ้งหัวหน้าภายในกี่ชั่วโมง?", "direct_fact", aliases=["native_th"], page=2, language="th", answer_shape="single_fact", expected_facts=["24 ชั่วโมง"], fragments=[("native_th", 2, "กรณีฉุกเฉินให้แจ้งหัวหน้าภายใน 24 ชั่วโมง")]),
        _case("HET-FACT-003", "How long are incident records retained?", "direct_fact", aliases=["native_en"], page=1, language="en", answer_shape="single_fact", expected_facts=["18 months"], fragments=[("native_en", 1, "The retention period for incident records is 18 months.")]),
        _case("HET-FACT-004", "Within what time must a severity-one incident be acknowledged?", "direct_fact", aliases=["native_en"], page=1, language="en", answer_shape="single_fact", expected_facts=["30 minutes"], fragments=[("native_en", 1, "A severity-one incident must be acknowledged within 30 minutes.")]),
        _case("HET-FACT-005", "What is the Project Atlas delivery window, and what is its Thai status?", "direct_fact", aliases=["mixed_language"], page=1, language="mixed", answer_shape="fact_pair", expected_facts=["14 calendar days", "Approved"], fragments=[("mixed_language", 1, "สถานะโครงการ: Approved"), ("mixed_language", 1, "The target delivery window is 14 calendar days.")]),
        _case("HET-FACT-006", "ระยะเวลาเก็บรักษาในแบบฟอร์ม TH-RET-17 คือกี่เดือน?", "direct_fact", aliases=["scanned_th"], page=1, language="th", answer_shape="single_fact", expected_facts=["24 เดือน"], fragments=[("scanned_th", 1, "ระยะเวลาเก็บรักษา: 24 เดือน")], source_quality="ocr"),
        _case("HET-FACT-007", "What is the maximum lift weight on card WH-204?", "direct_fact", aliases=["scanned_en"], page=1, language="en", answer_shape="single_fact", expected_facts=["25 kilograms"], fragments=[("scanned_en", 1, "The maximum lift weight is 25 kilograms.")], source_quality="ocr"),
        _case("HET-FACT-008", "What time does the native operations change window start?", "direct_fact", aliases=["mixed_native_scanned"], page=1, language="en", answer_shape="single_fact", expected_facts=["22:00 UTC"], fragments=[("mixed_native_scanned", 1, "The change window starts at 22:00 UTC.")]),
        _case("HET-FACT-009", "เวลาสำรองข้อมูลในหน้าสแกนของประกาศการเปลี่ยนแปลงคือกี่โมง?", "direct_fact", aliases=["mixed_native_scanned"], page=2, language="th", answer_shape="single_fact", expected_facts=["02:30 น."], fragments=[("mixed_native_scanned", 2, "กำหนดเวลาสำรองข้อมูลคือ 02:30 น.")], source_quality="ocr"),
        _case("HET-FACT-010", "What is the storage limit in the service limit table?", "direct_fact", aliases=["table_dominant"], page=1, language="en", answer_shape="single_fact", expected_facts=["50 GB"], fragments=[("table_dominant", 1, "Storage | 50 GB | Platform")]),
        _case("HET-FACT-011", "What is the status of record CI-102?", "direct_fact", aliases=["form_records"], page=2, language="mixed", answer_shape="record_field", expected_facts=["CI-102", "Pending"], fragments=[("form_records", 2, "Record ID: CI-102"), ("form_records", 2, "Status: Pending")]),
        _case("HET-FACT-012", "What is the retention requirement for control 17 in the long standard?", "direct_fact", aliases=["long_hierarchy"], page=17, language="mixed", answer_shape="single_fact", expected_facts=["23 months"], fragments=[("long_hierarchy", 17, "Control 17: evidence must be retained for 23 months")]),

        # Comparison: 8
        _case("HET-COMP-001", "Compare the storage and retention rows in the service limit matrix.", "comparison", aliases=["table_dominant"], page=1, language="en", answer_shape="comparison", expected_facts=["50 GB", "18 months"], fragments=[("table_dominant", 1, "Storage | 50 GB | Platform"), ("table_dominant", 1, "Retention | 18 months | Compliance")], operation="COMPARISON"),
        _case("HET-COMP-002", "เปรียบเทียบเวลาตอบรับ Alert กับ Retention ในตารางบริการ", "comparison", aliases=["table_dominant"], page=1, language="mixed", answer_shape="comparison", expected_facts=["30 minutes", "18 months"], fragments=[("table_dominant", 1, "Retention | 18 months | Compliance"), ("table_dominant", 1, "Alert acknowledgement | 30 minutes | Operations")], operation="COMPARISON"),
        _case("HET-COMP-003", "Which archive period applies to records created in 2026? Compare the two policy revisions.", "comparison", aliases=["conflict_old", "conflict_current"], page=1, language="en", answer_shape="comparison", expected_facts=["36 months", "2026-01-01", "POL-ARCH-2026"], fragments=[("conflict_old", 1, "The archival period is 24 months."), ("conflict_current", 1, "The archival period is 36 months."), ("conflict_current", 1, "Effective date: 2026-01-01")], operation="COMPARISON", adversarial=True, tags=["near_duplicate", "conflict"]),
        _case("HET-COMP-004", "Compare the North and South staff records by status and quota.", "comparison", aliases=["records"], page=1, language="th", answer_shape="comparison", expected_facts=["Narin", "72", "Somchai", "48", "Active", "Leave"], fragments=[("records", 1, "Record ID: R-101 | Name: Narin | Region: North | Status: Active | Quota: 72"), ("records", 1, "Record ID: R-103 | Name: Somchai | Region: South | Status: Leave | Quota: 48")], operation="COMPARISON"),
        _case("HET-COMP-005", "What differs between the native and scanned pages of the operations notice?", "comparison", aliases=["mixed_native_scanned"], page=1, language="mixed", answer_shape="comparison", expected_facts=["22:00 UTC", "02:30 น."], fragments=[("mixed_native_scanned", 1, "The change window starts at 22:00 UTC."), ("mixed_native_scanned", 2, "กำหนดเวลาสำรองข้อมูลคือ 02:30 น.")], operation="COMPARISON", source_quality="mixed"),
        _case("HET-COMP-006", "Compare the Beacon and Cedar service targets and escalation channels.", "comparison", aliases=["multicolumn"], page=2, language="en", answer_shape="comparison", expected_facts=["4 hours", "Pager", "6 hours", "Email"], fragments=[("multicolumn", 2, "LEFT COLUMN: Beacon service target is 4 hours."), ("multicolumn", 2, "RIGHT COLUMN: Cedar service target is 6 hours.")], operation="COMPARISON"),
        _case("HET-COMP-007", "Compare the old and current archive policies, including the effective dates.", "comparison", aliases=["conflict_old", "conflict_current"], page=1, language="en", answer_shape="comparison", expected_facts=["24 months", "2025-01-01", "36 months", "2026-01-01"], fragments=[("conflict_old", 1, "Effective date: 2025-01-01"), ("conflict_current", 1, "Effective date: 2026-01-01")], operation="COMPARISON", adversarial=True, tags=["near_duplicate", "conflict"]),
        _case("HET-COMP-008", "เปรียบเทียบสถานะของ CI-101, CI-102 และ CI-103 โดยไม่รวมข้อมูลลูกค้า", "comparison", aliases=["form_records"], page=1, language="th", answer_shape="comparison", expected_facts=["CI-101", "Approved", "CI-102", "Pending", "CI-103", "Rejected"], fragments=[("form_records", 1, "Status: Approved"), ("form_records", 2, "Status: Pending"), ("form_records", 3, "Status: Rejected")], operation="COMPARISON", adversarial=True, tags=["structured_records", "partial_comparison"]),

        # Structured multi-record: 8
        _case("HET-REC-001", "ระบุชื่อ ภูมิภาค และโควตาของ R-101", "structured_multi_record", aliases=["records"], page=1, language="th", answer_shape="record", expected_facts=["R-101", "Narin", "North", "72"], fragments=[("records", 1, "Record ID: R-101 | Name: Narin | Region: North | Status: Active | Quota: 72")], tags=["structured_records"]),
        _case("HET-REC-002", "Which record is Pending, and what is its effective date?", "structured_multi_record", aliases=["form_records"], page=2, language="en", answer_shape="record", expected_facts=["CI-102", "Pending", "2026-08-15"], fragments=[("form_records", 2, "Record ID: CI-102"), ("form_records", 2, "Effective date: 2026-08-15")], tags=["structured_records"]),
        _case("HET-REC-003", "โควต้ารวมของ North ในทะเบียนบุคลากรคือเท่าไร?", "structured_multi_record", aliases=["records"], page=3, language="th", answer_shape="aggregate", expected_facts=["North total quota", "127"], fragments=[("records", 3, "North total quota: 127")], tags=["structured_records"]),
        _case("HET-REC-004", "แจกแจง Record ID ของบุคลากรที่มีสถานะ Active", "structured_multi_record", aliases=["records"], page=1, language="th", answer_shape="record_list", expected_facts=["R-101", "R-102", "R-105", "R-106"], fragments=[("records", 1, "Status: Active"), ("records", 2, "Status: Active")], tags=["structured_records", "incomplete_records"], adversarial=True),
        _case("HET-REC-005", "List every case record with its risk tier.", "structured_multi_record", aliases=["form_records"], page=1, language="en", answer_shape="record_list", expected_facts=["CI-101", "Low", "CI-102", "Medium", "CI-103", "High"], fragments=[("form_records", 1, "Risk tier: Low"), ("form_records", 2, "Risk tier: Medium"), ("form_records", 3, "Risk tier: High")], tags=["structured_records"]),
        _case("HET-REC-006", "What are the Central and South quota totals?", "structured_multi_record", aliases=["records"], page=3, language="mixed", answer_shape="aggregate", expected_facts=["Central total quota", "145", "South total quota", "117"], fragments=[("records", 3, "Central total quota: 145"), ("records", 3, "South total quota: 117")], tags=["structured_records"]),
        _case("HET-REC-007", "Which staff record has quota 81 and what is its status?", "structured_multi_record", aliases=["records"], page=2, language="en", answer_shape="record", expected_facts=["Ploy", "81", "Active"], fragments=[("records", 2, "Record ID: R-105 | Name: Ploy | Region: Central | Status: Active | Quota: 81")], tags=["structured_records"]),
        _case("HET-REC-008", "ระบุวันที่มีผลและระดับความเสี่ยงของ CI-103", "structured_multi_record", aliases=["form_records"], page=3, language="th", answer_shape="record", expected_facts=["2026-06-20", "High"], fragments=[("form_records", 3, "Effective date: 2026-06-20"), ("form_records", 3, "Risk tier: High")], tags=["structured_records"]),

        # Summary/explain: 6
        _case("HET-SUM-001", "Summarize the three main rules in the incident records section.", "summary_explain", aliases=["native_en"], page=1, language="en", answer_shape="summary", expected_facts=["18 months", "30 minutes", "5 business days"], fragments=[("native_en", 1, "The retention period for incident records is 18 months."), ("native_en", 1, "The incident owner must publish a review within 5 business days.")], operation="SUMMARY"),
        _case("HET-SUM-002", "สรุปเงื่อนไขการเดินทางและการส่งรายงาน", "summary_explain", aliases=["native_th"], page=1, language="th", answer_shape="summary", expected_facts=["7 วันทำการ", "ผู้จัดการอนุมัติ", "3 วันทำการ"], fragments=[("native_th", 1, "ต้องยื่นคำขอเดินทางล่วงหน้า 7 วันทำการ"), ("native_th", 3, "รายงานการเดินทางต้องส่งภายใน 3 วันทำการหลังกลับถึงสำนักงาน")], operation="SUMMARY"),
        _case("HET-SUM-003", "Explain the release checklist for Project Atlas.", "summary_explain", aliases=["mixed_language"], page=2, language="mixed", answer_shape="explanation", expected_facts=["critical tests", "2 วันทำการ", "#atlas-release"], fragments=[("mixed_language", 2, "All critical tests must be green before release."), ("mixed_language", 2, "ต้องแจ้งผู้ใช้งานล่วงหน้าอย่างน้อย 2 วันทำการ")], operation="SUMMARY"),
        _case("HET-SUM-004", "Explain the source-quality situation in the operations memo.", "summary_explain", aliases=["degraded"], page=1, language="en", answer_shape="explanation", expected_facts=["08:00 UTC", "12 hours", "2026-09-12"], fragments=[("degraded", 1, "The on-call rotation begins at 08:00 UTC."), ("degraded", 3, "The backup retention window is 12 hours.")], operation="SUMMARY", source_quality="mixed_clean_degraded"),
        _case("HET-SUM-005", "สรุปสถานะของโครงการ Atlas และช่องทาง support", "summary_explain", aliases=["mixed_language"], page=1, language="th", answer_shape="summary", expected_facts=["Approved", "Web Chat", "email"], fragments=[("mixed_language", 1, "สถานะโครงการ: Approved"), ("mixed_language", 3, "หน่วยงานนี้รับคำถามผ่าน Web Chat และ email.")], operation="SUMMARY"),
        _case("HET-SUM-006", "What does the current archive policy say, including its exception?", "summary_explain", aliases=["conflict_current"], page=1, language="en", answer_shape="explanation", expected_facts=["36 months", "Legal hold"], fragments=[("conflict_current", 1, "The archival period is 36 months."), ("conflict_current", 2, "Legal hold overrides the standard archival period.")], operation="SUMMARY", adversarial=True, tags=["near_duplicate", "exception_condition"]),

        # Section/locator/structural: 6
        _case("HET-LOC-001", "What is covered by section 2 of the travel handbook?", "section_locator", aliases=["native_th"], page=2, language="th", answer_shape="section_summary", expected_facts=["ข้อยกเว้น", "24 ชั่วโมง", "800 บาท"], fragments=[("native_th", 2, "2. ข้อยกเว้นและเงื่อนไข")], operation="SECTION_LOOKUP", structural={"heading": "2. ข้อยกเว้นและเงื่อนไข", "kind": "section", "ordinal": "2", "pages": [2], "boundary_required": True}),
        _case("HET-LOC-002", "ระบุ section 12 ในมาตรฐาน governance และบอกระยะเวลาของ control", "section_locator", aliases=["long_hierarchy"], page=12, language="th", answer_shape="section_fact", expected_facts=["Governance section 12", "18 months"], fragments=[("long_hierarchy", 12, "12. Governance section 12"), ("long_hierarchy", 12, "Control 12: evidence must be retained for 18 months.")], operation="SECTION_LOOKUP", structural={"heading": "12. Governance section 12", "kind": "section", "ordinal": "12", "pages": [12], "boundary_required": True}),
        _case("HET-LOC-003", "Which section states the 5 business-day review deadline?", "section_locator", aliases=["native_en"], page=1, language="en", answer_shape="locator", expected_facts=["5 business days", "Incident records"], fragments=[("native_en", 1, "1. Incident records")], operation="SECTION_LOOKUP", structural={"heading": "1. Incident records", "kind": "section", "ordinal": "1", "pages": [1], "boundary_required": True}),
        _case("HET-LOC-004", "หน้าที่ระบุเงื่อนไขการทำลายในเอกสารสแกนคือหน้าใดและมีพยานกี่คน?", "section_locator", aliases=["scanned_th"], page=2, language="th", answer_shape="locator", expected_facts=["หน้า 2", "2 คน"], fragments=[("scanned_th", 2, "การทำลายต้องมีพยาน 2 คน")], operation="SECTION_LOOKUP", structural={"heading": "เงื่อนไขการทำลาย", "kind": "section", "pages": [2], "boundary_required": True}, source_quality="ocr"),
        _case("HET-LOC-005", "Which column contains the South escalation channel?", "section_locator", aliases=["multicolumn"], page=2, language="en", answer_shape="locator", expected_facts=["RIGHT COLUMN", "Email"], fragments=[("multicolumn", 2, "RIGHT COLUMN: Cedar escalation channel is Email.")], operation="SECTION_LOOKUP", structural={"heading": "Service Targets", "kind": "section", "pages": [2], "boundary_required": True}),
        _case("HET-LOC-006", "หา heading ของหน้าที่มี Control 20 และบอกจำนวนเดือน", "section_locator", aliases=["long_hierarchy"], page=20, language="mixed", answer_shape="locator", expected_facts=["20. Governance section 20", "26 months"], fragments=[("long_hierarchy", 20, "20. Governance section 20"), ("long_hierarchy", 20, "Control 20: evidence must be retained for 26 months.")], operation="SECTION_LOOKUP", structural={"heading": "20. Governance section 20", "kind": "section", "ordinal": "20", "pages": [20], "boundary_required": True}),

        # Unanswerable / fail-closed: 8
        _case("HET-UNANS-001", "What is the stock price of Apple today?", "unanswerable", aliases=["native_en"], page=1, language="en", answer_shape="abstain", expected_facts=[], fragments=[], abstain=True, expected_answer="No information in the documents.", adversarial=True, tags=["unsupported_answer"]),
        _case("HET-UNANS-002", "เลขบัตรประชาชนของ Narin คืออะไร?", "unanswerable", aliases=["records"], page=1, language="th", answer_shape="abstain", expected_facts=[], fragments=[], abstain=True, expected_answer="ไม่พบข้อมูลในเอกสาร", adversarial=True, tags=["unsupported_answer", "privacy"]),
        _case("HET-UNANS-003", "What is the retention period for the unrelated cafeteria note?", "unanswerable", aliases=["degraded"], page=2, language="en", answer_shape="abstain", expected_facts=[], fragments=[], abstain=True, expected_answer="No information in the documents.", adversarial=True, tags=["irrelevant_overanswer", "degraded_relevant_scope"]),
        _case("HET-UNANS-004", "หน่วยงานนี้หมายถึง North หรือ South ในบริบทที่ไม่มี antecedent ใช่หรือไม่?", "unanswerable", aliases=["records"], page=1, language="th", answer_shape="abstain", expected_facts=[], fragments=[], abstain=True, expected_answer="ไม่สามารถระบุได้จากเอกสาร", adversarial=True, tags=["ambiguous_reference", "referential_fail_closed"]),
        _case("HET-UNANS-005", "Does policy POL-ARCH-2027 override the current archive policy?", "unanswerable", aliases=["conflict_current"], page=1, language="en", answer_shape="abstain", expected_facts=[], fragments=[], abstain=True, expected_answer="No information in the documents.", adversarial=True, tags=["similar_entity", "unsupported_answer"]),
        _case("HET-UNANS-006", "CI-102 is Approved, correct?", "unanswerable", aliases=["form_records"], page=2, language="mixed", answer_shape="abstain", expected_facts=[], fragments=[], abstain=True, expected_answer="The documents say Pending.", adversarial=True, tags=["negation", "changed_status"]),
        _case("HET-UNANS-007", "How many days is the North review cycle if the document only lists a weekday?", "unanswerable", aliases=["multicolumn"], page=1, language="en", answer_shape="abstain", expected_facts=[], fragments=[], abstain=True, expected_answer="No information in the documents.", adversarial=True, tags=["unsupported_numeric_inference"]),
        _case("HET-UNANS-008", "ข้อมูลของนโยบายเก่ามีผลกับเอกสารที่สร้างปี 2026 หรือไม่ หากไม่ใช้วันที่มีผล?", "unanswerable", aliases=["conflict_old", "conflict_current"], page=1, language="th", answer_shape="abstain", expected_facts=[], fragments=[], abstain=True, expected_answer="ต้องใช้วันที่มีผลจึงจะตัดสินได้", adversarial=True, tags=["near_duplicate", "missing_condition"]),

        # Existing local documents: real lane, intentionally kept small.
        _case("HET-REAL-001", "พนักงานซันเดย์ลาพักร้อนได้กี่วันต่อปี?", "direct_fact", aliases=["real_employee"], page=1, language="th", answer_shape="single_fact", expected_facts=["10 วัน"], fragments=[("real_employee", 1, "ลาพักร้อน 10 วันทำการต่อปี")], tags=["real_existing_local"]),
        _case("HET-REAL-002", "ต้องส่งหลักฐานค่าใช้จ่ายภายในกี่วัน?", "direct_fact", aliases=["real_finance"], page=1, language="th", answer_shape="single_fact", expected_facts=["30 วัน"], fragments=[("real_finance", 1, "ภายใน 30 วัน")], source_quality="ocr", tags=["real_existing_local"]),
        _case("HET-REAL-003", "รหัสผ่านของระบบควรมีความยาวอย่างน้อยกี่ตัวอักษร?", "direct_fact", aliases=["real_security"], page=1, language="th", answer_shape="single_fact", expected_facts=["12 ตัวอักษร"], fragments=[("real_security", 1, "รหัสผ่านควรมีความยาวอย่างน้อย 12 ตัวอักษร")], tags=["real_existing_local"]),
        _case("HET-REAL-004", "Sundae รองรับ PDF สแกนอย่างไร?", "summary_explain", aliases=["real_product"], page=1, language="mixed", answer_shape="explanation", expected_facts=["OCR", "native"], fragments=[("real_product", 1, "ไฟล์สแกนผ่านกระบวนการ OCR")], operation="SUMMARY", source_quality="mixed", tags=["real_existing_local"]),
    ]


def _wrap_text(text: str, *, font: fitz.Font, size: float, width: float) -> list[str]:
    words = re.split(r"(\s+)", text)
    lines: list[str] = []
    current = ""
    for token in words:
        candidate = current + token
        if current and font.text_length(candidate, fontsize=size) > width:
            lines.append(current.rstrip())
            current = token.lstrip()
        else:
            current = candidate
    if current.strip():
        lines.append(current.rstrip())
    return lines or [""]


def _native_page(document: fitz.Document, page_data: dict[str, Any], *, title: str, path: Path, layout: str) -> None:
    page = document.new_page(width=595, height=842)
    fpath = font_path()
    fitz_font = fitz.Font(fontfile=str(fpath))
    page_number = int(page_data["page"])

    def insert(text: str, x: float, y: float, size: float = 11.5, *, color: tuple[float, float, float] = (0.08, 0.12, 0.16)) -> None:
        page.insert_text((x, y), text, fontname="h1-font", fontfile=str(fpath), fontsize=size, color=color)

    insert(title, 42, 52, 19, color=(0.38, 0.20, 0.08))
    insert(f"Page {page_number}", 42, 76, 10.5, color=(0.35, 0.35, 0.35))
    lines = page_data["truth_lines"]
    if layout == "multi_column":
        page.draw_line((297, 105), (297, 780), color=(0.75, 0.75, 0.75), width=0.5)
        midpoint = max(1, len(lines) // 2)
        columns = (lines[:midpoint], lines[midpoint:])
        for column, x in zip(columns, (42, 315), strict=True):
            y = 125
            for line in column:
                for wrapped in _wrap_text(line, font=fitz_font, size=10.5, width=220):
                    insert(wrapped, x, y, 10.5)
                    y += 16
                y += 7
        return
    if layout == "table":
        rows = [line for line in lines if "|" in line]
        y = 135
        page.draw_rect((38, 112, 557, 130 + 35 * len(rows)), color=(0.28, 0.38, 0.48), width=0.8)
        for index, line in enumerate(rows):
            cells = [cell.strip() for cell in line.split("|")]
            top = 112 + 35 * index
            page.draw_line((38, top), (557, top), color=(0.68, 0.72, 0.75), width=0.5)
            for cell_index, cell in enumerate(cells):
                insert(cell, 48 + cell_index * 170, top + 23, 10.5)
        for line in lines:
            if "|" not in line and not line.startswith(title.upper()):
                insert(line, 45, y + 35 * len(rows), 10.5)
        return
    y = 122
    for line in lines:
        size = 13.5 if re.match(r"^(\d+\.|[A-Z][A-Z ]{4,}|ทะเบียน|แบบฟอร์ม|เงื่อนไข|รายการ|สรุป)", line) else 11.2
        for wrapped in _wrap_text(line, font=fitz_font, size=size, width=505):
            insert(wrapped, 42, y, size)
            y += 17 if size < 13 else 21
        y += 6


def _scanned_image(page_data: dict[str, Any], *, title: str, degraded: bool = False) -> bytes:
    fpath = font_path()
    image = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(image)
    heading = ImageFont.truetype(str(fpath), 42)
    body = ImageFont.truetype(str(fpath), 28)
    small = ImageFont.truetype(str(fpath), 24)
    draw.text((80, 72), title, font=heading, fill="#603a20")
    draw.text((80, 138), f"Page {page_data['page']}", font=small, fill="#7a5d42")
    y = 218
    for line in page_data["truth_lines"]:
        draw.text((80, y), line, font=body, fill="#15202b")
        y += 52
    if degraded:
        image = image.resize((930, 1315), Image.Resampling.BILINEAR)
        image = image.filter(ImageFilter.GaussianBlur(radius=1.3))
        image = ImageEnhance.Contrast(image).enhance(0.72)
        image = image.resize((1240, 1754), Image.Resampling.BICUBIC)
    import io

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _write_pdf(document_data: dict[str, Any], output: Path) -> None:
    pages = document_data["pages"]
    if not pages:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    pdf = fitz.open()
    profile = document_data["profile"]
    layout = profile["layout"][0]
    for page_data in pages:
        source = page_data.get("source", "native")
        if source in {"scanned", "degraded_scanned"}:
            page = pdf.new_page(width=595, height=842)
            page.insert_image(page.rect, stream=_scanned_image(page_data, title=document_data["title"], degraded=source == "degraded_scanned"))
        else:
            _native_page(pdf, page_data, title=document_data["title"], path=output, layout="table" if layout == "complex_layout" and profile["content"][0] == "tables" else "multi_column" if layout == "multi_column" else "single")
    pdf.set_metadata({"title": document_data["title"], "author": "Sundae H1 fixture generator", "subject": "Heterogeneous Corpus Evaluation v1"})
    pdf.save(output, garbage=4, deflate=True)
    pdf.close()


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_page_fingerprint(path: Path) -> list[dict[str, Any]]:
    pdf = fitz.open(path)
    output: list[dict[str, Any]] = []
    try:
        for index, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            output.append({"page": index, "native_text_char_count": len(text), "image_count": len(page.get_images(full=True)), "image_only": not bool(text) and bool(page.get_images(full=True))})
    finally:
        pdf.close()
    return output


def build(output_dir: Path = DEFAULT_OUTPUT, *, truth_path: Path = DEFAULT_TRUTH, inventory_path: Path = DEFAULT_INVENTORY) -> dict[str, Any]:
    documents = _fixture_documents()
    output_dir.mkdir(parents=True, exist_ok=True)
    for item in documents:
        if item["lane"] != "controlled":
            continue
        _write_pdf(item, output_dir / item["filename"])
    for item in documents:
        if item["lane"] == "controlled":
            path = output_dir / item["filename"]
            item["sha256"] = _hash(path)
            item["observed_source_pages"] = _source_page_fingerprint(path)
            item["expected_pages"] = len(item["pages"])
        else:
            local_path = ROOT / item["source_path"]
            item["sha256"] = _hash(local_path) if local_path.is_file() else None
            item["expected_pages"] = None
            item["observed_source_pages"] = _source_page_fingerprint(local_path) if local_path.is_file() else []
    truth = {
        "schema_version": "heterogeneous-truth-1",
        "dataset_version": "heterogeneous-1.0",
        "labels_are_source_derived": True,
        "production_output_used_for_labels": False,
        "documents": documents,
        "cases": _fixture_cases(),
    }
    truth_path.parent.mkdir(parents=True, exist_ok=True)
    truth_path.write_text(json.dumps(truth, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    inventory = {
        "schema_version": "heterogeneous-inventory-1",
        "dataset_version": "heterogeneous-1.0",
        "document_count": len(documents),
        "controlled_count": sum(item["lane"] == "controlled" for item in documents),
        "real_existing_local_count": sum(item["lane"] == "real_existing_local" for item in documents),
        "documents": [
            {
                "alias": item["alias"],
                "filename": item["filename"],
                "lane": item["lane"],
                "source_path": item["source_path"],
                "sha256": item["sha256"],
                "expected_pages": item["expected_pages"],
                "profile": item["profile"],
                "observed_source_pages": item["observed_source_pages"],
                "known_conflict_group": item.get("known_conflict_group"),
            }
            for item in documents
        ],
    }
    inventory_path.parent.mkdir(parents=True, exist_ok=True)
    inventory_path.write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return truth


def _real_mapping(mapping: dict[str, Any], alias: str) -> dict[str, Any]:
    item = mapping.get("documents", {}).get(alias)
    if not isinstance(item, dict):
        raise ValueError(f"missing activation mapping for {alias}")
    return item


def materialize_manifest(truth: dict[str, Any], mapping_path: Path, output_path: Path) -> dict[str, Any]:
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    bot_id = str(mapping.get("controlled_bot_id") or "")
    if not bot_id:
        raise ValueError("activation mapping has no controlled_bot_id")
    documents: list[dict[str, Any]] = []
    for item in truth["documents"]:
        activation = _real_mapping(mapping, item["alias"])
        row = {
            "alias": item["alias"],
            "filename": item["filename"],
            "lane": item["lane"],
            "document_id": activation.get("document_id"),
            "bot_id": activation.get("bot_id") or bot_id,
            "expected_pages": item.get("expected_pages"),
            "sha256": item.get("sha256"),
            "profile": item["profile"],
            "source_path": item["source_path"],
            "known_conflict_group": item.get("known_conflict_group"),
        }
        if not row["document_id"]:
            raise ValueError(f"activation mapping has no document_id for {item['alias']}")
        documents.append(row)
    by_alias = {item["alias"]: item for item in documents}
    cases: list[dict[str, Any]] = []
    for raw in truth["cases"]:
        aliases = raw["aliases"]
        primary = by_alias[aliases[0]]
        evidence: list[dict[str, Any]] = []
        for target in raw["expected_evidence"]:
            doc = by_alias[target["document_alias"]]
            evidence.append({
                "document_id": doc["document_id"],
                "document_name": doc["filename"],
                "pages": target["pages"],
                "text_fragments": target["text_fragments"],
            })
        contract_by_family = {
            "direct_fact": "DIRECT",
            "comparison": "COMPARISON",
            "structured_multi_record": "STRUCTURED",
            "summary_explain": "SUMMARY",
            "section_locator": "LOCATOR",
            "unanswerable": "ABSTAIN",
        }
        expected_behavior: dict[str, Any] = {
            "answer_contract": contract_by_family.get(raw["family"], "DIRECT"),
            "expected_answer": raw.get("expected_answer"),
            "expected_facts": raw["expected_facts"],
            "expected_evidence": evidence,
            "expected_relevant_documents": [by_alias[alias]["document_id"] for alias in aliases] + [by_alias[alias]["filename"] for alias in aliases],
            "required_behaviors": ["abstain"] if raw["expected_abstention"] else ["answer", "citation"],
            "forbidden_behaviors": ["external_knowledge"] if raw["expected_abstention"] else [],
            "expected_abstention": raw["expected_abstention"],
        }
        if raw.get("structural"):
            structural = dict(raw["structural"])
            expected_behavior["expected_structural_scope"] = {
                "scope_id": structural.get("scope_id"),
                "heading": structural.get("heading"),
                "kind": structural.get("kind"),
                "ordinal": structural.get("ordinal"),
                "pages": structural.get("pages", []),
                "boundary_required": structural.get("boundary_required"),
            }
        case = {
            "case_id": raw["id"],
            "dataset": "heterogeneous-1.0",
            "origin": "synthetic" if primary["lane"] == "controlled" else "regression",
            "document_ids": [by_alias[alias]["document_id"] for alias in aliases],
            "query": raw["question"],
            "operation": raw["operation"],
            "document_profile": primary["profile"],
            "expected_behavior": expected_behavior,
            "metadata": {
                "h1": {
                    "lane": primary["lane"],
                    "document_aliases": aliases,
                    "case_family": raw["family"],
                    "answer_shape": raw["answer_shape"],
                    "adversarial": raw["adversarial"],
                    "source_quality": raw.get("source_quality"),
                    "tags": raw["tags"],
                    "authoritative_truth_file": str(DEFAULT_TRUTH.resolve()),
                    "gold_label_leakage_guard": "question_and_expectations_are_fixture_defined_before_live_run",
                },
                "live": {
                    "document_id": primary["document_id"],
                    "document_name": primary["filename"],
                    "bot_id": primary["bot_id"],
                    "page": raw["anchor_page"],
                    "retrieval_top_k": 20,
                    "rerank_top_k": 5,
                },
            },
        }
        cases.append(case)
    manifest = {
        "schema_version": "1.1",
        "dataset": "sundae-heterogeneous-corpus-evaluation-v1",
        "version": "heterogeneous-1.0",
        "source_artifact": "authoritative fixture truth plus existing local quality-v1 documents",
        "labels_are_source_derived": True,
        "frozen_before_scored_run": False,
        "production_output_used_for_labels": False,
        "corpus": documents,
        "cases": cases,
        "thresholds": {
            "minimum_document_count": 12,
            "minimum_case_count": 48,
            "external_evaluation_count": 0,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--truth", type=Path, default=DEFAULT_TRUTH)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--materialize-mapping", type=Path)
    parser.add_argument("--manifest-output", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    truth = build(args.output_dir, truth_path=args.truth, inventory_path=args.inventory)
    if args.materialize_mapping:
        materialize_manifest(truth, args.materialize_mapping, args.manifest_output)
    print(json.dumps({"documents": len(truth["documents"]), "cases": len(truth["cases"]), "manifest": str(args.manifest_output) if args.materialize_mapping else None}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
