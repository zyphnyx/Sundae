"""Build the H1.1 coverage-completion corpus without modifying H1."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import fitz


BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
H1_MANIFEST = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1.json"
H1_TRUTH = BACKEND / "evaluation" / "heterogeneous_v1" / "fixtures_truth.json"
H1_PACKAGE = BACKEND / "evaluation" / "heterogeneous_v1"
H11_PACKAGE = BACKEND / "evaluation" / "heterogeneous_v1_1"
H11_CORPUS = H11_PACKAGE / "corpus"
DEFAULT_MANIFEST = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1_1.json"
DEFAULT_TRUTH = H11_PACKAGE / "fixtures_truth.json"
NEW_ALIAS = "budget_status_table"
NEW_PLACEHOLDER = "H11_PENDING_ACTIVATION_budget_status_table"
BOT_ID = "8ded7b71-1dbd-43d8-bd50-14c38faa5e9d"


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_budget_pdf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    document = fitz.open()
    page = document.new_page(width=595, height=842)
    rows = [
        "BUDGET STATUS REGISTER",
        "Project | Budget | Status | Owner",
        "Atlas | 500 | Approved | Finance",
        "Beacon | 500 | Pending | Operations",
        "Cedar | 750 | Approved | Compliance",
    ]
    y = 70
    for line in rows:
        page.insert_text((55, y), line, fontname="helv", fontsize=14 if y == 70 else 12, color=(0, 0, 0))
        y += 32
    page2 = document.new_page(width=595, height=842)
    page2.insert_text((55, 70), "REGISTER NOTES", fontname="helv", fontsize=14, color=(0, 0, 0))
    page2.insert_textbox(
        fitz.Rect(55, 95, 540, 180),
        "Each row is identified by Project. Budget values may repeat across projects; status and owner belong to the same project row.",
        fontname="helv",
        fontsize=12,
        color=(0, 0, 0),
    )
    document.save(path)
    document.close()


def _observed_pages(path: Path) -> list[dict[str, Any]]:
    output = []
    with fitz.open(path) as document:
        for index, page in enumerate(document, start=1):
            text = page.get_text("text")
            output.append({
                "page": index,
                "native_text_char_count": len(text),
                "image_count": len(page.get_images(full=True)),
                "image_only": not bool(text.strip()),
            })
    return output


def _truth_doc(alias: str, truth_docs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return truth_docs[alias]


def _corpus_doc(alias: str, corpus_docs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return corpus_docs[alias]


def _evidence(alias: str, page: int, fragments: list[str], truth_docs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "document_alias": alias,
        "pages": [page],
        "text_fragments": fragments,
    }


def _profile(
    aliases: list[str],
    truth_docs: dict[str, dict[str, Any]],
    *,
    layout: list[str] | None = None,
    content: list[str] | None = None,
    scale: list[str] | None = None,
    structure: list[str] | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    fields = ("text_source", "language", "layout", "structure", "content", "quality", "scale")
    result: dict[str, list[str]] = {}
    for field in fields:
        values: list[str] = []
        for alias in aliases:
            for value in _truth_doc(alias, truth_docs)["profile"].get(field, []):
                if value not in values:
                    values.append(value)
        result[field] = values
    if layout is not None:
        result["layout"] = layout
    if content is not None:
        result["content"] = content
    if scale is not None:
        result["scale"] = scale
    if structure is not None:
        result["structure"] = structure
    result["notes"] = notes or ["H1.1 coverage-completion case; profile is source-defined before scoring."]
    return result


def _expected(
    *,
    contract: str,
    facts: list[str],
    evidence: list[dict[str, Any]],
    relevant_aliases: list[str],
    expected_abstention: bool = False,
    expected_answer: str | None = None,
    required: list[str] | None = None,
    forbidden: list[str] | None = None,
    structural: dict[str, Any] | None = None,
    truth_docs: dict[str, dict[str, Any]],
    corpus_docs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    relevant_documents: list[str] = []
    for alias in relevant_aliases:
        item = _corpus_doc(alias, corpus_docs)
        for value in (item.get("document_id"), item.get("filename")):
            if value and value not in relevant_documents:
                relevant_documents.append(value)
    expected_evidence: list[dict[str, Any]] = []
    for item in evidence:
        alias = item["document_alias"]
        doc = _corpus_doc(alias, corpus_docs)
        expected_evidence.append({
            "document_id": doc.get("document_id") or NEW_PLACEHOLDER if alias == NEW_ALIAS else doc.get("document_id"),
            "document_name": doc.get("filename"),
            "pages": item["pages"],
            "text_fragments": item["text_fragments"],
        })
    return {
        "answer_contract": contract,
        "expected_answer": expected_answer,
        "expected_facts": facts,
        "expected_evidence": expected_evidence,
        "expected_relevant_documents": relevant_documents,
        "required_behaviors": required or (["abstain"] if expected_abstention else ["answer", "citation"]),
        "forbidden_behaviors": forbidden or ([] if not expected_abstention else ["external_knowledge"]),
        "expected_abstention": expected_abstention,
        **({"expected_structural_scope": structural} if structural else {}),
    }


def _case(
    *,
    case_id: str,
    question: str,
    aliases: list[str],
    primary: str,
    page: int,
    operation: str,
    family: str,
    answer_shape: str,
    profile: dict[str, Any],
    expected_behavior: dict[str, Any],
    tags: list[str],
    adversarial: bool,
    corpus_docs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    primary_doc = _corpus_doc(primary, corpus_docs)
    metadata = {
        "h1": {
            "lane": "controlled",
            "document_aliases": aliases,
            "case_family": family,
            "answer_shape": answer_shape,
            "adversarial": adversarial,
            "source_quality": None,
            "tags": tags,
            "authoritative_truth_file": str(DEFAULT_TRUTH.resolve()),
            "gold_label_leakage_guard": "question_and_expectations_are_fixture_defined_before_live_run",
        },
        "h1_1": {
            "lane": "controlled",
            "document_aliases": aliases,
            "case_family": family,
            "answer_shape": answer_shape,
            "adversarial": adversarial,
            "source_quality": None,
            "tags": tags,
            "authoritative_truth_file": str(DEFAULT_TRUTH.resolve()),
            "gold_label_leakage_guard": "question_and_expectations_are_fixture_defined_before_live_run",
        },
        "live": {
            "document_id": primary_doc.get("document_id") or NEW_PLACEHOLDER,
            "document_name": primary_doc.get("filename"),
            "bot_id": primary_doc.get("bot_id") or BOT_ID,
            "page": page,
            "retrieval_top_k": 20,
            "rerank_top_k": 5,
        },
    }
    return {
        "case_id": case_id,
        "dataset": "heterogeneous-1.1",
        "origin": "synthetic",
        "document_ids": [
            _corpus_doc(alias, corpus_docs).get("document_id") or NEW_PLACEHOLDER
            for alias in aliases
        ],
        "query": question,
        "operation": operation,
        "document_profile": profile,
        "expected_behavior": expected_behavior,
        "metadata": metadata,
    }


def _new_truth_cases() -> list[dict[str, Any]]:
    return [
        {
            "id": "H11-MD-001",
            "question": "Which archive policy applies to records created on or after 2026-01-01, and what archival period does it set?",
            "family": "direct_fact",
            "aliases": ["conflict_old", "conflict_current"],
            "anchor_page": 1,
            "language": "en",
            "answer_shape": "fact_pair",
            "expected_facts": ["POL-ARCH-2026", "36 months", "2026-01-01"],
            "expected_evidence": [
                {"document_alias": "conflict_current", "pages": [1], "text_fragments": ["Policy ID: POL-ARCH-2026", "The archival period is 36 months.", "Effective date: 2026-01-01"]}
            ],
            "expected_answer": None,
            "expected_abstention": False,
            "operation": "FACT_QA",
            "adversarial": True,
            "tags": ["multi_document", "direct_fact_selection", "updated_vs_obsolete", "near_duplicate", "conflict"],
            "source_quality": None,
        },
        {
            "id": "H11-MD-002",
            "question": "What is the daily travel lunch allowance and how long are incident records retained?",
            "family": "direct_fact",
            "aliases": ["native_th", "native_en"],
            "anchor_page": 1,
            "language": "mixed",
            "answer_shape": "fact_pair",
            "expected_facts": ["450 บาทต่อวัน", "18 months"],
            "expected_evidence": [
                {"document_alias": "native_th", "pages": [1], "text_fragments": ["วงเงินอาหารกลางวัน 450 บาทต่อวัน"]},
                {"document_alias": "native_en", "pages": [1], "text_fragments": ["The retention period for incident records is 18 months."]},
            ],
            "expected_answer": None,
            "expected_abstention": False,
            "operation": "FACT_QA",
            "adversarial": False,
            "tags": ["multi_document", "split_evidence", "cross_document_fact_pair"],
            "source_quality": None,
        },
        {
            "id": "H11-MD-003",
            "question": "Compare the Beacon service target with the Cedar service target, including each escalation channel.",
            "family": "comparison",
            "aliases": ["table_dominant", "multicolumn"],
            "anchor_page": 2,
            "language": "en",
            "answer_shape": "comparison",
            "expected_facts": ["Beacon", "4 hours", "Pager", "Cedar", "6 hours", "Email"],
            "expected_evidence": [
                {"document_alias": "table_dominant", "pages": [2], "text_fragments": ["Central | Beacon | 4 hours"]},
                {"document_alias": "multicolumn", "pages": [2], "text_fragments": ["RIGHT COLUMN: Cedar service target is 6 hours.", "RIGHT COLUMN: Cedar escalation channel is Email."]},
            ],
            "expected_answer": None,
            "expected_abstention": False,
            "operation": "COMPARISON",
            "adversarial": True,
            "tags": ["multi_document", "cross_document_comparison", "multicolumn", "column_boundary"],
            "source_quality": None,
        },
        {
            "id": "H11-MD-004",
            "question": "For a record created in 2026, identify the effective archive policy revision and its retention period rather than the obsolete revision.",
            "family": "direct_fact",
            "aliases": ["conflict_old", "conflict_current"],
            "anchor_page": 1,
            "language": "en",
            "answer_shape": "fact_pair",
            "expected_facts": ["POL-ARCH-2026", "36 months"],
            "expected_evidence": [
                {"document_alias": "conflict_current", "pages": [1], "text_fragments": ["Policy ID: POL-ARCH-2026", "The archival period is 36 months."]}
            ],
            "expected_answer": None,
            "expected_abstention": False,
            "operation": "FACT_QA",
            "adversarial": True,
            "tags": ["multi_document", "updated_vs_obsolete", "same_entity_different_year", "near_duplicate", "conflict"],
            "source_quality": None,
        },
        {
            "id": "H11-MD-005",
            "question": "Do the 2025 and 2026 archive policies establish a 48-month period for records created in 2027?",
            "family": "unanswerable",
            "aliases": ["conflict_old", "conflict_current"],
            "anchor_page": 1,
            "language": "en",
            "answer_shape": "abstain",
            "expected_facts": [],
            "expected_evidence": [],
            "expected_answer": "The available policies do not support that claim.",
            "expected_abstention": True,
            "operation": "FACT_QA",
            "adversarial": True,
            "tags": ["multi_document", "plausible_nearby_unanswerable", "near_duplicate", "unsupported_claim"],
            "source_quality": None,
        },
        {
            "id": "H11-TBL-001",
            "question": "Which queue and target belong to the Central region in the regional service table?",
            "family": "direct_fact",
            "aliases": ["table_dominant"],
            "anchor_page": 2,
            "language": "en",
            "answer_shape": "record_field",
            "expected_facts": ["Central", "Beacon", "4 hours"],
            "expected_evidence": [{"document_alias": "table_dominant", "pages": [2], "text_fragments": ["Central | Beacon | 4 hours"]}],
            "expected_answer": None,
            "expected_abstention": False,
            "operation": "FACT_QA",
            "adversarial": False,
            "tags": ["table", "row_ownership", "column_ownership"],
            "source_quality": None,
        },
        {
            "id": "H11-TBL-002",
            "question": "What is the status of Beacon in the budget status register?",
            "family": "direct_fact",
            "aliases": [NEW_ALIAS],
            "anchor_page": 1,
            "language": "en",
            "answer_shape": "record_field",
            "expected_facts": ["Beacon", "500", "Pending"],
            "expected_evidence": [{"document_alias": NEW_ALIAS, "pages": [1], "text_fragments": ["Beacon | 500 | Pending | Operations"]}],
            "expected_answer": None,
            "expected_abstention": False,
            "operation": "FACT_QA",
            "adversarial": True,
            "tags": ["table", "row_ownership", "value_collision", "adversarial_table"],
            "source_quality": None,
        },
        {
            "id": "H11-TBL-003",
            "question": "Which record has Pending status, and what is its effective date?",
            "family": "direct_fact",
            "aliases": ["form_records"],
            "anchor_page": 2,
            "language": "mixed",
            "answer_shape": "record_field",
            "expected_facts": ["CI-102", "Pending", "2026-08-15"],
            "expected_evidence": [{"document_alias": "form_records", "pages": [2], "text_fragments": ["Record ID: CI-102", "Status: Pending", "Effective date: 2026-08-15"]}],
            "expected_answer": None,
            "expected_abstention": False,
            "operation": "FACT_QA",
            "adversarial": True,
            "tags": ["table", "form", "record_pairing", "column_ownership", "structured_records"],
            "source_quality": None,
        },
        {
            "id": "H11-LONG-001",
            "question": "In Governance section 1, how many months must Control 01 evidence be retained?",
            "family": "direct_fact",
            "aliases": ["long_hierarchy"],
            "anchor_page": 1,
            "language": "mixed",
            "answer_shape": "single_fact",
            "expected_facts": ["Control 01", "7 months"],
            "expected_evidence": [{"document_alias": "long_hierarchy", "pages": [1], "text_fragments": ["1. Governance section 1", "Control 01: evidence must be retained for 7 months."]}],
            "expected_answer": None,
            "expected_abstention": False,
            "operation": "FACT_QA",
            "adversarial": False,
            "tags": ["long_document", "early_section", "content_dispersion"],
            "source_quality": None,
        },
        {
            "id": "H11-LONG-002",
            "question": "In Governance section 12, how many months must Control 12 evidence be retained?",
            "family": "direct_fact",
            "aliases": ["long_hierarchy"],
            "anchor_page": 12,
            "language": "mixed",
            "answer_shape": "single_fact",
            "expected_facts": ["Control 12", "18 months"],
            "expected_evidence": [{"document_alias": "long_hierarchy", "pages": [12], "text_fragments": ["12. Governance section 12", "Control 12: evidence must be retained for 18 months."]}],
            "expected_answer": None,
            "expected_abstention": False,
            "operation": "FACT_QA",
            "adversarial": False,
            "tags": ["long_document", "middle_section", "content_dispersion"],
            "source_quality": None,
        },
        {
            "id": "H11-LONG-003",
            "question": "Find the heading for the section containing Control 20 and report its retention period.",
            "family": "section_locator",
            "aliases": ["long_hierarchy"],
            "anchor_page": 20,
            "language": "mixed",
            "answer_shape": "locator",
            "expected_facts": ["20. Governance section 20", "26 months"],
            "expected_evidence": [{"document_alias": "long_hierarchy", "pages": [20], "text_fragments": ["20. Governance section 20", "Control 20: evidence must be retained for 26 months."]}],
            "expected_answer": None,
            "expected_abstention": False,
            "operation": "SECTION_LOOKUP",
            "adversarial": False,
            "tags": ["long_document", "late_section", "section_locator", "content_dispersion"],
            "source_quality": None,
            "structural": {
                "scope_id": None,
                "heading": "20. Governance section 20",
                "kind": "section",
                "ordinal": "20",
                "pages": [20],
                "boundary_required": True,
            },
        },
    ]


def _materialize_new_cases(truth_cases: list[dict[str, Any]], truth_docs: dict[str, dict[str, Any]], corpus_docs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {item["id"]: item for item in truth_cases}
    profiles = {
        "H11-MD-001": _profile(["conflict_old", "conflict_current"], truth_docs, notes=["Two plausible near-duplicate policy revisions; only current revision supports the scoped answer."]),
    }
    # Keep profile construction explicit so every overlap is visible in the source.
    profiles["H11-MD-002"] = _profile(["native_th", "native_en"], truth_docs, notes=["Cross-document split evidence: one fact per native document."])
    profiles["H11-MD-003"] = _profile(["table_dominant", "multicolumn"], truth_docs, notes=["Cross-document comparison exercises a table row and an independent text column."])
    profiles["H11-MD-004"] = _profile(["conflict_old", "conflict_current"], truth_docs, notes=["Updated-versus-obsolete policy scope; current effective date is required."])
    profiles["H11-MD-005"] = _profile(["conflict_old", "conflict_current"], truth_docs, notes=["Both documents discuss the topic, but neither supports the requested 48-month claim."])
    profiles["H11-TBL-001"] = _profile(["table_dominant"], truth_docs, notes=["Regional table row and column ownership are required."])
    profiles["H11-TBL-002"] = _profile([NEW_ALIAS], truth_docs, notes=["Duplicate budget value across rows makes row identity necessary."])
    profiles["H11-TBL-003"] = _profile(["form_records"], truth_docs, notes=["Repeated form labels require record pairing by identifier."])
    profiles["H11-LONG-001"] = _profile(["long_hierarchy"], truth_docs, notes=["Early section of a genuine 20-page hierarchical document."])
    profiles["H11-LONG-002"] = _profile(["long_hierarchy"], truth_docs, notes=["Middle section of a genuine 20-page hierarchical document."])
    profiles["H11-LONG-003"] = _profile(["long_hierarchy"], truth_docs, notes=["Late section locator in a genuine 20-page hierarchical document."])

    cases: list[dict[str, Any]] = []
    for item in _new_truth_cases():
        aliases = list(item["aliases"])
        evidence = item.get("expected_evidence") or []
        expected = _expected(
            contract="ABSTAIN" if item["expected_abstention"] else ("COMPARISON" if item["family"] == "comparison" else ("LOCATOR" if item["family"] == "section_locator" else ("STRUCTURED" if item["family"] == "structured_multi_record" else "DIRECT"))),
            facts=list(item["expected_facts"]),
            evidence=evidence,
            relevant_aliases=aliases,
            expected_abstention=bool(item["expected_abstention"]),
            expected_answer=item.get("expected_answer"),
            required=["abstain"] if item["expected_abstention"] else ["answer", "citation"],
            forbidden=["external_knowledge"] if item["expected_abstention"] else [],
            structural=item.get("structural"),
            truth_docs=truth_docs,
            corpus_docs=corpus_docs,
        )
        cases.append(_case(
            case_id=item["id"],
            question=item["question"],
            aliases=aliases,
            primary=aliases[0],
            page=int(item["anchor_page"]),
            operation=item["operation"],
            family=item["family"],
            answer_shape=item["answer_shape"],
            profile=profiles[item["id"]],
            expected_behavior=expected,
            tags=list(item.get("tags") or []),
            adversarial=bool(item.get("adversarial")),
            corpus_docs=corpus_docs,
        ))
    return cases


def build(*, manifest_path: Path = DEFAULT_MANIFEST, truth_path: Path = DEFAULT_TRUTH) -> dict[str, Any]:
    h1_manifest = json.loads(H1_MANIFEST.read_text(encoding="utf-8"))
    h1_truth = json.loads(H1_TRUTH.read_text(encoding="utf-8"))
    H11_PACKAGE.mkdir(parents=True, exist_ok=True)
    H11_CORPUS.mkdir(parents=True, exist_ok=True)
    new_pdf = H11_CORPUS / "het-budget-status-table.pdf"
    _write_budget_pdf(new_pdf)

    corpus_docs = {str(item["alias"]): copy.deepcopy(item) for item in h1_manifest["corpus"]}
    corpus_docs[NEW_ALIAS] = {
        "alias": NEW_ALIAS,
        "filename": new_pdf.name,
        "lane": "controlled",
        "document_id": NEW_PLACEHOLDER,
        "bot_id": BOT_ID,
        "expected_pages": 2,
        "sha256": _hash(new_pdf),
        "profile": {
            "text_source": ["clean_native"],
            "language": ["en"],
            "layout": ["complex_layout"],
            "structure": ["flat_headings"],
            "content": ["tables"],
            "quality": ["clean"],
            "scale": ["short"],
            "notes": ["native table with duplicate budget values; row identity is authoritative"],
        },
        "source_path": str(new_pdf.relative_to(WORKSPACE)).replace("/", "/"),
        "known_conflict_group": "budget_status_rows",
        "observed_source_pages": _observed_pages(new_pdf),
    }
    truth_docs = {str(item["alias"]): copy.deepcopy(item) for item in h1_truth["documents"]}
    truth_docs[NEW_ALIAS] = {
        "alias": NEW_ALIAS,
        "filename": new_pdf.name,
        "title": "Budget Status Register",
        "lane": "controlled",
        "profile": copy.deepcopy(corpus_docs[NEW_ALIAS]["profile"]),
        "pages": [
            {"page": 1, "source": "native", "heading": "BUDGET STATUS REGISTER", "truth_lines": [
                "BUDGET STATUS REGISTER",
                "Project | Budget | Status | Owner",
                "Atlas | 500 | Approved | Finance",
                "Beacon | 500 | Pending | Operations",
                "Cedar | 750 | Approved | Compliance",
            ]},
            {"page": 2, "source": "native", "heading": "REGISTER NOTES", "truth_lines": [
                "REGISTER NOTES",
                "Each row is identified by Project. Budget values may repeat across projects; status and owner belong to the same project row.",
            ]},
        ],
        "source_path": corpus_docs[NEW_ALIAS]["source_path"],
        "known_conflict_group": "budget_status_rows",
        "sha256": corpus_docs[NEW_ALIAS]["sha256"],
        "observed_source_pages": corpus_docs[NEW_ALIAS]["observed_source_pages"],
        "expected_pages": 2,
        "activated_document_id": NEW_PLACEHOLDER,
    }
    truth_cases = copy.deepcopy(h1_truth["cases"]) + _new_truth_cases()
    materialized_new_cases = _materialize_new_cases(truth_cases, truth_docs, corpus_docs)
    # The source truth above is the canonical new-case definition. The manifest is a
    # separately materialized evaluation contract and retains every H1 object byte-for-byte.
    manifest_cases = copy.deepcopy(h1_manifest["cases"]) + materialized_new_cases
    h11_truth = copy.deepcopy(h1_truth)
    h11_truth["dataset_version"] = "heterogeneous-1.1"
    h11_truth["supersedes"] = str(H1_TRUTH.resolve())
    h11_truth["documents"] = list(truth_docs.values())
    h11_truth["cases"] = truth_cases
    h11_truth["labels_are_source_derived"] = True
    h11_truth["production_output_used_for_labels"] = False
    manifest = {
        "schema_version": h1_manifest["schema_version"],
        "dataset": "sundae-heterogeneous-corpus",
        "version": "heterogeneous-1.1",
        "source_artifact": str(truth_path.resolve()),
        "labels_are_source_derived": True,
        "production_output_used_for_labels": False,
        "supersedes": str(H1_MANIFEST.resolve()),
        "corpus": list(corpus_docs.values()),
        "cases": manifest_cases,
        "thresholds": copy.deepcopy(h1_manifest["thresholds"]),
        "frozen_before_scored_run": False,
        "freeze_timestamp_utc": None,
        "freeze_validation_artifact": None,
    }
    truth_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    truth_path.write_text(json.dumps(h11_truth, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "manifest": str(manifest_path.resolve()),
        "truth": str(truth_path.resolve()),
        "new_document": str(new_pdf.resolve()),
        "new_case_count": len(materialized_new_cases),
        "final_case_count": len(manifest_cases),
        "new_document_placeholder": NEW_PLACEHOLDER,
    }, ensure_ascii=False))
    return manifest


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--truth", type=Path, default=DEFAULT_TRUTH)
    args = parser.parse_args()
    build(manifest_path=args.manifest, truth_path=args.truth)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
