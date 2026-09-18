"""Conservative layout cleanup before retrieval text loses its geometry.

Keep the original parser document untouched. Short text is not inherently
noise: table values, identifiers and body references must remain searchable.
"""
from __future__ import annotations

from dataclasses import replace
import re
import unicodedata
from typing import Any, Sequence

from app.services.native_pdf_extraction import CanonicalBlock


_NATIVE_LINE_ID = re.compile(r"^(pymupdf:p\d+:b\d+):l\d+$")
_NEW_ITEM = re.compile(
    r"^\s*(?:[-*•▪◦●]|\(?[0-9๐-๙]+[.)]|\([ก-ฮA-Za-z]\)|"
    r"(?:ข้อ|หมวด|บท|มาตรา)\s*(?:ที่\s*)?[0-9๐-๙]|"
    r"(?:section|chapter|article)\s+\w+|[A-Z]{2,8}[- .]*\d{2,6}\b)", re.I,
)
_SECTION = re.compile(r"^\s*(?:หมวด|บท|section\b|chapter\b)", re.I)
_CLAUSE_HEADING = re.compile(
    r"^\s*(?P<marker>ข้อ|ซ้อ)(?:\s*ที่)?\s*(?P<number>[0-9๐-๙]{1,4})"
    r"[.)](?![0-9๐-๙])\s*\S"
)
_THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")


def retrieval_document_with_clause_boundaries(document: Any) -> Any:
    """Prevent a mislabelled clause from inheriting the preceding clause title.

    Only marker-first, numbered Thai clauses become peer headings. The known
    OCR marker 'ซ้อ' additionally needs the immediately preceding ordinal on
    the same page and at the same left margin. Never infer missing numbers or
    rewrite body prose, tables, footnotes or the canonical parser document.
    """
    from docling_core.types.doc import DocItemLabel, DoclingDocument, SectionHeaderItem, TextItem

    if not isinstance(document, DoclingDocument):
        return document
    changes = []
    previous = None
    clause_level = 1
    for item, _ in document.iterate_items():
        if (not isinstance(item, TextItem) or item.children or len(item.prov) != 1
                or item.label not in {DocItemLabel.TEXT, DocItemLabel.PARAGRAPH, DocItemLabel.SECTION_HEADER}):
            continue
        match = _CLAUSE_HEADING.match(item.text)
        if match is None:
            if isinstance(item, SectionHeaderItem):
                # New clauses belong below their section, not beside it;
                # otherwise contextualization silently drops the section title.
                clause_level = item.level + 1
                previous = None
            continue
        number = int(match["number"].translate(_THAI_DIGITS))
        prov = item.prov[0]
        text = item.text
        if match["marker"] == "ซ้อ":
            if (previous is None or number != previous[0] + 1
                    or prov.page_no != previous[1]
                    or abs(prov.bbox.l - previous[2]) > 20):
                continue
            text = text[:match.start("marker")] + "ข้อ" + text[match.end("marker"):]
        if isinstance(item, SectionHeaderItem):
            clause_level = item.level
        previous = (number, prov.page_no, prov.bbox.l)
        if not isinstance(item, SectionHeaderItem) or text != item.text:
            changes.append((item.self_ref, text, clause_level))
    if not changes:
        return document
    cleaned = document.model_copy(deep=True)
    for ref, text, level in changes:
        # Keep the original reference as the boundary. A body paragraph must
        # remain chunkable: HybridChunker omits heading-only nodes, including
        # a final short clause followed only by a seal/image.
        index = int(ref.rsplit("/", 1)[1])
        item = cleaned.texts[index]
        if isinstance(item, SectionHeaderItem):
            item.text = text
            continue
        marker = _CLAUSE_HEADING.match(text)
        assert marker is not None
        marker_end = marker.end("number") + 1  # Include the source delimiter.
        heading = SectionHeaderItem.model_validate({
            **item.model_dump(), "text": text[:marker_end],
            "label": DocItemLabel.SECTION_HEADER, "level": level,
        })
        for prov in heading.prov:
            prov.charspan = (0, len(heading.text))
        body = item.model_copy(deep=True)
        body.text = text[marker_end:].lstrip()
        for prov in body.prov:
            prov.charspan = (0, len(body.text))
        cleaned.texts[index] = heading
        cleaned.insert_item_after_sibling(new_item=body, sibling=heading)
    return cleaned


def _native_paragraph_id(block: CanonicalBlock) -> str | None:
    if len(block.source_block_ids) != 1:
        return None
    match = _NATIVE_LINE_ID.fullmatch(block.source_block_ids[0])
    return match[1] if match else None


def group_native_paragraphs(blocks: Sequence[CanonicalBlock]) -> list[CanonicalBlock]:
    """Join wrapped lines of the same PDF text block, never columns or tables."""
    grouped: list[CanonicalBlock] = []
    previous: CanonicalBlock | None = None
    for block in blocks:
        join = False
        if (previous is not None and previous.bbox and block.bbox
                and previous.block_type == block.block_type == "text"
                and not previous.table_id and not block.table_id
                and previous.page_number == block.page_number
                and previous.column_id == block.column_id
                and _native_paragraph_id(previous) is not None
                and _native_paragraph_id(previous) == _native_paragraph_id(block)
                and not _NEW_ITEM.match(block.text)
                and not _SECTION.match(previous.text)):
            left, top, _, bottom = block.bbox
            px, py, _, pb = previous.bbox
            height, previous_height = bottom - top, pb - py
            join = (
                min(height, previous_height) > 0
                and max(height, previous_height) <= min(height, previous_height) * 1.25
                and top > py + previous_height * 0.4
                and -previous_height * 0.3 <= top - pb <= previous_height * 0.8
                and abs(left - px) <= previous_height * 2
            )
        if join:
            prior = grouped[-1]
            grouped[-1] = replace(
                prior, text=f"{prior.text.rstrip()} {block.text.lstrip()}",
                bbox=(min(prior.bbox[0], block.bbox[0]), prior.bbox[1],
                      max(prior.bbox[2], block.bbox[2]), block.bbox[3]),
                source_block_ids=(*prior.source_block_ids, *block.source_block_ids),
                recovery_reasons=tuple(dict.fromkeys((*prior.recovery_reasons, *block.recovery_reasons))),
            )
        else:
            grouped.append(block)
        previous = block
    return grouped


def _layout_label(text: str) -> str:
    # Used only to recognize furniture despite OCR spacing/diacritics, not to
    # rewrite source text or guess spellings in the answer evidence.
    return "".join(c for c in unicodedata.normalize("NFKD", text).casefold()
                   if not c.isspace() and unicodedata.category(c) != "Mn")


_REGISTRATION_STAMP = re.compile(r"^.{0,5}จ[ดต]ทห?ะ[เแ][บป]ยนเม[อย].*[0-9๐-๙]")
_SIGNATURE_ROLE = re.compile(r"^กรรมการผขอจดทะ[เแ][บป]ยน$")
_DEPARTMENT = re.compile(r"^กรม.+กระทรวง")
_DOCUMENT_NUMBER = re.compile(r"[0-9๐-๙]{10,}")
_REGISTRAR = re.compile(r"(?:\((?:นาย|นาง|นางสาว).+\)(?:นายทะเบยน)?|นายทะเบยน)")
_ISSUED_TIME = re.compile(r"^[0-9๐-๙]{1,2}.+25[0-9]{2}เวลา[0-9]{1,2}[:.][0-9]{2}")
_REFERENCE = re.compile(r"(?:ref(?:erence)?[:#]?)[a-z0-9./-]{6,}$")
_PAGINATION = re.compile(r"(?:หนา|page)[0-9๐-๙]+(?:ของจานวน|of|/)[0-9๐-๙]+(?:หนา|pages?)?$")
_PRINTED = re.compile(r"^จ[ดต]พมพ.*(?:เมอ|เวลา)")


def retrieval_document_without_furniture(document: Any) -> Any:
    """Remove positively identified page furniture from a retrieval-only copy.

    Geometry plus recognizable administrative text is required. A word such
    as 'registration', a short code, or an OCR confidence alone is not a reason
    to discard evidence. Tables, footnotes and nodes owning children are kept.
    """
    from docling_core.types.doc import DocItemLabel, DoclingDocument, TextItem

    if not isinstance(document, DoclingDocument):
        return document
    candidates = []
    labels = {DocItemLabel.TEXT, DocItemLabel.PARAGRAPH, DocItemLabel.TITLE,
              DocItemLabel.SECTION_HEADER, DocItemLabel.HANDWRITTEN_TEXT,
              DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER, DocItemLabel.CAPTION}
    for item, _ in document.iterate_items():
        if (not isinstance(item, TextItem) or item.label not in labels
                or item.children or len(item.prov) != 1):
            continue
        prov = item.prov[0]
        page = document.pages.get(prov.page_no)
        if page is None or page.size.height <= 0:
            continue
        box = prov.bbox.to_top_left_origin(page.size.height)
        top, bottom = box.t / page.size.height, box.b / page.size.height
        if not 0 <= top <= bottom <= 1:
            continue
        candidates.append((item, prov.page_no, top, bottom, _layout_label(item.text)))

    stamped_pages = {page for item, page, top, _, label in candidates
                     if top < 0.3 and len(item.text) <= 100 and _REGISTRATION_STAMP.match(label)}
    department_pages = {page for item, page, top, _, label in candidates
                        if top < 0.3 and len(item.text) <= 100 and _DEPARTMENT.match(label)}
    document_numbers: dict[int, set[str]] = {}
    for item, page, top, _, label in candidates:
        if top < 0.3 and len(item.text) <= 120 and "วนท" in label:
            numbers = _DOCUMENT_NUMBER.findall(label)
            if numbers:
                document_numbers.setdefault(page, set()).update(numbers)
    stamped_pages |= department_pages & document_numbers.keys()
    signature_tops: dict[int, list[float]] = {}
    footer_tops: dict[int, list[float]] = {}
    for item, page, top, _, label in candidates:
        # The signer's role is more reliable than OCR of the handwriting or
        # a body sentence explaining when a shareholder must sign a form.
        if top >= 0.65 and len(item.text) <= 100 and _SIGNATURE_ROLE.fullmatch(label):
            signature_tops.setdefault(page, []).append(top)
        if top >= 0.65 and len(item.text) <= 100 and _PRINTED.match(label):
            footer_tops.setdefault(page, []).append(top)

    excluded = set()
    for item, page, top, bottom, label in candidates:
        furniture = item.label in {DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER}
        short = len(item.text) <= 120
        if short and (top < 0.3 or bottom > 0.85):
            furniture |= bool(_PAGINATION.fullmatch(label) or _PRINTED.match(label))
        if short and top >= 0.65:
            furniture |= bool(_PRINTED.match(label))
            furniture |= bool(_REFERENCE.fullmatch(label)) and (
                (top >= 0.88 and page in stamped_pages)
                or any(abs(top - anchor) <= 0.025 for anchor in footer_tops.get(page, ()))
                or bool(set(_DOCUMENT_NUMBER.findall(label)) & document_numbers.get(page, set()))
            )
            # A bounded signature band also catches OCR of the handwriting.
            furniture |= (
                not _NEW_ITEM.match(item.text)
                and any(anchor - 0.025 <= top <= anchor + 0.05
                        for anchor in signature_tops.get(page, ()))
            )
        if short and top < 0.3 and page in stamped_pages:
            furniture |= bool(
                _REGISTRATION_STAMP.match(label)
                or _DEPARTMENT.match(label)
                or (_DOCUMENT_NUMBER.search(label) and "วนท" in label)
                or _REGISTRAR.fullmatch(label)
                or _ISSUED_TIME.match(label)
                or label == "สาเนาถกตอง"
            )
        if furniture:
            excluded.add(item.self_ref)
    if not excluded:
        return document
    cleaned = document.model_copy(deep=True)
    cleaned.delete_items(node_items=[item for item, _ in cleaned.iterate_items()
                                    if item.self_ref in excluded])
    return cleaned
