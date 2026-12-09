"""Offline regressions for server-owned lean source spans."""

from types import SimpleNamespace

import pytest

from app.services.lean_source_spans import (
    catalog_source_spans,
    quote_owned_by_role,
)


def _parent(text: str):
    return SimpleNamespace(text=text)


def test_catalog_uses_stable_offsets_for_paragraphs_roles_and_atomic_table_rows():
    purchase = (
        "Purchase request PR-17\nReference amount: 4800 baht.\n\n"
        "Reviewer:\n"
        "☑ Price checked\n"
        "☐ Vendor identity confirmed\n"
        "Note: Request a revised quotation.\n\n"
        "Approver:\n"
        "☐ Approve conditionally\n"
        "☑ Approve as submitted\n\n"
        "[Table row po.t1.r1]\n"
        "Item: Calibration pump\n"
        "Quantity: 2\n\n"
        "Delivery: West store\n"
        "[/Table row po.t1.r1]"
    )

    first = catalog_source_spans([_parent(purchase)])
    second = catalog_source_spans([_parent(purchase)])

    assert first == second
    assert [item["span_id"] for item in first] == [
        "s1.b1",
        "s1.b2",
        "s1.b3",
        "s1.b4",
    ]
    assert [item.get("role") for item in first] == [
        None,
        "reviewer",
        "approver",
        None,
    ]
    assert all("text" not in item for item in first)
    assert all("page" not in item and "bbox" not in item for item in first)

    recovered = [purchase[item["start"] : item["end"]] for item in first]
    assert recovered[0].startswith("Purchase request PR-17")
    assert "☑ Price checked" in recovered[1]
    assert "☐ Vendor identity confirmed" in recovered[1]
    assert "☐ Approve conditionally" in recovered[2]
    assert "☑ Approve as submitted" in recovered[2]
    assert recovered[3].startswith("[Table row po.t1.r1]")
    assert recovered[3].endswith("[/Table row po.t1.r1]")
    assert "Quantity: 2\n\nDelivery: West store" in recovered[3]


def test_catalog_numbers_blocks_per_source_and_skips_empty_parent_text():
    catalog = catalog_source_spans(
        [
            _parent("Reviewer:\nLot A accepted."),
            _parent(""),
            _parent("ผู้อนุมัติ:\n☑ รับรองผล"),
        ]
    )

    assert [item["span_id"] for item in catalog] == ["s1.b1", "s3.b1"]
    assert [item["source"] for item in catalog] == [1, 3]
    assert [item["role"] for item in catalog] == ["reviewer", "approver"]


def test_purchase_role_ownership_preserves_checkbox_state_without_inferring_selection():
    source = (
        "Reviewer:\n"
        "☑ Price checked\n"
        "☐ Approve conditionally\n\n"
        "Approver:\n"
        "☐ Approve conditionally\n"
        "☑ Approve as submitted"
    )

    assert quote_owned_by_role("☑ Price checked", source, "reviewer")
    assert quote_owned_by_role("☑ Approve as submitted", source, "approved by")
    assert not quote_owned_by_role("☑ Price checked", source, "approver")
    # The identical unchecked line occurs under two roles, so ownership is ambiguous.
    assert not quote_owned_by_role("☐ Approve conditionally", source, "reviewer")
    assert not quote_owned_by_role("☐ Approve conditionally", source, "approver")


def test_laboratory_thai_role_blocks_require_the_matching_owner():
    laboratory = (
        "ผลการทดสอบชุด L-24\n\n"
        "ผู้ตรวจสอบ:\n"
        "☑ ผ่านเกณฑ์ความบริสุทธิ์\n"
        "☐ ต้องทดสอบซ้ำ\n\n"
        "ผู้อนุมัติ:\n"
        "☐ อนุมัติแบบมีเงื่อนไข\n"
        "☑ รับรองผลการทดสอบ"
    )

    assert quote_owned_by_role("☑ ผ่านเกณฑ์ความบริสุทธิ์", laboratory, "ผู้ตรวจสอบ")
    assert quote_owned_by_role("☐ อนุมัติแบบมีเงื่อนไข", laboratory, "ผู้อนุมัติ")
    assert not quote_owned_by_role("☐ ต้องทดสอบซ้ำ", laboratory, "ผู้อนุมัติ")
    assert not quote_owned_by_role("ผลการทดสอบชุด L-24", laboratory, "reviewer")


def test_role_proof_fails_for_missing_colon_unknown_role_and_cross_block_quote():
    no_role_header = "Reviewer\nLot A accepted."
    role_blocks = "Reviewer:\nLot A accepted.\n\nApprover:\nLot B accepted."

    assert not quote_owned_by_role("Lot A accepted.", no_role_header, "reviewer")
    assert not quote_owned_by_role("Lot A accepted.", role_blocks, "auditor")
    assert not quote_owned_by_role(
        "Lot A accepted. Approver: Lot B accepted.",
        role_blocks,
        "reviewer",
    )
    assert quote_owned_by_role("Lot A accepted.", no_role_header, None)


def test_default_membership_collapses_whitespace_and_optional_callback_controls_case():
    source = "Reviewer:\nLot   A\tpassed."

    assert quote_owned_by_role("Lot A passed.", source, "reviewer")
    assert not quote_owned_by_role("lot a passed.", source, "reviewer")
    assert quote_owned_by_role(
        "lot a passed.",
        source,
        "reviewer",
        normalize=lambda value: " ".join(value.casefold().split()),
    )


def test_signatory_headers_work_in_english_and_thai():
    english = "Signed by: Morgan Lee\nSignature recorded."
    thai = "ผู้ลงนาม： กานต์ ใจดี\nลงวันที่ 12 มีนาคม"

    assert quote_owned_by_role("Signature recorded.", english, "signatory")
    assert quote_owned_by_role("ลงวันที่ 12 มีนาคม", thai, "ผู้ลงนาม")


def test_table_row_with_multiple_role_headers_does_not_guess_ownership():
    source = (
        "[Table row lab.t2.r4]\n"
        "Reviewer: Lot accepted.\n"
        "Approver: Release authorized.\n"
        "[/Table row lab.t2.r4]"
    )

    catalog = catalog_source_spans([_parent(source)])
    assert len(catalog) == 1
    assert "role" not in catalog[0]
    assert not quote_owned_by_role("Lot accepted.", source, "reviewer")
    assert not quote_owned_by_role("Release authorized.", source, "approver")


@pytest.mark.parametrize("prefix,note", [
    ("Hazard: Supplier identity unverified.", "Release purchase order."),
    ("Deviation: Assay must be repeated.", "Release sample batch."),
])
def test_table_prefix_cannot_inherit_later_role(prefix, note):
    row = f"[Table row synthetic.r1]\n{prefix}\nApprover: {note}\n[/Table row synthetic.r1]"
    assert "role" not in catalog_source_spans([_parent(row)])[0]
    assert not quote_owned_by_role(prefix, row, "approver")
    # A mixed row stays atomic and unowned; a role-led row remains supported.
    role_led = f"[Table row synthetic.r2]\nApprover: {note}\n[/Table row synthetic.r2]"
    assert quote_owned_by_role(note, role_led, "approver")


def test_thai_statutory_clause_lead_and_wrapped_tail_survive_pdf_blank_lines():
    """PDF_MID_SENTENCE_STATUTORY_SPAN_SPLIT: single-line clause leads and short statutory refs stay joined."""
    statute = (
        "มาตรา ๑๔ ให้มีคณะกรรมการตรวจท่าเรือคณะหนึ่งซึ่งประธานแต่งตั้ง\n\n"
        "จำนวนห้าคนทำหน้าที่ตรวจสอบความปลอดภัยตามมาตรา ๑๒\n\n"
        "ให้คณะกรรมการเลือกประธานหนึ่งคน\n\n"
        "กรรมการไม่มีสิทธิรับรองใบอนุญาต\n\n"
        "ตามมาตรา ๑๒"
    )
    catalog = catalog_source_spans([_parent(statute)])
    recovered = [statute[item["start"] : item["end"]] for item in catalog]
    assert len(recovered) == 3
    assert "มาตรา ๑๔" in recovered[0] and "จำนวนห้าคน" in recovered[0]
    assert recovered[1] == "ให้คณะกรรมการเลือกประธานหนึ่งคน"
    assert "กรรมการไม่มีสิทธิรับรองใบอนุญาต" in recovered[2] and recovered[2].endswith("ตามมาตรา ๑๒")


def test_english_statutory_clause_lead_with_lowercase_continuation_stays_joined():
    statute = (
        "Article 18 The harbor master shall inspect each berth\n\n"
        "within fourteen days of berthing.\n\n"
        "Article 19 Separate record rule."
    )
    catalog = catalog_source_spans([_parent(statute)])
    recovered = [statute[item["start"] : item["end"]] for item in catalog]
    assert len(recovered) == 2
    assert "Article 18" in recovered[0] and "within fourteen days of berthing." in recovered[0]
    assert recovered[1] == "Article 19 Separate record rule."


@pytest.mark.parametrize("text", [
    "Section 5.3 Calibration\n\nWe calibrated all valves.",
    "มาตรา ๑๔\n\nให้มีคณะกรรมการตรวจท่าเรือ",
    "มาตรา ๑๔ ให้ตั้งคณะกรรมการท่าเรือตามประกาศนี้\n\nในกรณีที่ตำแหน่งว่างลงให้แต่งตั้งใหม่",
])
def test_standalone_headings_and_new_paragraph_openers_stay_separate_spans(text):
    catalog = catalog_source_spans([_parent(text)])
    assert len(catalog) == 2


@pytest.mark.asyncio
async def test_statutory_mid_sentence_span_merge_unblocks_combined_claim_number_e2e():
    import json
    from app.services import lean_answer as lean
    from tests.test_lean_answer import planned
    from tests.test_lean_unit_citations import unit_review

    statute = (
        "มาตรา ๑๔ ให้มีคณะกรรมการตรวจท่าเรือคณะหนึ่งซึ่งประธานแต่งตั้ง\n\n"
        "จำนวนห้าคนทำหน้าที่ตรวจสอบความปลอดภัยตามมาตรา ๑๒"
    )
    claim = "จำนวนสมาชิกของคณะกรรมการตาม มาตรา ๑๔ คือ 5 คน"
    raw = json.dumps({
        "status": "answered",
        "missing_fields": [],
        "claims": [{"text": claim, "spans": ["s1.b1"], "entities": []}],
    }, ensure_ascii=False)
    reviewer = unit_review(True)
    result = await lean.finalize_lean_response(raw, planned(statute), review_fn=reviewer)
    assert result.answer and claim in result.answer
    assert result.rejection_reason is None
    reviewer.assert_awaited_once()
