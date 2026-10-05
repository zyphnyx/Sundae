"""Layout ownership and generated table markers never prove a source title."""
import pytest

from app.services.chunking import StructuredTextSegment
from app.services.title_identity import extract_source_title_identities


@pytest.mark.parametrize("domain,title,heading", [
    ("harbor", "Harbor Crane Inspection Guide", "Night Inspection Procedure"),
    ("orchard", "Orchard Irrigation Guide", "Calibration Procedure"),
])
def test_table_layout_rows_and_column_body_cannot_become_document_identity(domain, title, heading):
    segments = [
        StructuredTextSegment(f"[Table row 1]\n{domain} calibration reading\n[/Table row 1]", 1, 1,
            structural_owner="table-unit-1", source_block_ids=(f"{domain}:p1:table-1",)),
        StructuredTextSegment(title + "\nReview the equipment before use", 1, 1,
            source_block_ids=(f"{domain}:p1:title",)),
        StructuredTextSegment("Equipment readings and service requirements", 1, 1,
            structural_owner="column-unit-2", source_block_ids=(f"{domain}:p1:body",)),
        StructuredTextSegment("# " + heading, 1, 1,
            source_block_ids=(f"{domain}:p1:heading",)),
    ]
    identities = extract_source_title_identities(segments)
    assert [identity.title for identity in identities] == [title, "# " + heading]
    assert [identity.source_block_ids for identity in identities] == [
        (f"{domain}:p1:title",), (f"{domain}:p1:heading",)]


@pytest.mark.parametrize("title", ["Harbor Crane Inspection Guide", "Orchard Irrigation Guide"])
def test_column_wrapper_is_not_a_printed_title_but_its_opening_source_line_can_be(title):
    identities = extract_source_title_identities([
        StructuredTextSegment(f"[Column left]\n{title}\nFollow the recorded procedure\n[/Column left]", 1, 1,
            structural_owner="column-left", source_block_ids=("pymupdf:p1:b0",))])
    assert [identity.title for identity in identities] == [title]


def test_opening_prose_does_not_promote_a_later_body_line_to_title():
    identities = extract_source_title_identities([
        StructuredTextSegment("This paragraph records the inspection findings.\nEquipment requirements", 1, 1,
            source_block_ids=("pymupdf:p1:b0",))])
    assert identities == ()


@pytest.mark.parametrize(("furniture", "title", "furniture_first"), [
    ("Page 1 of 12", "Harbor Logistics Annual Review", True),
    ("# หน้า ๒ ของ ๑๒", "คู่มือการดูแลสวนผลไม้", False),
])
def test_page_furniture_is_not_a_title_and_does_not_hide_the_printed_title(
    furniture,
    title,
    furniture_first,
):
    title_segment = StructuredTextSegment(
        title,
        1,
        1,
        source_block_ids=("synthetic:p1:title",),
    )
    furniture_segment = StructuredTextSegment(
        furniture,
        1,
        1,
        source_block_ids=("synthetic:p1:furniture",),
    )
    segments = (
        [furniture_segment, title_segment]
        if furniture_first
        else [title_segment, furniture_segment]
    )

    identities = extract_source_title_identities(segments)

    assert [identity.title for identity in identities] == [title]
    assert identities[0].source_block_ids == ("synthetic:p1:title",)
