"""REQUESTED_YEAR_UNIT_CONTEXT: synthetic orchard and ferry tables."""
import pytest

from app.services import lean_answer as lean
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_draft, unit_review


EXAMPLES = [
    (2562, "Orchard", "Q2/62", "47.25", "sales"),
    (2570, "Ferry", "Q4/70", "83.5", "receipts"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("year,subject,period,amount,metric", EXAMPLES)
@pytest.mark.parametrize("full_header", [True, False])
@pytest.mark.parametrize("question_style", ["year", "quarter", "thai_quarter"])
async def test_requested_be_year_is_supported_by_parent_or_abbreviated_table_period(
    year, subject, period, amount, metric, full_header, question_style,
):
    header = f"Annual figures for year {year}." if full_header else "Quarterly figures."
    table = f"| Business | Period | {metric} |\n| {subject} | {period} | {amount} credits |"
    qualifier = f"year {year}"
    if question_style == "quarter":
        qualifier = f"{period.split('/')[0]}/{year}"
    elif question_style == "thai_quarter":
        qualifier = f"ไตรมาส {period[1]}/{year}".translate(str.maketrans("0123456789", "๐๑๒๓๔๕๖๗๘๙"))
    question = f"What were {subject} {metric} for {qualifier}?"
    claim = f"{subject} {metric} for year {year} were {amount} credits."
    review = unit_review(True)
    result = await lean.finalize_lean_response(
        unit_draft(claim, [subject], address="s1.b2"),
        planned(header + "\n\n" + table, query=question), review_fn=review,
    )
    assert result.answer and claim in result.answer and result.grounded
    review.assert_awaited_once()
    assert review.await_args.args[1].evidence[0].quote == table


@pytest.mark.asyncio
@pytest.mark.parametrize("year,subject,period,amount,metric", EXAMPLES)
async def test_unrequested_amount_in_parent_cannot_be_borrowed(year, subject, period, amount, metric):
    source = (f"Annual figures for year {year}. Other division: 919 credits.\n\n"
              f"| {subject} | {period} | {amount} credits |")
    review = unit_review(True)
    claim = f"{subject} {metric} for year {year} were 919 credits."
    result = await lean.finalize_lean_response(unit_draft(claim, [subject], address="s1.b2"),
        planned(source, query=f"What were {subject} {metric} for year {year}?"), review_fn=review)
    assert result.answer is None and result.rejection_reason == "lean_unsupported_number"
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("year,subject,period,amount,metric", EXAMPLES)
async def test_year_not_requested_cannot_be_expanded(year, subject, period, amount, metric):
    source = f"| {subject} | {period} | {amount} credits |"
    review = unit_review(True)
    claim = f"{subject} {metric} for year {year} were {amount} credits."
    result = await lean.finalize_lean_response(unit_draft(claim, [subject]),
        planned(source, query=f"What {metric} are shown for {subject}?"), review_fn=review)
    assert result.answer is None and result.rejection_reason == "lean_unsupported_number"
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_short_amount_is_not_a_calendar_year():
    source = "Orchard sales were 62 credits."
    review = unit_review(True)
    result = await lean.finalize_lean_response(unit_draft("Orchard sales in year 2562 were 62 credits.", []),
        planned(source, query="What were Orchard sales in year 2562?"), review_fn=review)
    assert result.answer is None and result.rejection_reason == "lean_unsupported_number"
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("question", ["Does Nora have 2524 permits?", "Could Nora's permit count be 2524?"])
async def test_four_digit_quantity_is_not_a_year_qualifier(question):
    source = "Nora has 7 permits.\n\nThe archive retained 2524 permits."
    review = unit_review(True)
    result = await lean.finalize_lean_response(unit_draft("Nora has 2524 permits.", ["Nora"]),
        planned(source, query=question), review_fn=review)
    assert result.answer is None and result.rejection_reason == "lean_unsupported_number"
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_requested_year_cannot_be_reused_as_an_unsupported_amount():
    source = "Annual figures for year 2562.\n\n| Orchard | Q2/62 | 47.25 credits |"
    review = unit_review(True)
    result = await lean.finalize_lean_response(unit_draft(
        "Orchard sales were 2562 credits.", [], address="s1.b2"),
        planned(source, query="What were Orchard sales in year 2562?"), review_fn=review)
    assert result.answer is None and result.rejection_reason == "lean_unsupported_number"
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_parent_year_does_not_bypass_review_of_the_table_relation():
    source = "Annual figures for year 2562.\n\n| Orchard | Q2/61 | 47.25 credits |"
    review = unit_review(False)
    result = await lean.finalize_lean_response(unit_draft(
        "Orchard sales in year 2562 were 47.25 credits.", [], address="s1.b2"),
        planned(source, query="What were Orchard sales in year 2562?"), review_fn=review)
    assert result.answer is None and result.rejection_reason == "lean_claim_unsupported"
    review.assert_awaited_once()
