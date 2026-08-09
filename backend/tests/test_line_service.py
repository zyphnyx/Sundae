"""Pure tests for LINE message packing."""

from app.services.line_service import (
    LINE_TEXT_TOO_LONG_NOTICE,
    _build_line_text_messages,
)


def test_line_messages_split_only_between_complete_units():
    first = "A" * 1500
    second = "B" * 1500

    messages = _build_line_text_messages(f"{first}\n{second}")

    assert [message["text"] for message in messages] == [first, second]


def test_line_messages_refuse_one_unsplittable_oversize_unit():
    messages = _build_line_text_messages("ก" * 2001)

    assert messages == [{"type": "text", "text": LINE_TEXT_TOO_LONG_NOTICE}]


def test_line_messages_report_when_complete_units_exceed_message_quota():
    units = [str(index) * 1500 for index in range(1, 7)]

    messages = _build_line_text_messages("\n".join(units))

    assert len(messages) == 5
    assert [message["text"] for message in messages[:4]] == units[:4]
    assert messages[-1]["text"] == LINE_TEXT_TOO_LONG_NOTICE
