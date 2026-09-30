from __future__ import annotations

import logging
from unittest.mock import AsyncMock

import httpx
import pytest

from app.routers import webhook_line
from app.services import line_service
from app.services.line_service import LineDeliveryOutcome, LineDeliveryStatus


def _outcome(
    status: LineDeliveryStatus,
    *,
    operation: str = "reply",
    status_code: int | None = None,
    error_message: str | None = None,
) -> LineDeliveryOutcome:
    return LineDeliveryOutcome(
        operation=operation,
        status=status,
        status_code=status_code,
        error_message=error_message,
    )


class _LineClient:
    def __init__(self, response=None, error: Exception | None = None):
        self.response = response
        self.error = error

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def post(self, *_args, **_kwargs):
        if self.error is not None:
            raise self.error
        return self.response


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message,expected",
    (
        ("Invalid reply token", LineDeliveryStatus.INVALID_REPLY_TOKEN),
        ("The request body has 1 error(s)", LineDeliveryStatus.API_ERROR),
    ),
)
async def test_reply_outcome_classifies_only_explicit_invalid_token(
    monkeypatch,
    message,
    expected,
):
    response = httpx.Response(
        400,
        json={"message": message},
        request=httpx.Request("POST", "https://api.line.test/reply"),
    )
    monkeypatch.setattr(
        line_service.httpx,
        "AsyncClient",
        lambda **_kwargs: _LineClient(response=response),
    )

    result = await line_service.reply_message_outcome(
        "reply-token", "answer", "access"
    )

    assert result.status is expected
    assert result.status_code == 400


@pytest.mark.asyncio
async def test_reply_timeout_is_an_ambiguous_transport_failure(monkeypatch):
    request = httpx.Request("POST", "https://api.line.test/reply")
    monkeypatch.setattr(
        line_service.httpx,
        "AsyncClient",
        lambda **_kwargs: _LineClient(
            error=httpx.ReadTimeout("synthetic timeout", request=request)
        ),
    )

    result = await line_service.reply_message_outcome(
        "reply-token", "answer", "access"
    )

    assert result.status is LineDeliveryStatus.TRANSPORT_ERROR
    assert result.status_code is None


@pytest.mark.asyncio
async def test_confirmed_invalid_reply_token_falls_back_to_push(monkeypatch):
    reply = AsyncMock(return_value=_outcome(
        LineDeliveryStatus.INVALID_REPLY_TOKEN,
        status_code=400,
        error_message="Invalid reply token",
    ))
    push = AsyncMock(return_value=_outcome(LineDeliveryStatus.SENT, operation="push", status_code=200))
    monkeypatch.setattr(webhook_line, "reply_message_outcome", reply)
    monkeypatch.setattr(webhook_line, "push_message_outcome", push)

    result = await webhook_line._deliver_line_answer(
        "reply-token", "U123", "answer", "access"
    )

    reply.assert_awaited_once_with("reply-token", "answer", "access")
    push.assert_awaited_once_with("U123", "answer", "access")
    assert result.status is LineDeliveryStatus.SENT
    assert result.operation == "push"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,status_code",
    (
        (LineDeliveryStatus.TRANSPORT_ERROR, None),
        (LineDeliveryStatus.API_ERROR, 500),
        (LineDeliveryStatus.API_ERROR, 400),
    ),
)
async def test_ambiguous_or_unrelated_reply_failure_does_not_push(
    monkeypatch,
    status,
    status_code,
):
    reply_result = _outcome(status, status_code=status_code, error_message="failure")
    monkeypatch.setattr(
        webhook_line,
        "reply_message_outcome",
        AsyncMock(return_value=reply_result),
    )
    push = AsyncMock()
    monkeypatch.setattr(webhook_line, "push_message_outcome", push)

    result = await webhook_line._deliver_line_answer(
        "reply-token", "U123", "answer", "access"
    )

    assert result is reply_result
    push.assert_not_awaited()


@pytest.mark.asyncio
async def test_push_failure_is_returned_and_logged(monkeypatch, caplog):
    monkeypatch.setattr(
        webhook_line,
        "reply_message_outcome",
        AsyncMock(return_value=_outcome(LineDeliveryStatus.INVALID_REPLY_TOKEN)),
    )
    push_result = _outcome(
        LineDeliveryStatus.API_ERROR,
        operation="push",
        status_code=429,
        error_message="rate limited",
    )
    monkeypatch.setattr(
        webhook_line,
        "push_message_outcome",
        AsyncMock(return_value=push_result),
    )

    with caplog.at_level(logging.ERROR):
        result = await webhook_line._deliver_line_answer(
            "reply-token", "U123", "answer", "access"
        )

    assert result is push_result
    assert "Push fallback failed" in caplog.text
    assert "429" in caplog.text


@pytest.mark.asyncio
async def test_existing_boolean_reply_caller_remains_compatible(monkeypatch):
    detailed = AsyncMock(return_value=_outcome(LineDeliveryStatus.SENT, status_code=200))
    monkeypatch.setattr(line_service, "reply_message_outcome", detailed)

    sent = await line_service.reply_message("reply-token", "answer", "access")

    assert sent is True
    detailed.assert_awaited_once_with("reply-token", "answer", "access")


@pytest.mark.asyncio
async def test_existing_boolean_push_caller_remains_compatible(monkeypatch):
    detailed = AsyncMock(return_value=_outcome(
        LineDeliveryStatus.API_ERROR,
        operation="push",
        status_code=429,
    ))
    monkeypatch.setattr(line_service, "push_message_outcome", detailed)

    sent = await line_service.push_message("U123", "answer", "access")

    assert sent is False
    detailed.assert_awaited_once_with("U123", "answer", "access")
