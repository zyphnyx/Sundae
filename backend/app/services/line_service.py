"""
SUNDAE Backend — LINE Messaging API Service

Provides helper functions for interacting with the LINE Messaging API:
  - reply_message: Send a reply via the Reply API (within webhook context)
  - push_message: Send a push message via the Push API (any time, e.g. from Inbox)

References:
  - Reply API: https://developers.line.biz/en/reference/messaging-api/#send-reply-message
  - Push API: https://developers.line.biz/en/reference/messaging-api/#send-push-message
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

import httpx

logger = logging.getLogger(__name__)

LINE_API_BASE = "https://api.line.me/v2/bot"
LINE_TEXT_MAX_CHARS = 2000
LINE_MAX_MESSAGES = 5
LINE_TEXT_TOO_LONG_NOTICE = (
    "คำตอบยาวเกินขีดจำกัดของ LINE กรุณาระบุหัวข้อหรือช่วงเอกสารให้แคบลง"
)


class LineDeliveryStatus(str, Enum):
    """Observable result of one LINE Messaging API request."""

    SENT = "sent"
    INVALID_REPLY_TOKEN = "invalid_reply_token"
    API_ERROR = "api_error"
    TRANSPORT_ERROR = "transport_error"


@dataclass(frozen=True, slots=True)
class LineDeliveryOutcome:
    operation: str
    status: LineDeliveryStatus
    status_code: int | None = None
    error_message: str | None = None

    @property
    def sent(self) -> bool:
        return self.status is LineDeliveryStatus.SENT

    def __bool__(self) -> bool:
        return self.sent


def _line_error_message(response: httpx.Response) -> str:
    """Extract LINE's bounded public error message without assuming JSON."""

    try:
        payload: Any = response.json()
    except (TypeError, ValueError):
        payload = None
    if isinstance(payload, Mapping):
        message = payload.get("message")
        if isinstance(message, str) and message.strip():
            return " ".join(message.split())
    return " ".join((response.text or "").split())[:500]


def _build_line_text_messages(text: str) -> list[dict[str, str]]:
    """Pack complete lines/sentences without truncating source evidence."""

    raw_units = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not raw_units:
        raw_units = [text or " "]

    complete_units: list[str] = []
    for unit in raw_units:
        if len(unit) <= LINE_TEXT_MAX_CHARS:
            complete_units.append(unit)
            continue
        sentence_units = [
            part.strip()
            for part in re.split(r"(?<=[.!?。！？])\s+", unit)
            if part.strip()
        ]
        if (
            len(sentence_units) <= 1
            or any(len(part) > LINE_TEXT_MAX_CHARS for part in sentence_units)
        ):
            return [{"type": "text", "text": LINE_TEXT_TOO_LONG_NOTICE}]
        complete_units.extend(sentence_units)

    packed: list[str] = []
    current = ""
    for unit in complete_units:
        candidate = f"{current}\n{unit}" if current else unit
        if len(candidate) <= LINE_TEXT_MAX_CHARS:
            current = candidate
            continue
        if current:
            packed.append(current)
        current = unit
    if current:
        packed.append(current)

    if len(packed) > LINE_MAX_MESSAGES:
        packed = packed[: LINE_MAX_MESSAGES - 1] + [LINE_TEXT_TOO_LONG_NOTICE]
    return [{"type": "text", "text": message} for message in packed]


async def reply_message_outcome(
    reply_token: str,
    text: str,
    access_token: str,
) -> LineDeliveryOutcome:
    """Send a reply and retain whether failure confirms an invalid token.

    Must be called within 1 minute of receiving the webhook event.
    """
    url = f"{LINE_API_BASE}/message/reply"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {access_token}",
    }
    payload = {
        "replyToken": reply_token,
        "messages": _build_line_text_messages(text),
    }

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(url, json=payload, headers=headers)

        if resp.status_code == 200:
            logger.info("[LINE] Reply sent OK (token=%s...)", reply_token[:10])
            return LineDeliveryOutcome(
                operation="reply",
                status=LineDeliveryStatus.SENT,
                status_code=resp.status_code,
            )
        error_message = _line_error_message(resp)
        status = (
            LineDeliveryStatus.INVALID_REPLY_TOKEN
            if resp.status_code == 400
            and error_message.casefold() == "invalid reply token"
            else LineDeliveryStatus.API_ERROR
        )
        logger.error(
            "[LINE] Reply API error: %d — %s", resp.status_code, error_message
        )
        return LineDeliveryOutcome(
            operation="reply",
            status=status,
            status_code=resp.status_code,
            error_message=error_message,
        )
    except Exception as exc:
        logger.error("[LINE] Reply API exception: %s", exc)
        return LineDeliveryOutcome(
            operation="reply",
            status=LineDeliveryStatus.TRANSPORT_ERROR,
            error_message=type(exc).__name__,
        )


async def reply_message(
    reply_token: str,
    text: str,
    access_token: str,
) -> bool:
    """Send a reply while preserving the historical boolean interface."""

    return bool(await reply_message_outcome(reply_token, text, access_token))


async def reply_with_quick_reply(
    reply_token: str,
    text: str,
    quick_reply_items: list[dict],
    access_token: str,
) -> bool:
    """Send a reply message with Quick Reply buttons for bot selection.

    Args:
        reply_token: The replyToken from the LINE webhook event.
        text: The prompt text shown above the Quick Reply buttons.
        quick_reply_items: List of quickReply item dicts (type/action).
        access_token: The LINE Channel Access Token.
    """
    url = f"{LINE_API_BASE}/message/reply"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {access_token}",
    }
    payload = {
        "replyToken": reply_token,
        "messages": [{
            "type": "text",
            "text": text,
            "quickReply": {"items": quick_reply_items},
        }],
    }
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(url, json=payload, headers=headers)
        if resp.status_code == 200:
            logger.info("[LINE] Quick Reply sent OK (token=%s...)", reply_token[:10])
            return True
        else:
            logger.error("[LINE] Quick Reply API error: %d — %s", resp.status_code, resp.text)
            return False
    except Exception as exc:
        logger.error("[LINE] Quick Reply API exception: %s", exc)
        return False


async def reply_flex_message(
    reply_token: str,
    flex_content: dict,
    alt_text: str,
    access_token: str,
) -> bool:
    """Send a Flex Message via the LINE Reply API."""
    url = f"{LINE_API_BASE}/message/reply"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {access_token}",
    }
    payload = {
        "replyToken": reply_token,
        "messages": [{
            "type": "flex",
            "altText": alt_text,
            "contents": flex_content,
        }],
    }
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(url, json=payload, headers=headers)
        if resp.status_code == 200:
            logger.info("[LINE] Flex Message sent OK (token=%s...)", reply_token[:10])
            return True
        else:
            logger.error("[LINE] Flex Message API error: %d — %s", resp.status_code, resp.text)
            return False
    except Exception as exc:
        logger.error("[LINE] Flex Message API exception: %s", exc)
        return False


async def push_message_outcome(
    user_id: str,
    text: str,
    access_token: str,
) -> LineDeliveryOutcome:
    """Send a push message and return a structured delivery result.

    Used by Inbox when admin replies to a LINE session — pushes the message
    directly to the customer's LINE app.
    """
    url = f"{LINE_API_BASE}/message/push"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {access_token}",
    }
    payload = {
        "to": user_id,
        "messages": _build_line_text_messages(text),
    }

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(url, json=payload, headers=headers)

        if resp.status_code == 200:
            logger.info("[LINE] Push sent to %s OK", user_id[:10])
            return LineDeliveryOutcome(
                operation="push",
                status=LineDeliveryStatus.SENT,
                status_code=resp.status_code,
            )
        error_message = _line_error_message(resp)
        logger.error(
            "[LINE] Push API error: %d — %s", resp.status_code, error_message
        )
        return LineDeliveryOutcome(
            operation="push",
            status=LineDeliveryStatus.API_ERROR,
            status_code=resp.status_code,
            error_message=error_message,
        )
    except Exception as exc:
        logger.error("[LINE] Push API exception: %s", exc)
        return LineDeliveryOutcome(
            operation="push",
            status=LineDeliveryStatus.TRANSPORT_ERROR,
            error_message=type(exc).__name__,
        )


async def push_message(
    user_id: str,
    text: str,
    access_token: str,
) -> bool:
    """Send a push while preserving the historical boolean interface."""

    return bool(await push_message_outcome(user_id, text, access_token))
