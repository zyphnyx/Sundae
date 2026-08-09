"""Small, dependency-free correlation helpers for P2 observability."""

from __future__ import annotations

import json
import logging
import uuid
from contextvars import ContextVar, Token
from typing import Any


_request_id: ContextVar[str | None] = ContextVar("sundae_request_id", default=None)


def bind_request_id(request_id: str) -> Token[str | None]:
    return _request_id.set(request_id)


def reset_request_id(token: Token[str | None]) -> None:
    _request_id.reset(token)


def get_request_id() -> str | None:
    return _request_id.get()


def new_trace_id() -> str:
    return uuid.uuid4().hex[:16]


def log_event(
    logger: logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    """Emit one structured, content-free operational event."""

    payload = {
        "event": event,
        "request_id": get_request_id(),
        **{key: value for key, value in fields.items() if value is not None},
    }
    logger.log(
        level,
        "telemetry %s",
        json.dumps(payload, ensure_ascii=True, separators=(",", ":"), default=str),
    )
