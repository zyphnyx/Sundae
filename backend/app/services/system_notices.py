"""Public presentation notices, independent of grounding and answer outcomes."""
from dataclasses import dataclass


@dataclass(frozen=True)
class SystemNotice:
    code: str
    message: str

    def to_dict(self):
        return {"code": self.code, "message": self.message}


def public_notices(result):
    return [notice.to_dict() for notice in getattr(result, "system_notices", ())]


def inline_notices(answer, notices):
    """Text-only clients receive the same warning alongside the answer."""
    messages = [n["message"] for n in notices if isinstance(n, dict) and isinstance(n.get("message"), str)]
    return "\n".join([*messages, answer]) if messages else answer


def project_message(record, supports_notices):
    """Render notices for old clients without altering the stored record."""
    row = dict(record)
    metadata = dict(row.get("metadata") or {})
    notices = metadata.get("notices") or []
    if not supports_notices:
        row["content"] = inline_notices(row["content"], notices)
        metadata["notices"] = []
    row["metadata"] = metadata
    return row
