from app.services.system_notices import SystemNotice, public_notices, inline_notices, project_message
from app.routers.widget import _widget_message
from types import SimpleNamespace


def test_history_keeps_caveat_and_projects_only_public_widget_notices():
    answer = "Invoice total cannot be confirmed: the last digit is unreadable."
    notice = SystemNotice("source_quality_degraded", "Source text has extraction errors.")
    notices = public_notices(SimpleNamespace(system_notices=(notice,)))
    row = dict(id="m", role="assistant", content=answer, created_at="2026-01-01", metadata={"notices": notices, "private_trace": "not public"})
    modern = _widget_message(row, True)
    legacy = _widget_message(row, False)
    assert modern.content == answer and modern.notices == notices
    assert "private_trace" not in modern.model_dump()
    assert legacy.content == inline_notices(answer, notices) and legacy.notices == []
    assert project_message(row, True)["content"] == answer
    assert project_message(row, False)["content"].count(notice.message) == 1
    assert row["metadata"]["notices"] == notices


def test_old_history_without_metadata_is_unchanged():
    row = dict(id="m", role="assistant", content="Existing warning\nExisting answer", created_at="2026-01-01")
    assert _widget_message(row, True).content == row["content"]
    assert _widget_message(row, True).notices == []
    assert project_message(row, False)["content"] == row["content"]
