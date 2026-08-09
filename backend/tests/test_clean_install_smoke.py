from pathlib import Path

import pytest

from scripts.clean_install_smoke import _require_loopback


@pytest.mark.parametrize(
    "url",
    (
        "http://127.0.0.1:54321",
        "http://localhost:8001",
        "postgresql://postgres:postgres@[::1]:54322/postgres",
    ),
)
def test_clean_install_accepts_only_loopback_targets(url: str) -> None:
    _require_loopback("test", url)


def test_clean_install_rejects_remote_target() -> None:
    with pytest.raises(RuntimeError, match="loopback-only"):
        _require_loopback("test", "https://example.supabase.co")


def test_orchestrator_has_no_remote_database_commands() -> None:
    script = (
        Path(__file__).resolve().parents[2] / "scripts" / "clean-install-smoke.ps1"
    ).read_text(encoding="utf-8")

    assert "supabase db push" not in script.lower()
    assert "supabase link" not in script.lower()
    assert 'invoke-checkednative "supabase" @("start")' in script.lower()
    assert "supabase stop --no-backup" in script.lower()
