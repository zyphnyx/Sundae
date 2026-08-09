from __future__ import annotations

from scripts.verify_model_lock import verify


def test_model_lock_matches_runtime_defaults_and_installed_ocr() -> None:
    assert verify(check_installed=True) == []
