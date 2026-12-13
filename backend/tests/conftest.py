"""Isolate unit tests from local runtime lean-pipeline flags in backend/.env."""

from __future__ import annotations

import os
import sys

# Third-party pytest plugins (e.g., deepeval) can load backend/.env into
# os.environ before tests/conftest.py imports, and pydantic-settings also reads
# backend/.env directly. Pin opt-in lean runtime flags to their config.py
# defaults for the unit test suite; tests exercising lite or prose modes
# explicitly override them via monkeypatch.
os.environ["RAG_LEAN_LITE_MODE"] = "false"
os.environ["RAG_LEAN_PROSE_SYNTHESIS"] = "false"
os.environ["RAG_LEAN_OUTPUT_TOKENS"] = "2048"

_app_config = sys.modules.get("app.core.config")
if _app_config is not None:
    _app_config._settings = None
