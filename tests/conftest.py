"""Fixtures for the whole test suite."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _no_log_level_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keeps a developer's ``CTA_LOG`` from adding lines to stderr."""
    monkeypatch.delenv("CTA_LOG", raising=False)
