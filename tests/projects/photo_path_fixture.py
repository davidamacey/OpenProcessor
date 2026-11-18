"""The ``fake_photo_path`` fixture: the front's photo calls a project delete makes.

Registered as a plugin in ``tests/conftest.py`` (pytest ``pytest_plugins``,
https://docs.pytest.org/en/stable/how-to/writing_plugins.html) so the delete tests of
``tests/projects`` and ``tests/tasks`` share one copy.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest


@pytest.fixture
def fake_photo_path(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """``forget_originals`` answers a count; no real front URL is set."""
    from src.services.projects import delete as delete_mod

    client = MagicMock()
    client.forget_originals = AsyncMock(return_value=0)
    client.forget_derived = AsyncMock(return_value=0)
    monkeypatch.setattr(delete_mod, 'get_photo_path_client', lambda: client)
    return client
