"""The ``fake_photo_path`` fixture: the front's photo calls a project delete makes.

Registered as a plugin in ``tests/conftest.py`` (pytest ``pytest_plugins``,
https://docs.pytest.org/en/stable/how-to/writing_plugins.html) so the delete tests of
``tests/projects`` and ``tests/tasks`` share one copy.
"""

from __future__ import annotations

from unittest.mock import MagicMock, create_autospec

import pytest


@pytest.fixture
def fake_photo_path(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """``forget_originals`` answers a count; no real front URL is set. The fake is specced on the
    real client, so every coroutine method of it is awaitable and a call it does not have fails
    (https://docs.python.org/3/library/unittest.mock.html#autospeccing)."""
    from src.clients.photo_path import PhotoPathClient
    from src.services.erasure import runner

    client = create_autospec(PhotoPathClient, instance=True)
    client.remove_tree.return_value = True
    client.forget_originals.return_value = 0
    client.forget_derived.return_value = 0
    monkeypatch.setattr(runner, 'get_photo_path_client', lambda: client)
    return client
