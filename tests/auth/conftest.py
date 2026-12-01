"""Fixtures of the sign-in tests: an in-memory world and a client of the real app on it."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from _world import World, install
from fastapi.testclient import TestClient

from src.app.factory import create_app
from src.core import client_ip
from src.services.accounts import hash_limiter, passwords


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> World:
    """A small blocklist in a temporary file (the real list is the owner's to add), and the services
    pointed at dictionaries instead of PostgreSQL and Valkey."""
    listed = tmp_path / 'common_passwords.txt'
    listed.write_text('correct horse battery staple\n', encoding='utf-8')
    monkeypatch.setattr(passwords, 'COMMON_PASSWORDS_FILE', listed)
    passwords._read_common_passwords.cache_clear()
    hash_limiter._Slots.limiter = None
    state = World()
    install(state, monkeypatch)
    monkeypatch.setattr(client_ip._RESOLVED, 'addresses', frozenset())
    monkeypatch.setattr(client_ip, '_resolve', lambda _names: frozenset())
    return state


@pytest.fixture
def client(world: World) -> TestClient:
    """No ``with``: the lifespan (pools, workers) is not started, only the app's own dependencies."""
    return TestClient(create_app(), raise_server_exceptions=False)
