"""Fixtures of the sign-in tests: an in-memory world and a client of the real app on it."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from _full_app import full_app
from _world import World, install
from argon2 import PasswordHasher
from argon2.profiles import CHEAPEST
from fastapi.testclient import TestClient

from src.config.accounts import AccountSettings, account_settings
from src.core import client_ip
from src.services.accounts import hash_limiter, passwords


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[World]:
    """A small blocklist in a temporary file (the real list is the owner's to add), and the services
    pointed at dictionaries instead of PostgreSQL and Valkey.

    The settings these tests build carry argon2-cffi's cheapest profile
    (https://argon2-cffi.readthedocs.io/en/stable/parameters.html): a 64 MiB hash behind the 2-slot
    hashing limiter made the sign-in tests flake under host load. ``test_passwords`` proves the
    product profile.
    """
    read = AccountSettings.from_env
    monkeypatch.setattr(
        AccountSettings,
        'from_env',
        classmethod(
            lambda cls: replace(read(), password_hasher=PasswordHasher.from_parameters(CHEAPEST))
        ),
    )
    account_settings.cache_clear()
    listed = tmp_path / 'common_passwords.txt'
    listed.write_text('correct horse battery staple\n', encoding='utf-8')
    monkeypatch.setattr(passwords, 'COMMON_PASSWORDS_FILE', listed)
    passwords._read_common_passwords.cache_clear()
    hash_limiter._Slots.limiter = None
    state = World()
    install(state, monkeypatch)
    monkeypatch.setattr(client_ip._RESOLVED, 'addresses', frozenset())
    monkeypatch.setattr(client_ip, '_resolve', lambda _names: frozenset())
    yield state
    account_settings.cache_clear()


@pytest.fixture
def client(world: World) -> TestClient:
    """No ``with``: the lifespan (pools, workers) is not started, only the app's own dependencies.

    The app is the worker's one built copy, reset for this test (``tests/_full_app.py``); the client
    and its cookie jar are new. A test that adds a route or a middleware builds its own app.
    """
    return TestClient(full_app(), raise_server_exceptions=False)
