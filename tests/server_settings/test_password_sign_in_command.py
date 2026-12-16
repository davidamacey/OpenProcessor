"""``./openprocessor user password-sign-in on|off``: the way back for an administrator who locked everyone out. It runs
through ``scripts.admin.users`` over the one save, with the database only (the row and the discovery fetch are
replaced here); the shell dispatch is ``tests/installer/test_cli_user.py``."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest

from scripts.admin import users as script
from src.db.repos import server_settings as repo
from src.services.server_settings import service, sign_in_guard


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROVIDER = {'oidc_issuer': 'https://idp.example.test', 'oidc_client_id': 'op-client'}


class Row:
    def __init__(self) -> None:
        self.stored: repo.Stored | None = None
        self.saved: list[tuple[dict[str, Any], int]] = []
        self.fetches = 0


@pytest.fixture
def row(monkeypatch: pytest.MonkeyPatch) -> Row:
    state = Row()

    @asynccontextmanager
    async def tx(_reason: str) -> AsyncIterator[None]:
        yield None

    async def read(_session: Any) -> repo.Stored | None:
        return state.stored

    async def discovery(_config: Any) -> None:
        state.fetches += 1

    async def save(changes: Any, *, expected_revision: int, context: Any) -> None:
        state.saved.append((dict(changes), expected_revision))

    async def without_engine(awaitable: Any, _name: str, **_: Any) -> Any:
        return await awaitable

    monkeypatch.setattr(sign_in_guard, 'credential_tx', tx)
    monkeypatch.setattr(sign_in_guard.repo, 'read', read)
    monkeypatch.setattr(sign_in_guard, 'verify_discovery', discovery)
    monkeypatch.setattr(service, 'save', save)
    monkeypatch.setattr(script, 'bind_script_actor', lambda _reason: None)
    monkeypatch.setattr(script, 'run_with_engine', without_engine)
    return state


def test_on_turns_it_on_for_an_install_whose_password_sign_in_was_switched_off(
    row: Row, capsys: pytest.CaptureFixture[str]
) -> None:
    row.stored = repo.Stored({'sign_in': {'password_sign_in': False}}, 9)
    assert script.main(['password-sign-in', 'on']) == 0
    assert row.saved == [({'sign_in': {'password_sign_in': True}}, 9)]
    assert capsys.readouterr().out.strip() == 'Password sign-in is now on.'


def test_off_without_a_provider_is_refused_and_nothing_is_saved(
    row: Row, capsys: pytest.CaptureFixture[str]
) -> None:
    assert script.main(['password-sign-in', 'off']) == script.EXIT_REFUSED
    assert row.saved == []
    assert 'nothing changed' in capsys.readouterr().err


def test_off_with_a_provider_that_answers_is_saved(row: Row) -> None:
    row.stored = repo.Stored({'sign_in': PROVIDER}, 2)
    assert script.main(['password-sign-in', 'off']) == 0
    assert row.saved == [({'sign_in': {'password_sign_in': False}}, 2)]
    assert row.fetches == 1


def test_a_value_other_than_on_or_off_is_a_usage_error(row: Row) -> None:
    with pytest.raises(SystemExit) as caught:
        script.main(['password-sign-in', 'maybe'])
    assert caught.value.code == 2
    assert row.saved == []
