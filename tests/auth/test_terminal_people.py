"""``./openprocessor user list | disable | enable | sessions-revoke``: the server's terminal manages people.

The entry (``scripts.admin.users``) runs over the in-memory world with the admin repositories faked: each command
goes through ``src.services.accounts.admin`` (the product's own service, so the audit row and the owner
protection are the product's), and an unknown email exits 1 with a served sentence.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

import pytest
from _admin_fakes import AdminWorld, install_admin
from _world import NOW, World

from scripts.admin import users as script


if TYPE_CHECKING:
    from src.domain.account_records import UserRecord


@pytest.fixture
def extra(monkeypatch: pytest.MonkeyPatch) -> AdminWorld:
    monkeypatch.setattr(script, 'bind_script_actor', lambda _reason: None)

    async def without_engine(awaitable: Any, _name: str, **_: Any) -> Any:
        return await awaitable

    monkeypatch.setattr(script, 'run_with_engine', without_engine)
    return install_admin(World(), monkeypatch)


def _live_session(extra: AdminWorld, user: UserRecord) -> None:
    sessions = extra.base.sessions
    key = len(sessions) + 1
    sessions[key] = {
        'session_key': key,
        'id': uuid.uuid4(),
        'user_key': user.user_key,
        'token_sha256': bytes([key]) * 32,
        'auth_method': 'password',
        'created_at': NOW,
        'last_seen_at': NOW,
        'idle_expires_at': NOW + dt.timedelta(hours=1),
        'expires_at': NOW + dt.timedelta(days=1),
        'reauth_at': NOW,
        'elevated_at': None,
        'elevated_until': None,
        'revoked_at': None,
        'ip': None,
        'user_agent': '',
    }


def test_list_shows_each_person_with_role_and_state(
    extra: AdminWorld, capsys: pytest.CaptureFixture[str]
) -> None:
    extra.base.add_user(is_owner=True, email='owner@example.test', role='admin')
    extra.base.add_user(email='ben@example.test', state='disabled')
    assert script.main(['list']) == 0
    lines = capsys.readouterr().out.splitlines()
    assert any('owner@example.test' in ln and 'admin' in ln and 'active' in ln for ln in lines)
    assert any('ben@example.test' in ln and 'disabled' in ln for ln in lines)


def test_list_on_an_empty_server_says_so(
    extra: AdminWorld, capsys: pytest.CaptureFixture[str]
) -> None:
    assert script.main(['list']) == 0
    assert 'no people' in capsys.readouterr().out


def test_disable_ends_sessions_and_audits(
    extra: AdminWorld, capsys: pytest.CaptureFixture[str]
) -> None:
    ben = extra.base.add_user(email='ben@example.test')
    _live_session(extra, ben)
    assert script.main(['disable', 'BEN@example.test']) == 0
    assert extra.base.users[ben.user_key].state == 'disabled'
    assert extra.base.kinds()[-1] == 'user_disabled'
    assert extra.base.audit[-1]['actor_user_key'] is None
    assert all(s['revoked_at'] is not None for s in extra.base.sessions.values())
    assert 'disabled' in capsys.readouterr().out


def test_enable_brings_a_disabled_person_back(extra: AdminWorld) -> None:
    ben = extra.base.add_user(email='ben@example.test', state='disabled')
    assert script.main(['enable', 'ben@example.test']) == 0
    assert extra.base.users[ben.user_key].state == 'active'
    assert extra.base.kinds()[-1] == 'user_enabled'


def test_sessions_revoke_ends_the_sessions_and_reports_how_many(
    extra: AdminWorld, capsys: pytest.CaptureFixture[str]
) -> None:
    ben = extra.base.add_user(email='ben@example.test')
    _live_session(extra, ben)
    _live_session(extra, ben)
    assert script.main(['sessions-revoke', 'ben@example.test']) == 0
    assert 'ended 2 sessions' in capsys.readouterr().out
    assert extra.base.kinds()[-1] == 'session_revoked'
    assert extra.base.users[ben.user_key].state == 'active'


@pytest.mark.parametrize('command', ['disable', 'enable', 'sessions-revoke'])
def test_an_unknown_email_exits_1_with_the_sentence(
    extra: AdminWorld, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    extra.base.add_user(email='ben@example.test')
    assert script.main([command, 'nobody@example.test']) == 1
    assert 'no account with the email nobody@example.test' in capsys.readouterr().err
    assert extra.base.audit == []


def test_a_part_of_an_email_is_not_a_match(extra: AdminWorld) -> None:
    extra.base.add_user(email='ben@example.test')
    assert script.main(['disable', 'ben']) == 1


@pytest.mark.parametrize('command', ['disable', 'sessions-revoke'])
def test_the_owner_cannot_be_changed_here(
    extra: AdminWorld, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    owner = extra.base.add_user(is_owner=True, email='owner@example.test', role='admin')
    assert script.main([command, 'owner@example.test']) == 1
    assert 'The server owner cannot be changed this way.' in capsys.readouterr().err
    assert extra.base.users[owner.user_key].state == 'active'
