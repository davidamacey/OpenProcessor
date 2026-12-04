"""The device connect on a real PostgreSQL (pending the wave run): a phone gets one key through the code and
the verifier, and every other way in is the same 401 and makes no key (chapter 16, lane L-DC)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import secrets
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from _accounts_rows import person
from fixtures.job_rows import make_project, sql
from limits.aio.storage import MemoryStorage
from limits.aio.strategies import MovingWindowRateLimiter

from src.core.exceptions import RequestRejectedError
from src.services.accounts import api_keys, audit, credentials, device_connect, rate_limits
from src.services.accounts.api_keys import KeyRequestError
from src.utils.task_group import run_settled


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

TIMEOUT_S = 60
CONTEXT = audit.AuditContext(ip='203.0.113.9')


def _run(coro: Any) -> Any:
    return asyncio.run(asyncio.wait_for(coro, TIMEOUT_S))


def _pkce() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(32)
    digest = hashlib.sha256(verifier.encode()).digest()
    return verifier, base64.urlsafe_b64encode(digest).rstrip(b'=').decode()


@pytest.fixture(autouse=True)
def _in_memory_limiter(monkeypatch: pytest.MonkeyPatch) -> None:
    shared = MemoryStorage()
    monkeypatch.setattr(rate_limits, '_limiter', lambda: MovingWindowRateLimiter(shared))


class _World:
    def __init__(self, pg: Any) -> None:
        self.pg = pg
        self.anna, self.ben = (self._person() for _ in range(2))
        self.library = self._library(self.anna)
        self.bens_library = self._library(self.ben)

    def _person(self, state: str = 'active') -> int:
        import psycopg

        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            return person(conn, state=state)

    def _library(self, owner: int) -> str:
        slug = f'dc{secrets.token_hex(4)}'
        project = make_project(self.pg, slug)
        sql(
            self.pg,
            "INSERT INTO project_members (project_id, user_key, role) VALUES (%s, %s, 'owner')",
            project,
            owner,
        )
        return slug

    def ask(self, user: int, slug: str, challenge: str, state: str = 'k3j9x') -> str:
        """The code in the redirect the page would open."""
        redirect = _run(
            device_connect.issue_code(
                user,
                project_slug=slug,
                device_name="Anna's iPhone",
                platform='ios',
                challenge=challenge,
                state=state,
                context=CONTEXT,
            )
        )
        query = parse_qs(urlsplit(redirect).query)
        assert query['state'] == [state]
        return query['code'][0]

    def keys_of(self, user: int) -> int:
        return sql(self.pg, 'SELECT count(*) FROM api_keys WHERE user_key = %s', user)[0][0]


@pytest.fixture
def world(pg: Any) -> _World:
    return _World(pg)


def _refused(code: str, verifier: str) -> RequestRejectedError:
    with pytest.raises(RequestRejectedError) as caught:
        _run(device_connect.redeem_code(code, verifier, CONTEXT))
    assert caught.value.status_code == 401
    assert caught.value.detail['error'] == 'device_code_invalid'
    return caught.value


def test_the_right_verifier_makes_one_key_with_exactly_the_four_scopes(world: _World) -> None:
    verifier, challenge = _pkce()
    code = world.ask(world.anna, world.library, challenge)
    made = _run(device_connect.redeem_code(code, verifier, CONTEXT))
    assert made.key.name == "Cropwright on Anna's iPhone"
    assert sorted(made.key.scopes) == sorted(device_connect.DEVICE_KEY_SCOPES)
    assert (made.key.project_id, made.key.expires_at) == (None, None)
    assert world.keys_of(world.anna) == 1

    record = _run(credentials.lookup_key(credentials.parse_api_key(made.secret) or ''))
    assert record is not None
    assert (record.user_key, record.revoked_at) == (world.anna, None)

    page = _run(api_keys.list_keys(world.anna, cursor=None, limit=50))
    assert [k.id for k in page.keys] == [made.key.id]

    _run(api_keys.revoke_key(world.anna, made.key.id, CONTEXT))
    revoked = _run(credentials.lookup_key(credentials.parse_api_key(made.secret) or ''))
    assert revoked is None or revoked.revoked_at is not None


def test_a_wrong_verifier_a_used_code_an_expired_code_and_an_unknown_code_are_one_401(
    world: _World,
) -> None:
    verifier, challenge = _pkce()
    code = world.ask(world.anna, world.library, challenge)
    wrong = _refused(code, secrets.token_urlsafe(32))
    assert world.keys_of(world.anna) == 0

    _run(device_connect.redeem_code(code, verifier, CONTEXT))
    used = _refused(code, verifier)
    assert world.keys_of(world.anna) == 1

    old = world.ask(world.anna, world.library, challenge)
    digest = device_connect.code_digest(old)
    sql(
        world.pg,
        "UPDATE phone_connect_codes SET expires_at = now() - interval '1 second' WHERE code_sha256 = %s",
        digest,
    )
    expired = _refused(old, verifier)
    unknown = _refused(device_connect.new_code(), verifier)
    assert world.keys_of(world.anna) == 1
    assert wrong.detail == used.detail == expired.detail == unknown.detail


def test_a_code_of_another_person_cannot_be_used_with_this_persons_verifier(world: _World) -> None:
    anna_verifier, anna_challenge = _pkce()
    _ben_verifier, ben_challenge = _pkce()
    bens_code = world.ask(world.ben, world.bens_library, ben_challenge)
    _refused(bens_code, anna_verifier)
    assert (world.keys_of(world.anna), world.keys_of(world.ben)) == (0, 0)
    annas_code = world.ask(world.anna, world.library, anna_challenge)
    made = _run(device_connect.redeem_code(annas_code, anna_verifier, CONTEXT))
    assert (world.keys_of(world.anna), world.keys_of(world.ben)) == (1, 0)
    assert made.key.name.startswith('Cropwright on ')


def test_a_person_who_does_not_own_the_library_gets_no_code(world: _World) -> None:
    _verifier, challenge = _pkce()
    with pytest.raises(device_connect.LibraryNotOwnedError):
        world.ask(world.anna, world.bens_library, challenge)
    with pytest.raises(device_connect.LibraryNotOwnedError):
        world.ask(world.anna, 'no-such-library', challenge)
    assert (
        sql(world.pg, 'SELECT count(*) FROM phone_connect_codes WHERE user_key = %s', world.anna)[
            0
        ][0]
        == 0
    )


def test_a_person_who_was_disabled_after_the_code_was_made_gets_no_key(world: _World) -> None:
    verifier, challenge = _pkce()
    code = world.ask(world.anna, world.library, challenge)
    sql(world.pg, "UPDATE users SET state = 'disabled' WHERE user_key = %s", world.anna)
    _refused(code, verifier)
    assert world.keys_of(world.anna) == 0


def test_two_calls_with_one_code_make_one_key(world: _World) -> None:
    verifier, challenge = _pkce()
    code = world.ask(world.anna, world.library, challenge)

    async def both() -> list[Any]:
        return await run_settled(
            [
                device_connect.redeem_code(code, verifier, CONTEXT),
                device_connect.redeem_code(code, verifier, CONTEXT),
            ]
        )

    results = _run(both())
    assert sum(not isinstance(r, Exception) for r in results) == 1
    assert world.keys_of(world.anna) == 1


def test_a_key_the_person_cannot_hold_more_of_is_the_same_401(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    verifier, challenge = _pkce()
    code = world.ask(world.anna, world.library, challenge)

    async def full(*_a: Any, **_k: Any) -> Any:
        raise KeyRequestError('too_many_keys')

    monkeypatch.setattr(api_keys, 'create_key', full)
    _refused(code, verifier)


def test_no_code_verifier_or_secret_reaches_a_log_line_or_an_audit_row(
    world: _World, caplog: pytest.LogCaptureFixture
) -> None:
    verifier, challenge = _pkce()
    caplog.set_level(logging.DEBUG)
    code = world.ask(world.anna, world.library, challenge)
    _refused(code, secrets.token_urlsafe(32))
    made = _run(device_connect.redeem_code(code, verifier, CONTEXT))
    secret_part = made.secret.rsplit('_', 1)[1]
    logged = '\n'.join(r.getMessage() for r in caplog.records)
    rows = sql(
        world.pg,
        'SELECT kind, detail::text FROM audit_events WHERE subject_user_key = %s OR actor_user_key = %s',
        world.anna,
        world.anna,
    )
    stored = json.dumps(rows, default=str)
    for hidden in (code, verifier, made.secret, secret_part):
        assert hidden not in logged
        assert hidden not in stored
    assert any(kind == 'api_key_created' for kind, _detail in rows)
    connected = [detail for kind, detail in rows if kind == 'device_connected']
    assert len(connected) == 1
    assert json.loads(connected[0]).keys() == {'device', 'key_id'}
    assert str(made.key.id) in connected[0]
