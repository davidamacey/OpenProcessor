"""The pairing of a phone on the signed-in computer on a real PostgreSQL (pending the wave run; lane c-pwsignin).

The computer makes the code, the phone previews and claims it, the computer approves or turns the named phone away,
and the phone polls for its key with RFC 8628 section 3.5 answers. Every other way in is the one 401 and makes no key.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import secrets
from typing import Any

import psycopg
import pytest
from _accounts_rows import person
from fixtures.job_rows import make_project, sql
from limits.aio.storage import MemoryStorage
from limits.aio.strategies import MovingWindowRateLimiter

from src.core.exceptions import RequestRejectedError
from src.services.accounts import audit, device_connect, device_pairing, rate_limits


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

TIMEOUT_S = 60
CONTEXT = audit.AuditContext(ip='203.0.113.10')


def _run(coro: Any) -> Any:
    return asyncio.run(asyncio.wait_for(coro, TIMEOUT_S))


def _pkce() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(32)
    digest = hashlib.sha256(verifier.encode()).digest()
    return verifier, base64.urlsafe_b64encode(digest).rstrip(b'=').decode()


def _code_of(exc: pytest.ExceptionInfo[RequestRejectedError]) -> str:
    return str(exc.value.detail['error'])


@pytest.fixture(autouse=True)
def _in_memory_limiter(monkeypatch: pytest.MonkeyPatch) -> None:
    shared = MemoryStorage()
    monkeypatch.setattr(rate_limits, '_limiter', lambda: MovingWindowRateLimiter(shared))


class _World:
    def __init__(self, pg: Any) -> None:
        self.pg = pg
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            self.anna = person(conn)
            self.ben = person(conn)
        self.slug = f'dp{secrets.token_hex(4)}'
        project = make_project(pg, self.slug)
        sql(
            pg,
            "INSERT INTO project_members (project_id, user_key, role) VALUES (%s, %s, 'owner')",
            project,
            self.anna,
        )

    def keys_of(self, user: int) -> int:
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            row = conn.execute(
                'SELECT count(*) FROM api_keys WHERE user_key = %s', (user,)
            ).fetchone()
        assert row is not None
        return int(row[0])

    def audit_kinds(self, user: int) -> list[str]:
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            rows = conn.execute(
                'SELECT kind FROM audit_events WHERE subject_user_key = %s ORDER BY at',
                (user,),
            ).fetchall()
        return [r[0] for r in rows]

    def claimed(self) -> tuple[device_pairing.Started, str]:
        started = _run(device_pairing.start(self.anna, self.slug, CONTEXT))
        verifier, challenge = _pkce()
        _run(
            device_pairing.claim(
                started.code,
                device_name="Anna's iPhone",
                platform='ios',
                challenge=challenge,
                context=CONTEXT,
            )
        )
        return started, verifier


@pytest.fixture
def world(pg: Any) -> _World:
    return _World(pg)


def test_the_phone_sees_the_account_and_library_before_it_asks(world: _World) -> None:
    started = _run(device_pairing.start(world.anna, world.slug, CONTEXT))
    seen = _run(device_pairing.preview(started.code, CONTEXT))
    assert seen.slug == world.slug
    assert seen.account


def test_approve_on_the_computer_then_the_phone_collects_one_key(world: _World) -> None:
    started, verifier = world.claimed()
    view = _run(device_pairing.status(world.anna, started.pairing_id))
    assert (view.state, view.device_name) == ('waiting', "Anna's iPhone")
    with pytest.raises(RequestRejectedError) as pending:
        _run(device_pairing.poll(started.code, verifier, CONTEXT))
    assert _code_of(pending) == 'authorization_pending'
    with pytest.raises(RequestRejectedError) as hasty:
        _run(device_pairing.poll(started.code, verifier, CONTEXT))
    assert _code_of(hasty) == 'slow_down'
    _run(device_pairing.decide(world.anna, started.pairing_id, approve=True, context=CONTEXT))
    made = _run(device_pairing.poll(started.code, verifier, CONTEXT))
    assert set(made.key.scopes) == set(device_connect.DEVICE_KEY_SCOPES)
    assert world.keys_of(world.anna) == 1
    assert _run(device_pairing.status(world.anna, started.pairing_id)).state == 'connected'
    kinds = world.audit_kinds(world.anna)
    assert 'device_pairing_approved' in kinds
    assert 'device_connected' in kinds
    with pytest.raises(RequestRejectedError) as again:
        _run(device_pairing.poll(started.code, verifier, CONTEXT))
    assert _code_of(again) == 'device_code_invalid'
    assert world.keys_of(world.anna) == 1


def test_a_turned_away_phone_gets_access_denied_and_no_key(world: _World) -> None:
    started, verifier = world.claimed()
    _run(device_pairing.decide(world.anna, started.pairing_id, approve=False, context=CONTEXT))
    with pytest.raises(RequestRejectedError) as denied:
        _run(device_pairing.poll(started.code, verifier, CONTEXT))
    assert _code_of(denied) == 'access_denied'
    assert world.keys_of(world.anna) == 0
    assert 'device_pairing_denied' in world.audit_kinds(world.anna)


def test_a_second_claim_a_wrong_verifier_and_another_persons_verdict_are_refused(
    world: _World,
) -> None:
    started, _ = world.claimed()
    _, other_challenge = _pkce()
    with pytest.raises(RequestRejectedError) as second:
        _run(
            device_pairing.claim(
                started.code,
                device_name='Someone else',
                platform='android',
                challenge=other_challenge,
                context=CONTEXT,
            )
        )
    assert _code_of(second) == 'device_code_invalid'
    with pytest.raises(RequestRejectedError) as foreign:
        _run(device_pairing.decide(world.ben, started.pairing_id, approve=True, context=CONTEXT))
    assert _code_of(foreign) == 'pairing_not_found'
    _run(device_pairing.decide(world.anna, started.pairing_id, approve=True, context=CONTEXT))
    with pytest.raises(RequestRejectedError) as wrong:
        _run(device_pairing.poll(started.code, _pkce()[0], CONTEXT))
    assert _code_of(wrong) == 'device_code_invalid'
    assert world.keys_of(world.anna) == 0
    assert world.keys_of(world.ben) == 0


def test_an_unclaimed_pairing_cannot_be_approved_and_an_expired_one_ends_the_wait(
    world: _World,
) -> None:
    open_one = _run(device_pairing.start(world.anna, world.slug, CONTEXT))
    with pytest.raises(RequestRejectedError) as early:
        _run(device_pairing.decide(world.anna, open_one.pairing_id, approve=True, context=CONTEXT))
    assert _code_of(early) == 'pairing_not_waiting'
    started, verifier = world.claimed()
    sql(
        world.pg,
        "UPDATE phone_connect_codes SET expires_at = now() - interval '1 second' WHERE pairing_id = %s",
        started.pairing_id,
    )
    with pytest.raises(RequestRejectedError) as late:
        _run(device_pairing.poll(started.code, verifier, CONTEXT))
    assert _code_of(late) == 'expired_token'
    assert _run(device_pairing.status(world.anna, started.pairing_id)).state == 'expired'


def test_the_browser_token_route_refuses_a_pairing_code_even_with_its_verifier(
    world: _World,
) -> None:
    started, verifier = world.claimed()
    _run(device_pairing.decide(world.anna, started.pairing_id, approve=True, context=CONTEXT))
    with pytest.raises(RequestRejectedError) as refused:
        _run(device_connect.redeem_code(started.code, verifier, CONTEXT))
    assert _code_of(refused) == 'device_code_invalid'
    assert world.keys_of(world.anna) == 0


def test_a_pairing_for_a_library_the_person_does_not_own_is_refused(world: _World) -> None:
    with pytest.raises(device_connect.LibraryNotOwnedError):
        _run(device_pairing.start(world.ben, world.slug, CONTEXT))


def test_the_checks_refuse_a_verdict_without_a_claim_and_a_pairing_with_a_state(
    world: _World,
) -> None:
    started = _run(device_pairing.start(world.anna, world.slug, CONTEXT))
    for statement in (
        'UPDATE phone_connect_codes SET approved_at = now() WHERE pairing_id = %s',
        "UPDATE phone_connect_codes SET state = 's' WHERE pairing_id = %s",
        'UPDATE phone_connect_codes SET claimed_at = now() WHERE pairing_id = %s',
    ):
        with pytest.raises(psycopg.errors.CheckViolation):
            sql(world.pg, statement, started.pairing_id)
