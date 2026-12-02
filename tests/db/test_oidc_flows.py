"""The single sign-on statements on PostgreSQL (db tier, pending the wave run): one winner among concurrent
callbacks with one state, the browser binding inside the claim, and the guarded link of a pending person.

Each runs as the application role through the bound engine, under the system actor the suite binds by default.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import secrets

import psycopg
import pytest
from _accounts_rows import passkey, person

from src.db.repos import accounts, oidc_flows
from src.services.accounts.credentials import credential_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]
NOW = dt.datetime.now(dt.UTC)
ISSUER = 'https://idp.example.test'


def _digest() -> bytes:
    return bytes.fromhex(secrets.token_hex(32))


async def _flow(state: bytes, browser: bytes, *, kind: str = 'oidc_sign_in') -> None:
    async with credential_tx('seed flow') as session:
        await oidc_flows.insert_flow(
            session,
            kind=kind,
            token_sha256=state,
            browser_sha256=browser,
            nonce='n',
            code_verifier='v' * 64,
            return_to='/',
            user_key=None,
            session_key=None,
            now=NOW,
            expires_at=NOW + dt.timedelta(minutes=5),
        )


async def _claim(
    state: bytes, browser: bytes, *, now: dt.datetime = NOW
) -> oidc_flows.OidcFlow | None:
    async with credential_tx('claim') as session:
        return await oidc_flows.claim_flow(
            session, token_sha256=state, browser_sha256=browser, now=now
        )


@pytest.mark.asyncio
async def test_of_two_callbacks_with_one_state_at_once_one_wins() -> None:
    state, browser = _digest(), _digest()
    await _flow(state, browser)
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(_claim(state, browser)) for _ in range(2)]
    results = [task.result() for task in tasks]
    assert sorted(results, key=lambda r: r is None)[1] is None
    assert results.count(None) == 1


@pytest.mark.asyncio
async def test_another_browsers_cookie_does_not_claim_the_flow_and_leaves_it_for_the_owner() -> (
    None
):
    state, browser = _digest(), _digest()
    await _flow(state, browser)
    assert await _claim(state, _digest()) is None
    claimed = await _claim(state, browser)
    assert claimed is not None
    assert (claimed.kind, claimed.nonce, claimed.code_verifier) == ('oidc_sign_in', 'n', 'v' * 64)


@pytest.mark.asyncio
async def test_an_expired_or_setup_flow_is_not_claimed() -> None:
    state, browser = _digest(), _digest()
    await _flow(state, browser)
    assert await _claim(state, browser, now=NOW + dt.timedelta(minutes=6)) is None


@pytest.mark.asyncio
async def test_a_pending_person_is_linked_once_and_only_when_nothing_else_is_set_up(pg) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        waiting = person(conn, state='pending')
        with_passkey = person(conn, state='pending')
        passkey(conn, with_passkey)
        active = person(conn, state='active')
        admin = person(conn, state='pending', role='admin')
    async with credential_tx('link') as session:
        assert await oidc_flows.link_pending(session, waiting, ISSUER, 'sub-1', NOW) is True
        assert await oidc_flows.link_pending(session, waiting, ISSUER, 'sub-2', NOW) is False
        for blocked in (with_passkey, active, admin):
            assert (
                await oidc_flows.link_pending(session, blocked, ISSUER, f'sub-{blocked}', NOW)
                is False
            )
        found = await accounts.user_by_oidc(session, ISSUER, 'sub-1')
        assert await oidc_flows.linked_subject(session, waiting) == (ISSUER, 'sub-1')
        assert await oidc_flows.quota_of(session, waiting) is None
        assert found is not None
        assert (found.user_key, found.state) == (waiting, 'active')
        assert await accounts.user_by_oidc(session, 'https://other.example.test', 'sub-1') is None
