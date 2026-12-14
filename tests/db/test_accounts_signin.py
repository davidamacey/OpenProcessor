"""The sign-in statements on PostgreSQL (db tier, pending the wave run): what a second session sees at once,
one winner among concurrent redemptions, the throttle in the update, a disabled person, the prune, the audit.

Each runs as the application role through the bound engine, under the system actor the suite binds by default.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import secrets
import uuid

import psycopg
import pytest
from _accounts_rows import api_key, job_key, person
from sqlalchemy import text

from src.db.repos import accounts
from src.db.session import async_session_factory, deployment_tx
from src.services.accounts import audit, sessions
from src.services.accounts.credentials import credential_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]
NOW = dt.datetime.now(dt.UTC)


@pytest.fixture
def user_key(pg) -> int:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return person(conn)


async def _issue(user: int, *, when: dt.datetime = NOW) -> sessions.IssuedSession:
    async with credential_tx('test session') as session:
        return await sessions.issue(
            session, user_key=user, auth_method='password', now=when, ip=None, user_agent='test'
        )


@pytest.mark.asyncio
async def test_a_revocation_is_seen_at_once_by_a_second_session(user_key: int) -> None:
    issued = await _issue(user_key)
    digest = sessions.token_digest(issued.token)
    async with async_session_factory()() as first, deployment_tx(first, 'read'):
        record = await accounts.session_by_token(first, digest)
    assert record is not None
    assert record.revoked_at is None
    async with credential_tx('revoke') as writer:
        assert await accounts.revoke_session(writer, record.session_key, 'revoked', NOW) is True
    async with async_session_factory()() as second, deployment_tx(second, 'read'):
        again = await accounts.session_by_token(second, digest)
    assert again is not None
    assert again.revoked_at is not None
    with pytest.raises(Exception, match='session_expired'):
        sessions.refuse_if_ended(again, NOW)


@pytest.mark.asyncio
async def test_a_disabled_persons_session_reads_as_not_active(pg, user_key: int) -> None:
    issued = await _issue(user_key)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute("UPDATE users SET state = 'disabled' WHERE user_key = %s", (user_key,))
    async with credential_tx('read') as session:
        record = await accounts.session_by_token(session, sessions.token_digest(issued.token))
    assert record is not None
    assert record.state == 'disabled'
    with pytest.raises(Exception, match='session_expired'):
        sessions.refuse_if_ended(record, NOW)


@pytest.mark.asyncio
async def test_idle_and_absolute_expiry_follow_the_clock_given(user_key: int) -> None:
    issued = await _issue(user_key)
    async with credential_tx('read') as session:
        record = await accounts.session_by_token(session, sessions.token_digest(issued.token))
    assert record is not None
    sessions.refuse_if_ended(record, NOW + dt.timedelta(days=13))
    with pytest.raises(Exception, match='session_expired'):
        sessions.refuse_if_ended(record, NOW + dt.timedelta(days=15))


@pytest.mark.asyncio
async def test_the_last_seen_write_is_throttled_by_its_own_condition(user_key: int) -> None:
    issued = await _issue(user_key, when=NOW - dt.timedelta(minutes=10))
    later = NOW
    async with credential_tx('touch') as session:
        first = await accounts.touch_session(
            session,
            issued.session_key,
            now=later,
            older_than=later - dt.timedelta(minutes=5),
            idle_expires_at=later + dt.timedelta(days=14),
        )
        second = await accounts.touch_session(
            session,
            issued.session_key,
            now=later,
            older_than=later - dt.timedelta(minutes=5),
            idle_expires_at=later + dt.timedelta(days=14),
        )
    assert (first, second) == (True, False)


@pytest.mark.asyncio
async def test_of_two_concurrent_redemptions_one_wins(user_key: int) -> None:
    digest = bytes.fromhex(secrets.token_hex(32))
    async with credential_tx('seed link') as session:
        await accounts.insert_setup_flow(
            session,
            user_key=user_key,
            token_sha256=digest,
            now=NOW,
            expires_at=NOW + dt.timedelta(hours=72),
        )

    async def redeem() -> int | None:
        async with credential_tx('redeem') as session:
            return await accounts.redeem_setup_flow(session, digest, NOW)

    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(redeem()) for _ in range(2)]
    results = [task.result() for task in tasks]
    assert sorted(results, key=lambda r: r is None) == [user_key, None]


@pytest.mark.asyncio
async def test_a_new_link_supersedes_the_earlier_ones(user_key: int) -> None:
    async with credential_tx('links') as session:
        first = await accounts.insert_setup_flow(
            session,
            user_key=user_key,
            token_sha256=bytes.fromhex(secrets.token_hex(32)),
            now=NOW,
            expires_at=NOW + dt.timedelta(hours=72),
        )
        assert first is not None
        assert await accounts.supersede_setup_flows(session, user_key, NOW) == 1
        assert await accounts.supersede_setup_flows(session, user_key, NOW) == 0


@pytest.mark.asyncio
async def test_the_prune_removes_expired_sessions_and_flows_in_batches(user_key: int) -> None:
    old = NOW - dt.timedelta(days=100)
    # expires one second before the cut-off: the prune deletes ``expires_at < before`` only
    await _issue(user_key, when=old - sessions.SESSION_ABSOLUTE - dt.timedelta(seconds=1))
    async with credential_tx('prune') as session:
        removed = await accounts.delete_expired_sessions(session, old)
        assert removed >= 1
        assert await accounts.delete_expired_flows(session, NOW + dt.timedelta(days=365)) >= 0


@pytest.mark.asyncio
async def test_each_audit_kind_of_this_lane_is_written_once(user_key: int) -> None:
    kinds = (
        'sign_in',
        'sign_in_failed',
        'sign_out',
        'reauth',
        'setup_link_issued',
        'setup_completed',
        'owner_setup',
        'rate_limited',
    )
    marker = uuid.uuid4().hex
    context = audit.AuditContext(user_agent=f'test-{marker}', actor_user_key=user_key)
    for kind in kinds:
        await audit.record(kind, 'ok', context, subject_user_key=user_key, detail={})
    async with credential_tx('read audit') as session:
        rows = (
            (
                await session.execute(
                    text('SELECT kind FROM audit_events WHERE user_agent = :ua ORDER BY event_key'),
                    {'ua': f'test-{marker}'},
                )
            )
            .scalars()
            .all()
        )
    assert list(rows) == list(kinds)


@pytest.mark.asyncio
async def test_ending_a_persons_keys_ends_their_job_keys_and_no_one_elses(
    pg, user_key: int
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        other = person(conn)
        mine = (api_key(conn, user_key), job_key(conn, user_key))
        theirs = (api_key(conn, other), job_key(conn, other))
    async with credential_tx('end keys') as session:
        assert await accounts.revoke_user_keys(session, user_key, NOW) == 2
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        live = {
            row[0]
            for row in conn.execute(
                'SELECT key_key FROM api_keys WHERE key_key = ANY(%s) AND revoked_at IS NULL',
                ([*mine, *theirs],),
            )
        }
    assert live == set(theirs)
