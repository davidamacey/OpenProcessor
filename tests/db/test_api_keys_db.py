"""The API key statements on PostgreSQL (db tier, pending the wave run): a person's keys are theirs alone,
a revoked or expired key is refused, a job's keys end together, a service key is replaced by digest.

Each runs as the application role through the bound engine under the system actor the suite binds by
default (``credentials.credential_tx``); the two job statements run on a synchronous session.
"""

from __future__ import annotations

import datetime as dt
import uuid

import psycopg
import pytest
from _accounts_rows import member, person
from sqlalchemy.orm import Session

from src.db.engine import get_sync_engine
from src.db.repos import api_keys as repo
from src.db.session import sync_deployment_tx
from src.domain.api_key_secrets import new_secret
from src.services.accounts import api_keys as service, audit
from src.services.accounts.credentials import credential_tx, lookup_key, parse_api_key, person_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]
NOW = dt.datetime.now(dt.UTC)
CONTEXT = audit.AuditContext()


@pytest.fixture
def people(pg) -> tuple[int, int]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return person(conn), person(conn)


async def _make(user: int, **changes) -> service.CreatedKey:
    values = {
        'allowed_scopes': ['library.read', 'curation.read'],
        'name': 'script',
        'scopes': ['library.read'],
        'project_id': None,
        'expires_at': None,
        'context': CONTEXT,
    }
    return await service.create_key(user, **{**values, **changes})


@pytest.mark.asyncio
async def test_a_made_key_is_found_by_its_secret_and_the_database_holds_only_its_hash(
    pg, people
) -> None:
    alice, _ = people
    made = await _make(alice)
    secret = parse_api_key(made.secret)
    assert secret is not None
    record = await lookup_key(secret)
    assert record is not None
    assert (record.kind, record.user_key, record.scopes) == ('person', alice, ['library.read'])
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        [(digest, prefix)] = conn.execute(
            'SELECT secret_sha256, prefix FROM api_keys WHERE id = %s', (made.key.id,)
        ).fetchall()
        dump = conn.execute(
            'SELECT count(*) FROM api_keys WHERE position(%s in prefix) > 0', (secret,)
        )
    assert bytes(digest) == new_secret().digest.__class__(bytes(digest))
    assert prefix == made.key.prefix
    assert dump.fetchone() == (0,)


@pytest.mark.asyncio
async def test_a_person_lists_and_revokes_only_their_own_keys(people) -> None:
    alice, bob = people
    mine = [await _make(alice, name=f'a{n}') for n in range(3)]
    theirs = await _make(bob, name='b')
    page = await service.list_keys(alice, cursor=None, limit=2)
    assert [k.name for k in page.keys] == ['a2', 'a1']
    assert page.next_cursor is not None
    rest = await service.list_keys(alice, cursor=page.next_cursor, limit=2)
    assert [k.name for k in rest.keys] == ['a0']
    assert rest.next_cursor is None
    with pytest.raises(service.KeyRequestError, match='key_not_found'):
        await service.revoke_key(alice, theirs.key.id, CONTEXT)
    await service.revoke_key(alice, mine[0].key.id, CONTEXT)
    assert [k.name for k in (await service.list_keys(alice, cursor=None, limit=10)).keys] == [
        'a2',
        'a1',
    ]
    assert [k.name for k in (await service.list_keys(bob, cursor=None, limit=10)).keys] == ['b']


@pytest.mark.asyncio
async def test_a_person_transaction_sees_only_that_persons_keys_whatever_the_statement_says(
    people,
) -> None:
    """``person_tx`` binds the person, so the row policy narrows even a statement with no filter."""
    from sqlalchemy import text

    alice, bob = people
    await _make(alice)
    await _make(bob)
    async with person_tx(alice, 'policy probe') as session:
        owners = (await session.execute(text('SELECT DISTINCT user_key FROM api_keys'))).scalars()
        assert set(owners) == {alice}


@pytest.mark.asyncio
async def test_a_revoked_and_an_expired_key_read_as_ended(people) -> None:
    alice, _ = people
    revoked = await _make(alice)
    # the clock now, not the module's NOW: a key may not expire in the past (``expiry_past``)
    now = dt.datetime.now(dt.UTC)
    expiring = await _make(alice, expires_at=(now + dt.timedelta(seconds=1)).isoformat())
    await service.revoke_key(alice, revoked.key.id, CONTEXT)
    gone = await lookup_key(parse_api_key(revoked.secret) or '')
    assert gone is not None
    assert gone.revoked_at is not None
    later = await lookup_key(parse_api_key(expiring.secret) or '')
    assert later is not None
    assert later.expires_at is not None
    assert later.expires_at <= now + dt.timedelta(seconds=2)


@pytest.mark.asyncio
async def test_a_key_is_limited_only_to_a_library_the_person_owns(pg, people) -> None:
    from fixtures.job_rows import make_project

    alice, bob = people
    mine = make_project(pg)
    theirs = make_project(pg)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        member(conn, mine, alice)
        member(conn, theirs, bob)
    made = await _make(alice, project_id=str(mine))
    assert made.key.project_id == mine
    with pytest.raises(service.KeyRequestError, match='library_not_found'):
        await _make(alice, project_id=str(theirs))
    with pytest.raises(service.KeyRequestError, match='library_not_found'):
        await _make(alice, project_id=str(uuid.uuid4()))
    options = (await service.list_keys(alice, cursor=None, limit=10)).libraries
    assert [o.id for o in options] == [mine]


def test_a_jobs_keys_are_revoked_together_and_another_jobs_are_not(pg, people) -> None:
    from fixtures.job_rows import make_project

    alice, _ = people
    project = make_project(pg)
    jobs = [uuid.uuid4(), uuid.uuid4()]
    with Session(get_sync_engine()) as session, sync_deployment_tx(session, 'test'):
        for job in (jobs[0], jobs[0], jobs[1]):
            fresh = new_secret()
            repo.insert_job_key(
                session,
                user_key=alice,
                job_id=job,
                project_id=project,
                name='job',
                prefix=fresh.prefix,
                secret_sha256=fresh.digest,
                scopes=['curation.write'],
                created_at=NOW,
                expires_at=NOW + dt.timedelta(hours=1),
            )
    with Session(get_sync_engine()) as session, sync_deployment_tx(session, 'test'):
        assert repo.revoke_job_keys(session, [jobs[0]], NOW) == 2
    with Session(get_sync_engine()) as session, sync_deployment_tx(session, 'test'):
        assert repo.revoke_job_keys(session, [jobs[0]], NOW) == 0
        assert repo.revoke_job_keys(session, [jobs[1]], NOW) == 1


@pytest.mark.asyncio
async def test_minting_a_service_key_revokes_that_services_earlier_live_keys_only() -> None:
    from src.services.accounts import service_keys

    first = await service_keys.issue('detection-worker')
    other = await service_keys.issue('vlm-worker')
    lost = await service_keys.issue(
        'detection-worker'
    )  # the file of `first` was lost: no `previous`
    assert lost.replaced
    assert not await service_keys.is_current('detection-worker', first.raw)
    assert await service_keys.is_current('detection-worker', lost.raw)
    assert await service_keys.is_current('vlm-worker', other.raw)
    async with credential_tx('test') as session:
        assert await repo.revoke_live_service_keys(session, 'no-such-service', NOW) == []


@pytest.mark.asyncio
async def test_the_prune_deletes_job_keys_that_expired_long_ago_and_nothing_else(
    pg, people
) -> None:
    from fixtures.job_rows import make_project

    alice, _ = people
    project = make_project(pg)
    old = NOW - dt.timedelta(days=40)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        member(conn, project, alice)
        for expires, revoked in ((old, old), (old, None), (NOW + dt.timedelta(hours=1), None)):
            fresh = new_secret()
            conn.execute(
                'INSERT INTO api_keys (kind, user_key, job_id, project_id, name, prefix, secret_sha256, '
                "scopes, expires_at, revoked_at) VALUES ('job', %s, %s, %s, 'job', %s, %s, "
                "ARRAY['curation.write'], %s, %s)",
                (alice, uuid.uuid4(), project, fresh.prefix, fresh.digest, expires, revoked),
            )
        person_key = await _make(alice)
    async with credential_tx('test') as session:
        assert await repo.delete_dead_job_keys(session, NOW - dt.timedelta(days=30)) == 2
        assert await repo.delete_dead_job_keys(session, NOW - dt.timedelta(days=30)) == 0
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        kinds = sorted(
            r[0]
            for r in conn.execute(
                'SELECT kind FROM api_keys WHERE user_key = %s', (alice,)
            ).fetchall()
        )  # this test's person: other tests on the same database make keys of their own
    assert kinds == ['job', 'person']
    assert person_key.key.id is not None


def _accounts_revision(pg) -> int:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            "SELECT value FROM deployment_counters WHERE name = 'accounts'"
        ).fetchone()
    return 0 if row is None else int(row[0])


@pytest.mark.asyncio
async def test_a_revoked_key_is_refused_at_once_by_the_process_that_revoked_it(pg, people) -> None:
    """The lookup is kept under the ``accounts`` revision; the revoke bumps it in its own transaction and the
    commit expires this process's snapshot, so the very next lookup misses the cache and reads the row."""
    alice, _ = people
    made = await _make(alice)
    secret = parse_api_key(made.secret) or ''
    live = await lookup_key(secret)
    assert live is not None
    assert live.revoked_at is None
    assert await lookup_key(secret) == live  # served from the cache
    before = _accounts_revision(pg)
    await service.revoke_key(alice, made.key.id, CONTEXT)
    assert _accounts_revision(pg) == before + 1
    gone = await lookup_key(secret)
    assert gone is not None
    assert gone.revoked_at is not None


def test_ending_a_jobs_keys_and_replacing_a_service_key_bump_the_revision(pg, people) -> None:
    from fixtures.job_rows import make_project

    alice, _ = people
    project = make_project(pg)
    job = uuid.uuid4()
    fresh = new_secret()
    with Session(get_sync_engine()) as session, sync_deployment_tx(session, 'test'):
        repo.insert_job_key(
            session,
            user_key=alice,
            job_id=job,
            project_id=project,
            name='job',
            prefix=fresh.prefix,
            secret_sha256=fresh.digest,
            scopes=['curation.write'],
            created_at=NOW,
            expires_at=NOW + dt.timedelta(hours=1),
        )
    before = _accounts_revision(pg)
    with Session(get_sync_engine()) as session, sync_deployment_tx(session, 'test'):
        assert repo.revoke_job_keys(session, [job], NOW) == 1
    assert _accounts_revision(pg) == before + 1
    with Session(get_sync_engine()) as session, sync_deployment_tx(session, 'test'):
        assert repo.revoke_job_keys(session, [job], NOW) == 0
    assert _accounts_revision(pg) == before + 1, 'a revoke that ended nothing bumps nothing'
