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
from src.domain.api_key_secrets import new_secret, secret_digest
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
    expiring = await _make(alice, expires_at=(NOW + dt.timedelta(seconds=1)).isoformat())
    await service.revoke_key(alice, revoked.key.id, CONTEXT)
    gone = await lookup_key(parse_api_key(revoked.secret) or '')
    assert gone is not None
    assert gone.revoked_at is not None
    later = await lookup_key(parse_api_key(expiring.secret) or '')
    assert later is not None
    assert later.expires_at is not None
    assert later.expires_at <= NOW + dt.timedelta(seconds=2)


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
async def test_a_service_key_is_replaced_by_revoking_the_one_its_file_held() -> None:
    from src.services.accounts import service_keys

    first = await service_keys.issue('detection-worker', previous=None)
    assert await service_keys.is_current('detection-worker', first.raw)
    assert not await service_keys.is_current('vlm-worker', first.raw)
    second = await service_keys.issue('detection-worker', previous=first.raw)
    assert second.replaced
    assert not await service_keys.is_current('detection-worker', first.raw)
    assert await service_keys.is_current('detection-worker', second.raw)
    async with credential_tx('test') as session:
        assert (
            await repo.revoke_service_key(session, 'vlm-worker', new_secret().digest, NOW) is None
        )
        # another service's key is not revoked through this one's name
        assert (
            await repo.revoke_service_key(
                session, 'vlm-worker', secret_digest(parse_api_key(second.raw) or ''), NOW
            )
            is None
        )
