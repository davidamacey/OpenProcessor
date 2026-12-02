"""The quota on PostgreSQL (db tier, pending the wave run): usage is the stored originals of the owned projects, an
erase lowers it, a folder photo is not counted, and twenty keeps at once never pass the quota.

The keep transaction is written as the product writes it (``ingest_index.store_new_photos``): the person acts, and
the admission and the photo row share one transaction, so the row lock taken by ``quota.admit`` is released by
the commit that moves the counter, whoever acts. Each runs as the
application role through the bound engine.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING

import psycopg
import pytest
from _accounts_rows import person
from _research_seed import make_project
from sqlalchemy import text

from src.db.session import async_session_factory, bind_user_actor, project_tx, system_actor
from src.services.accounts import quota


if TYPE_CHECKING:
    from typing import Any

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]
MB = 1_000_000
STORE = 'store/projects/7/originals/ab/'
INSERT = text(
    'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, frame, '
    "decode_route, source) VALUES (:project, gen_random_uuid(), decode(repeat('01', 16), 'hex'), :key, "
    ":size, 640, 480, 1, 'gpu', 'test') RETURNING photo_key"
)


@pytest.fixture
def owned(pg) -> Any:
    """``(project, owner)``: a project owned by a person with a 200 MB quota."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'qt-{uuid.uuid4().hex[:8]}')
        owner = person(conn)
        conn.execute('UPDATE users SET quota_bytes = %s WHERE user_key = %s', (200 * MB, owner))
        conn.execute(
            "INSERT INTO project_members (project_id, user_key, role) VALUES (%s, %s, 'owner')",
            (project, owner),
        )
        return project, owner


async def _keep(
    project: uuid.UUID, owner: int, size: int, key: str | None = None, *, as_service: bool = False
) -> int | None:
    """One keep as the product writes it: the person acts (a service key acts as the system), and the admission
    and the photo row share one transaction; the photo key, or ``None`` when the quota has no room."""
    actor = system_actor('test service key') if as_service else bind_user_actor(owner)
    with actor:
        async with async_session_factory()() as session, project_tx(session, project):
            if not (await quota.admit(session, project, [size]))[0]:
                return None
            row = await session.execute(
                INSERT,
                {'project': project, 'key': key or f'{STORE}{uuid.uuid4().hex}', 'size': size},
            )
            return int(row.scalar_one())


@pytest.mark.asyncio
async def test_twenty_keeps_at_once_end_at_the_quota_and_never_past_it(owned: Any, pg) -> None:
    project, owner = owned
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(_keep(project, owner, 15 * MB)) for _ in range(20)]
    kept = [t.result() for t in tasks if t.result() is not None]
    assert len(kept) == 13  # 13 x 15 MB = 195 MB; a 14th would be 210 MB
    found = await quota.usage(owner)
    assert (found.used_bytes, found.bytes_left) == (195 * MB, 5 * MB)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT coalesce(sum(size_bytes), 0) FROM photos WHERE project_id = %s', (project,)
        ).fetchone()
    assert row == (found.used_bytes,)  # the counter is the truth only if it agrees with the rows


@pytest.mark.asyncio
async def test_keeps_into_two_projects_of_one_owner_share_one_quota(owned: Any, pg) -> None:
    project, owner = owned
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        second = make_project(conn, f'qt2-{uuid.uuid4().hex[:8]}')
        conn.execute(
            "INSERT INTO project_members (project_id, user_key, role) VALUES (%s, %s, 'owner')",
            (second, owner),
        )
    async with asyncio.TaskGroup() as group:
        tasks = [
            group.create_task(_keep(project if n % 2 else second, owner, 15 * MB))
            for n in range(20)
        ]
    assert len([t for t in tasks if t.result() is not None]) == 13
    assert (await quota.usage(owner)).used_bytes == 195 * MB


@pytest.mark.asyncio
async def test_a_service_key_and_the_person_uploading_at_once_share_one_quota(owned: Any) -> None:
    """The system actor sees no ``users`` row inside a project transaction; it is held to the quota all the same."""
    project, owner = owned
    async with asyncio.TaskGroup() as group:
        tasks = [
            group.create_task(_keep(project, owner, 15 * MB, as_service=bool(n % 2)))
            for n in range(20)
        ]
    assert len([t for t in tasks if t.result() is not None]) == 13
    assert (await quota.usage(owner)).used_bytes == 195 * MB


@pytest.mark.asyncio
async def test_a_service_key_is_refused_past_the_quota_and_free_for_an_account_without_one(
    owned: Any, pg
) -> None:
    project, owner = owned
    assert await _keep(project, owner, 200 * MB, as_service=True) is not None
    assert await _keep(project, owner, 1, as_service=True) is None
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('UPDATE users SET quota_bytes = NULL WHERE user_key = %s', (owner,))
    assert await _keep(project, owner, 900 * MB, as_service=True) is not None


@pytest.mark.asyncio
async def test_a_keep_exactly_at_the_quota_passes_and_one_byte_over_is_refused(owned: Any) -> None:
    project, owner = owned
    assert await _keep(project, owner, 200 * MB) is not None
    assert await _keep(project, owner, 1) is None


@pytest.mark.asyncio
async def test_an_erase_lowers_the_usage_by_the_size_of_the_photo(owned: Any, pg) -> None:
    project, owner = owned
    first = await _keep(project, owner, 30 * MB)
    await _keep(project, owner, 20 * MB)
    assert (await quota.usage(owner)).used_bytes == 50 * MB
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM photos WHERE photo_key = %s', (first,))
    assert (await quota.usage(owner)).used_bytes == 20 * MB


@pytest.mark.asyncio
async def test_a_folder_ingest_leaves_the_usage_unchanged(owned: Any) -> None:
    project, owner = owned
    await _keep(project, owner, 10 * MB)
    async with async_session_factory()() as session, project_tx(session, project):
        await session.execute(
            INSERT, {'project': project, 'key': 'source/family/a.jpg', 'size': 900 * MB}
        )
    assert (await quota.usage(owner)).used_bytes == 10 * MB


@pytest.mark.asyncio
async def test_a_person_with_no_limit_keeps_without_a_check_and_a_lowered_quota_leaves_nothing_left(
    owned: Any, pg
) -> None:
    project, owner = owned
    await _keep(project, owner, 100 * MB)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('UPDATE users SET quota_bytes = %s WHERE user_key = %s', (50 * MB, owner))
    assert (await quota.usage(owner)).bytes_left == 0
    assert await _keep(project, owner, 1) is None
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('UPDATE users SET quota_bytes = NULL WHERE user_key = %s', (owner,))
    assert (await quota.usage(owner)).bytes_left is None
    assert await _keep(project, owner, 900 * MB) is not None
    assert await quota.project_bytes_left(project) is None
