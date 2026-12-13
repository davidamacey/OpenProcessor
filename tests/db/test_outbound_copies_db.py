"""The burned-copy table against PostgreSQL (pending the wave run): one row per key, the state changes that only one
caller wins, ``used_at`` moved at most once an hour, the keyset pages of the sweep and the checks that keep a failed
row's reason and a video row's ledger stamp. Synthetic rows."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _storage_seed import photo

from src.db.repos import outbound_copies as copies
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

KEY: dict[str, Any] = {
    'part': 'pictures',
    'privacy_revision': 1,
    'styles': 'face=blur;plate=show',
    'box_digest': 'a' * 64,
    'recipe': 1,
}


@pytest.fixture
def photo_key(pg_env: Any, world: uuid.UUID) -> int:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        return photo(conn, world, f'outbound-{uuid.uuid4().hex[:8]}')


def _made(project: uuid.UUID, photo_key: int, revision: int) -> copies.CopyRow:
    row, _ = run(
        project,
        lambda s: copies.get_or_create(
            s, project, photo_key=photo_key, **{**KEY, 'privacy_revision': revision}
        ),
    )
    return row


def run[T](project: uuid.UUID, body: Callable[[AsyncSession], Awaitable[T]]) -> T:
    async def go() -> T:
        async with async_session_factory()() as session, project_tx(session, project):
            return await body(session)

    return asyncio.run(go())


def backdate(pg_env: Any, copy_key: int, delta: dt.timedelta) -> None:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE outbound_copies SET used_at = now() - %s WHERE copy_key = %s', (delta, copy_key)
        )


def test_two_callers_of_one_key_get_one_row(world: uuid.UUID, photo_key: int) -> None:
    first, made = run(world, lambda s: copies.get_or_create(s, world, photo_key=photo_key, **KEY))
    second, again = run(world, lambda s: copies.get_or_create(s, world, photo_key=photo_key, **KEY))
    assert (made, again) == (True, False)
    assert first.copy_key == second.copy_key
    assert first.state == 'pending'
    other, other_made = run(
        world,
        lambda s: copies.get_or_create(
            s, world, photo_key=photo_key, **{**KEY, 'privacy_revision': 2}
        ),
    )
    assert other_made
    assert other.copy_key != first.copy_key


def test_ready_and_failed_end_only_a_pending_copy(world: uuid.UUID, photo_key: int) -> None:
    row, _ = run(world, lambda s: copies.get_or_create(s, world, photo_key=photo_key, **KEY))
    assert run(
        world, lambda s: copies.mark_ready(s, world, row.copy_key, method='picture', size=10)
    )
    assert not run(world, lambda s: copies.mark_failed(s, world, row.copy_key, 'render_failed'))
    (stored,) = run(world, lambda s: copies.read_copies(s, world, [row.copy_key]))
    assert (stored.state, stored.method, stored.bytes) == ('ready', 'picture', 10)


def test_a_failed_copy_is_restarted_by_one_caller_and_only_after_the_wait(
    pg_env: Any, world: uuid.UUID, photo_key: int
) -> None:
    row, _ = run(world, lambda s: copies.get_or_create(s, world, photo_key=photo_key, **KEY))
    run(world, lambda s: copies.mark_failed(s, world, row.copy_key, 'render_failed'))
    assert run(world, lambda s: copies.restart(s, world, row.copy_key, after_s=3600)) is None
    backdate(pg_env, row.copy_key, dt.timedelta(hours=2))
    assert run(world, lambda s: copies.restart(s, world, row.copy_key, after_s=3600)) is not None
    assert run(world, lambda s: copies.restart(s, world, row.copy_key, after_s=3600)) is None
    (stored,) = run(world, lambda s: copies.read_copies(s, world, [row.copy_key]))
    assert (stored.state, stored.reason) == ('pending', None)


def test_used_at_moves_at_most_once_an_hour_and_only_while_ready(
    pg_env: Any, world: uuid.UUID, photo_key: int
) -> None:
    row, _ = run(world, lambda s: copies.get_or_create(s, world, photo_key=photo_key, **KEY))
    backdate(pg_env, row.copy_key, dt.timedelta(hours=3))
    run(world, lambda s: copies.touch_used(s, world, row.copy_key))
    (pending,) = run(world, lambda s: copies.read_copies(s, world, [row.copy_key]))
    assert pending.used_at < dt.datetime.now(dt.UTC) - dt.timedelta(hours=2)
    run(world, lambda s: copies.mark_ready(s, world, row.copy_key, method='picture', size=1))
    backdate(pg_env, row.copy_key, dt.timedelta(hours=3))
    run(world, lambda s: copies.touch_used(s, world, row.copy_key))
    (touched,) = run(world, lambda s: copies.read_copies(s, world, [row.copy_key]))
    assert touched.used_at > dt.datetime.now(dt.UTC) - dt.timedelta(minutes=5)
    run(world, lambda s: copies.touch_used(s, world, row.copy_key))
    (again,) = run(world, lambda s: copies.read_copies(s, world, [row.copy_key]))
    assert again.used_at == touched.used_at


def test_the_sweep_pages_walk_by_revision_and_by_use(
    pg_env: Any, world: uuid.UUID, photo_key: int
) -> None:
    rows = [_made(world, photo_key, revision) for revision in (1, 2, 3)]
    older = run(world, lambda s: copies.older_revision_page(s, world, 3))
    assert [r.copy_key for r in older if r.copy_key in {x.copy_key for x in rows}] == [
        rows[0].copy_key,
        rows[1].copy_key,
    ]
    assert all(r.image_id and len(r.image_id) == 32 for r in older)
    after = run(
        world,
        lambda s: copies.older_revision_page(
            s, world, 3, after=(older[0].cursor, older[0].copy_key)
        ),
    )
    assert older[0].copy_key not in [r.copy_key for r in after]
    backdate(pg_env, rows[2].copy_key, dt.timedelta(days=40))
    now = dt.datetime.now(dt.UTC)
    idle = run(
        world,
        lambda s: copies.idle_page(
            s,
            world,
            unused_before=now - dt.timedelta(days=30),
            failed_before=now - dt.timedelta(days=1),
        ),
    )
    assert rows[2].copy_key in [r.copy_key for r in idle]
    assert rows[0].copy_key not in [r.copy_key for r in idle]
    assert run(world, lambda s: copies.delete_copies(s, world, [rows[2].copy_key])) == 1


def test_a_failed_row_needs_its_reason_and_a_picture_row_has_no_ledger_stamp(
    pg_env: Any, world: uuid.UUID, photo_key: int
) -> None:
    row, _ = run(world, lambda s: copies.get_or_create(s, world, photo_key=photo_key, **KEY))
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                "UPDATE outbound_copies SET state = 'failed' WHERE copy_key = %s", (row.copy_key,)
            )
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                "UPDATE outbound_copies SET ledger_stamp = 'x' WHERE copy_key = %s", (row.copy_key,)
            )
