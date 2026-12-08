"""``upsert_returning`` against PostgreSQL 18: the rows it answers and the rows it leaves alone.

The statement sends its rows as one JSON parameter (``jsonb_to_recordset``); these tests prove the
behaviour every ``store_states`` writer relies on: a conflict updates only a row that differs, ``old``
is NULL for an insert, rows come back in the order given, array, NULL, uuid and timestamp columns
round-trip, and a repeated key writes once.
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import _storage_seed as seed
import psycopg
import pytest
from _research_seed import make_project
from sqlalchemy import text

from src.db.models.item_state import BoxStateRow, ItemStateRow
from src.db.repos import upserts
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fixtures.postgres import PgDatabase

pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

NOW = dt.datetime(2026, 11, 21, 12, 0, 0, tzinfo=dt.UTC)
BOX_RETURNING = {
    'k': 'new.item_key',
    'was': 'old.state',
    'now': 'new.state',
    'was_absent': 'old.box_row_key',
}


class World:
    def __init__(self, project: uuid.UUID, photo: int, items: list[int]):
        self.project, self.photo, self.items = project, photo, items


@pytest.fixture
def world(pg: PgDatabase) -> World:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'upsert-{uuid.uuid4().hex[:8]}')
        photo = seed.photo(conn, project, 'p0')
        items = [seed.item(conn, project, photo, f'i{n}') for n in range(8)]
    return World(project, photo, items)


@asynccontextmanager
async def session_of(project: uuid.UUID) -> AsyncIterator[Any]:
    async with async_session_factory()() as session, project_tx(session, project):
        yield session


def box(world: World, n: int, **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        'project_id': world.project,
        'item_key': world.items[n],
        'box_id': 'b1',
        'box_key': None,
        'bbox': [0.1, 0.2, 0.3, 0.4],
        'state': 'accepted',
        'score': None,
        'text': None,
        'ordinal': 0,
        'detected_at': NOW,
    }
    row.update(over)
    return row


async def put(world: World, rows: list[dict[str, Any]]) -> list[Any]:
    async with session_of(world.project) as session:
        return await upserts.upsert_returning(
            session, BoxStateRow, rows, key=('item_key', 'box_id'), returning=BOX_RETURNING
        )


async def stored(world: World) -> list[Any]:
    async with session_of(world.project) as session:
        return (
            await session.execute(
                text(
                    'SELECT item_key, bbox, score, text, detected_at, ordinal FROM box_state '
                    'ORDER BY item_key'
                )
            )
        ).all()


async def test_an_insert_answers_every_row_in_order_with_no_old_row(world: World) -> None:
    order = [5, 1, 3]
    rows = await put(world, [box(world, n) for n in order])
    assert [r.k for r in rows] == [world.items[n] for n in order]
    assert all(r.was is None and r.was_absent is None and r.now == 'accepted' for r in rows)


async def test_a_conflict_updates_only_a_row_that_differs(world: World) -> None:
    await put(world, [box(world, 0), box(world, 1)])
    rows = await put(world, [box(world, 0), box(world, 1, state='rejected')])
    assert [(r.k, r.was, r.now) for r in rows] == [(world.items[1], 'accepted', 'rejected')]
    assert [r.state for r in await _states(world)] == ['accepted', 'rejected']


async def _states(world: World) -> list[Any]:
    async with session_of(world.project) as session:
        return (await session.execute(text('SELECT state FROM box_state ORDER BY item_key'))).all()


async def test_a_second_identical_write_answers_nothing(world: World) -> None:
    rows = [box(world, n) for n in range(4)]
    await put(world, rows)
    assert await put(world, rows) == []


async def test_no_rows_answers_nothing_and_writes_nothing(world: World) -> None:
    assert await put(world, []) == []
    assert await stored(world) == []


async def test_null_array_and_timestamp_columns_round_trip(world: World) -> None:
    await put(
        world,
        [
            box(world, 0, score=0.5, text='abc', bbox=[0.0, 0.25, 0.5, 1.0]),
            box(world, 1, score=None, text=None, detected_at=None),
        ],
    )
    first, second = await stored(world)
    assert (first.bbox, first.score, first.text, first.detected_at) == (
        [0.0, 0.25, 0.5, 1.0],
        0.5,
        'abc',
        NOW,
    )
    assert (second.bbox, second.score, second.text, second.detected_at) == (
        [0.1, 0.2, 0.3, 0.4],
        None,
        None,
        None,
    )


async def test_a_repeated_key_writes_once_and_the_last_row_wins(world: World) -> None:
    rows = await put(world, [box(world, 0, state='accepted'), box(world, 0, state='rejected')])
    assert [r.now for r in rows] == ['rejected']
    assert len(await stored(world)) == 1


async def test_more_rows_than_one_chunk_are_all_written(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(upserts, 'RETURNING_CHUNK', 3)
    rows = await put(world, [box(world, n) for n in range(8)])
    assert [r.k for r in rows] == world.items
    assert len(await stored(world)) == 8


async def test_a_uuid_array_column_and_a_compare_free_column(world: World) -> None:
    imports = [uuid.uuid4(), uuid.uuid4()]

    def item(n: int, stamp: dt.datetime, ids: list[uuid.UUID] | None) -> dict[str, Any]:
        return {
            'item_key': world.items[n],
            'project_id': world.project,
            'photo_key': world.photo,
            'crop_id': seed.wire(world.project, f'i{n}'),
            'bbox': [0, 0, 1, 1],
            'area': 1.0,
            'rank': 1,
            'geometry_source': 'detector',
            'geometry_revision': 0,
            'region_revision': 0,
            'import_ids': ids,
            'created_at': NOW,
            'updated_at': stamp,
        }

    async def write(rows: list[dict[str, Any]]) -> list[Any]:
        async with session_of(world.project) as session:
            return await upserts.upsert_returning(
                session,
                ItemStateRow,
                rows,
                key=('item_key',),
                no_compare=('updated_at',),
                returning={'k': 'new.item_key', 'was': 'old.item_key'},
            )

    assert len(await write([item(0, NOW, imports), item(1, NOW, None)])) == 2
    later = NOW + dt.timedelta(hours=1)
    assert (
        await write([item(0, later, imports), item(1, later, None)]) == []
    )  # a stamp alone is no change
    changed = await write([item(0, later, imports[:1])])
    assert [(r.k, r.was) for r in changed] == [(world.items[0], world.items[0])]
    async with session_of(world.project) as session:
        got = (
            await session.execute(text('SELECT import_ids FROM item_state ORDER BY item_key'))
        ).all()
    assert [r.import_ids for r in got] == [imports[:1], None]
