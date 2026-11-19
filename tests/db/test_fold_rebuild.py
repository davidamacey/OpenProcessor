"""``rebuild_states`` against PostgreSQL 18 (pending the wave run).

A dropped state comes back identical (``detector_analyser_id`` included); a rebuild that runs while people
label loses no claim and leaves a state a second rebuild finds right; the chunk's statements read by the
primary key range of ``items`` and by ``item_key = ANY(:keys)`` with no sequential scan (15b section 3,
INTERFACE section 10.8). With ``OP_CH2_SEED_PROJECT`` the plan test captures a chunk of that project's
own rebuild (rolled back, nothing written) so a real sequential scan shows; otherwise it builds a small
project and sets ``enable_seqscan = off``.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import _storage_seed as seed
import psycopg
import pytest
from _research_seed import make_project
from sqlalchemy import event, text

from src.db.session import async_session_factory, project_tx
from src.domain import claim_builders
from src.domain.fold_state import FoldSettings
from src.domain.results import DEFAULT_PRECEDENCE
from src.services.record.apply import FoldContext, apply
from src.services.record.rebuild import rebuild_states


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fixtures.postgres import PgDatabase

pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')
CONTEXT = FoldContext(FoldSettings('primary', DEFAULT_PRECEDENCE), lambda _readings: None)
BOXES = ((0.1, 0.1, 0.3, 0.5), (0.1, 0.1, 0.4, 0.5))
STATE_TABLES = ('item_state', 'box_state')


class World:
    def __init__(self, project: uuid.UUID, photos: list[int], items: list[int], crops: list[str]):
        self.project, self.photos, self.items, self.crops = project, photos, items, crops

    def view(self, n: int) -> claim_builders.ItemView:
        """The item as a person sees it: a label confirms the box shown, so it is the detector's own."""
        box = BOXES[n % 2]
        return claim_builders.ItemView(self.crops[n], self.photos[n], 1, box, box)


@pytest.fixture
def world(pg: PgDatabase) -> World:
    """A project with a class registry and six photos of two items each, every item detected."""
    slug = f'rebuild-{uuid.uuid4().hex[:8]}'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, slug)
        conn.execute(
            'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 1)', (project,)
        )
        conn.execute(
            'INSERT INTO project_classes (project_id, class_id, name, name_key) '
            "VALUES (%s, 0, 'car', 'car')",
            (project,),
        )
        detector = seed.analyser(conn, name='primary')
        photos, items, crops = [], [], []
        for n in range(6):
            ph = seed.photo(conn, project, f'p{n}')
            for m in range(2):
                it = seed.item(conn, project, ph, f'i{n}-{m}')
                seed.detection(conn, project, ph, it, detector, box=f'{{0.1,0.1,0.{3 + m},0.5}}')
                photos.append(ph)
                items.append(it)
                crops.append(seed.wire(project, f'i{n}-{m}').hex)
    return World(project, photos, items, crops)


@asynccontextmanager
async def _session(project: uuid.UUID) -> AsyncIterator[Any]:
    async with async_session_factory()() as session, project_tx(session, project):
        yield session


async def rebuild(project: uuid.UUID) -> int:
    return (await rebuild_states(lambda: _session(project), project, CONTEXT)).rows_written


async def _state(project: uuid.UUID) -> dict[str, list[tuple[Any, ...]]]:
    """Every row of both state tables, without the write time, in key order."""
    out: dict[str, list[tuple[Any, ...]]] = {}
    async with _session(project) as s:
        for table in STATE_TABLES:
            cols = [
                r[0]
                for r in await s.execute(
                    text(
                        'SELECT column_name FROM information_schema.columns '
                        'WHERE table_name = :t AND column_name <> ALL(:skip) ORDER BY ordinal_position'
                    ),
                    {'t': table, 'skip': ['updated_at', 'box_key']},
                )
            ]
            rows = await s.execute(text(f'SELECT {", ".join(cols)} FROM {table} ORDER BY 1, 2'))  # nosec B608 names read from the catalog
            out[table] = [tuple(r) for r in rows]
    return out


async def test_a_dropped_state_comes_back_identical(world: World) -> None:
    assert await rebuild(world.project) > 0
    before = await _state(world.project)
    assert len(before['item_state']) == len(world.items)
    assert all(r for r in before['item_state'])
    async with _session(world.project) as s:
        await s.execute(
            text('DELETE FROM item_state')
        )  # box_state goes with it (ON DELETE CASCADE)
    assert (await _state(world.project))['item_state'] == []
    await rebuild(world.project)
    assert await _state(world.project) == before
    assert await rebuild(world.project) == 0  # a state that is right is not written again


async def test_a_dropped_detector_column_is_filled_again(world: World) -> None:
    await rebuild(world.project)
    async with _session(world.project) as s:
        stored = (
            await s.execute(text('SELECT item_key, detector_analyser_id FROM item_state'))
        ).all()
        assert all(r.detector_analyser_id is not None for r in stored)
        await s.execute(text('UPDATE item_state SET detector_analyser_id = NULL'))
    assert await rebuild(world.project) == len(world.items)
    async with _session(world.project) as s:
        again = (
            await s.execute(text('SELECT item_key, detector_analyser_id FROM item_state'))
        ).all()
    assert sorted(map(tuple, again)) == sorted(map(tuple, stored))


async def test_a_rebuild_during_labelling_loses_no_claim(world: World) -> None:
    await rebuild(world.project)
    op = uuid.uuid4()

    async def label() -> None:
        for n in range(len(world.items)):
            async with _session(world.project) as s:
                drafts = claim_builders.label(
                    world.view(n), class_name='car', class_id_hint=0, op_id=str(op)
                )
                await apply(
                    s, world.project, claims=drafts, item_keys=[world.items[n]], context=CONTEXT
                )

    async with asyncio.timeout(120), asyncio.TaskGroup() as group:
        group.create_task(label())
        for _ in range(3):
            group.create_task(rebuild(world.project))
    async with _session(world.project) as s:
        held = (
            await s.execute(text('SELECT count(*) FROM claims WHERE op_id = :op'), {'op': op})
        ).scalar_one()
    assert held == len(world.items)
    assert await rebuild(world.project) == 0  # the state the race left is the fold of the record


@pytest.fixture(scope='module')
def planner(pg: PgDatabase) -> Any:
    """``(connection, project id)``: the harness project of the gate, or a small one of our own."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            yield conn, row[0]
            return
        project = make_project(conn, f'plan-{uuid.uuid4().hex[:8]}')
        detector = seed.analyser(conn)
        for n in range(3):
            photo = seed.photo(conn, project, f'p{n}')
            seed.detection(conn, project, photo, seed.item(conn, project, photo, f'i{n}'), detector)
        conn.execute('ANALYZE')
        conn.execute('SET enable_seqscan = off')
        yield conn, project


async def _captured_chunk(project: uuid.UUID) -> list[tuple[str, Any]]:
    """Every statement one chunk of the rebuild sends (the transaction is rolled back)."""
    seen: list[tuple[str, Any]] = []

    @asynccontextmanager
    async def rolled_back() -> AsyncIterator[Any]:
        async with _session(project) as session:
            engine = session.bind.sync_engine

            def record(_c: Any, _cur: Any, statement: str, parameters: Any, *_a: Any) -> None:
                seen.append((statement, parameters))

            event.listen(engine, 'before_cursor_execute', record)
            try:
                yield session
                await session.rollback()
            finally:
                event.remove(engine, 'before_cursor_execute', record)

    await rebuild_states(rolled_back, project, CONTEXT, stop=_once())
    return seen


def _once() -> Any:
    calls = iter((False, True))
    return lambda: next(calls, True)


async def test_the_chunk_reads_items_by_key_range_and_the_families_by_item_key(
    planner: Any,
) -> None:
    conn, project = planner
    statements = await _captured_chunk(project)
    reads = [(s, p) for s, p in statements if s.lstrip().upper().startswith('SELECT')]
    assert any('FROM items' in s and 'item_key >' in s for s, _ in reads)
    for statement, parameters in reads:
        plan = '\n'.join(r[0] for r in conn.execute('EXPLAIN ' + statement, parameters).fetchall())
        assert 'Seq Scan' not in plan, f'{statement}\n{plan}'
        if 'FROM items' in statement and 'item_key >' in statement:
            assert 'pk_items' in plan, plan
