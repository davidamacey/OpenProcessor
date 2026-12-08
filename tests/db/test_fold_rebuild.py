"""``rebuild_states`` against PostgreSQL 18 (pending the wave run).

A dropped state comes back identical (``detector_analyser_id`` included); a rebuild that runs while people
label loses no claim and leaves a state a second rebuild finds right; the chunk's statements read by the
primary key range of ``items`` and by ``item_key = ANY(:keys)`` with no sequential scan (15b section 3,
INTERFACE section 10.8). With ``OP_CH2_SEED_PROJECT`` the plan test captures a chunk of that project's
own rebuild (rolled back, nothing written) so a real sequential scan shows; otherwise it builds a
project of 100,000 objects beside another's. The planner keeps its defaults either way.
"""

from __future__ import annotations

import asyncio
import os
import random
import re
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import _storage_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from _item_read_support import new_project, seed_plan_world
from _library_gf_seed import builder_for, library_photos, library_project
from _research_seed import make_project
from sqlalchemy import event, text

from src.db.repos.photo_state import store_photo_states
from src.db.session import async_session_factory, project_tx
from src.domain import claim_builders
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import ExclusionDecision
from src.domain.fold_state import FoldSettings
from src.domain.results import DEFAULT_PRECEDENCE
from src.services.record import human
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


async def test_two_key_ranges_rebuild_the_whole_project_and_the_bound_is_inclusive(
    world: World,
) -> None:
    bound = world.items[5]  # the last item of the third photo
    low = await rebuild_states(
        lambda: _session(world.project), world.project, CONTEXT, through_key=bound
    )
    assert (low.items_seen, low.last_key) == (6, bound)
    async with _session(world.project) as s:
        held = [r[0] for r in await s.execute(text('SELECT item_key FROM item_state ORDER BY 1'))]
    assert held == world.items[:6]
    high = await rebuild_states(
        lambda: _session(world.project), world.project, CONTEXT, after_key=bound
    )
    assert high.items_seen == len(world.items) - 6
    assert len((await _state(world.project))['item_state']) == len(world.items)
    assert await rebuild(world.project) == 0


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
    """``(connection, project id)``: the harness project of the gate, or one of 100,000 objects
    beside another's."""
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
        project = seed_plan_world(conn)
        # a chunk of 1,000 keys joins its photos by hash against a table of 200,000 rows (cost is
        # level there); a library's photo table is far larger, which this filler stands for
        conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, '
            "height, frame, decode_route, source) SELECT %s, gen_random_uuid(), decode(repeat('00', "
            "16), 'hex'), 'f' || g, 1, 1, 1, 1, 'x', 'camera' FROM generate_series(1, 1000000) g",
            (new_project(conn),),
        )
        conn.execute('VACUUM ANALYZE photos')
        # a detector box for every object, as the families the rebuild folds back are read
        conn.execute(
            'INSERT INTO detections (project_id, photo_key, item_key, analyser_id, bbox, class_name, '
            "confidence) SELECT project_id, photo_key, item_key, %s, '{0,0,1,1}'::real[], 'car', "
            '0.9 FROM item_state ON CONFLICT DO NOTHING',
            (seed.analyser(conn),),
        )
        det = seed.analyser(conn)
        for sql in (
            (
                'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, '
                "class_name, outcome) SELECT item_key, project_id, 'vlm', %s, 'car', 'matched' "
                'FROM item_state'
            ),
            (
                'INSERT INTO item_region_results (item_key, project_id, analyser_id, status) '
                "SELECT item_key, project_id, %s, 'detected' FROM item_state"
            ),
            (
                'INSERT INTO region_boxes (project_id, item_key, box_id, analyser_id, '
                "region_seq, bbox, state) SELECT project_id, item_key, 'b1', %s, 1, "
                "'{0,0,1,1}'::real[], 'proposed' FROM item_state"
            ),
        ):
            conn.execute(sql + ' ON CONFLICT DO NOTHING', (det,))
        conn.execute(
            'INSERT INTO box_texts (box_key, project_id, reader, analyser_id, text) '
            "SELECT box_key, project_id, 'ocr', %s, 'abc' FROM region_boxes ON CONFLICT DO NOTHING",
            (det,),
        )
        # the library's other boxes and their texts (foreign keys off for this filler only): a chunk
        # reads its texts through region_boxes, and at 200,000 texts a hash join is level in cost
        conn.execute('SET session_replication_role = replica')
        filler = new_project(conn)
        conn.execute(
            'INSERT INTO region_boxes (project_id, item_key, box_id, analyser_id, region_seq, bbox, '
            "state) SELECT %s, 50000000 + g, 'b1', %s, 1, '{0,0,1,1}'::real[], 'proposed' "
            'FROM generate_series(1, 1000000) g',
            (filler, det),
        )
        conn.execute(
            'INSERT INTO box_texts (box_key, project_id, reader, analyser_id, text) '
            "SELECT box_key, project_id, 'ocr', %s, 'abc' FROM region_boxes WHERE project_id = %s",
            (det, filler),
        )
        conn.execute('SET session_replication_role = DEFAULT')
        # a registry of 1,000 classes for each of the two projects
        conn.execute(
            'INSERT INTO class_registries (project_id, next_class_id) '
            'SELECT DISTINCT project_id, 1000 FROM item_state ON CONFLICT DO NOTHING'
        )
        conn.execute(
            'INSERT INTO project_classes (project_id, class_id, name, name_key) '
            "SELECT p, g, 'c' || g, 'c' || g FROM (SELECT DISTINCT project_id AS p FROM item_state) q, "
            'generate_series(0, 999) g ON CONFLICT DO NOTHING'
        )
        # and 400 other deployments' registries of 50 classes (foreign keys off for the filler)
        conn.execute('SET session_replication_role = replica')
        conn.execute(
            'INSERT INTO project_classes (project_id, class_id, name, name_key) '
            "SELECT p, g, 'c' || g, 'c' || g FROM (SELECT gen_random_uuid() AS p FROM "
            'generate_series(1, 400)) q, generate_series(0, 49) g'
        )
        conn.execute('SET session_replication_role = DEFAULT')
        conn.execute('ANALYZE')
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
        plan = '\n'.join(
            r[0] for r in app_explain(conn, 'EXPLAIN ' + statement, parameters).fetchall()
        )
        # a scan of a small control table (the analyser catalog, a project's cluster activation) is
        # right; any table of more than 1,000 estimated rows is read through an index
        scans = re.findall(r'Seq Scan on (\w+)\s+\(cost=[\d.]+\.\.[\d.]+ rows=(\d+)', plan)
        large = [name for name, rows in scans if int(rows) > 1000]
        assert not large, f'{statement}\n{plan}'
        if 'FROM items' in statement and 'item_key >' in statement:
            assert 'pk_items' in plan, plan


EXCLUSION_CLAIMS = 1_000
EXCLUSION_PHOTOS = 12
EXCLUSION_RULES = 3


async def test_a_thousand_random_exclusion_claims_rebuild_to_the_same_decisions(
    pg: PgDatabase,
) -> None:
    """Forced and released decisions under three rules, a tenth of the operations undone; the
    ``photo_exclusions`` rows dropped and refolded from the claims alone are the rows the writers
    left."""
    rng = random.Random(20261124)
    project = library_project(pg, 'excl-rebuild')
    photos = await library_photos(project, EXCLUSION_PHOTOS)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rules = [
            row[0]
            for row in conn.execute(
                'INSERT INTO exclusion_rules (project_id, subject_kind, subject, level, revision) '
                "SELECT %s, 'text', jsonb_build_object('text', 'r' || i), 'hide', 1 "
                'FROM generate_series(1, %s) i RETURNING rule_id',
                (project, EXCLUSION_RULES),
            ).fetchall()
        ]
    written = 0
    while written < EXCLUSION_CLAIMS:
        kind = rng.choice((ClaimKind.EXCLUSION_FORCED, ClaimKind.EXCLUSION_RELEASED))
        keys = rng.sample(photos, rng.randint(1, EXCLUSION_PHOTOS))
        done = await human.run_gallery_act(
            project,
            kind='annotate',
            params={},
            photo_keys=keys,
            build_for=builder_for(kind, ExclusionDecision(rule_id=rng.choice(rules))),
        )
        written += len(keys)
        if rng.random() < 0.1:
            await human.undo_gallery_operation(project, done.op_id)

    def decisions() -> list[tuple[Any, ...]]:
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            return conn.execute(
                'SELECT photo_key, rule_key, decision FROM photo_exclusions '
                'WHERE project_id = %s ORDER BY 1, 2',
                (project,),
            ).fetchall()

    before = decisions()
    assert before
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM photo_exclusions WHERE project_id = %s', (project,))
    assert decisions() == []
    async with _session(project) as s:
        await store_photo_states(s, project, photos)
    assert decisions() == before
