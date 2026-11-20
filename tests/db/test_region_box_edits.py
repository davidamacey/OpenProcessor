"""A person's box edits against a real PostgreSQL (pending the wave run: needs PostgreSQL 18).

The behaviour tests write through the services the routes call (``write_one``) on a project with
one detected item and one machine box, folded: a stale ``expected_region_revision`` is refused under
the item lock and leaves no operation row behind; a box the person deletes loses its vector row; a
box that exists only through a claim has no vector subject. The plan tests (rule 9 of the lane
rules) read the two statements this lane added and the statements of the edit's own path (the item
lock, the revision read, the claim append) and hold no sequential scan of ``items``, ``item_state``,
``box_state`` or ``claims``; the gate runs them at the chapter's size (``ANALYZE`` first, and with
``OP_CH2_SEED_PROJECT`` against the harness project, as ``test_state_plans.py``).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import _storage_seed as seed
import psycopg
import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos.box_vector_sync import (
    boxes_without_current_vector_sql,
    drop_vectors_of_dropped_boxes_sql,
)
from src.db.repos.reindex_reads import EMBEDDED_BOX_STATES
from src.db.session import async_session_factory, project_tx
from src.services.curation.region_box_edits import patch_builder, put_builder
from src.services.curation.region_writes import write_one
from src.services.record.apply import apply
from src.services.record.context import fold_context


pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

SCRATCH = 'public.zz_box_vectors'
BOX = '{0.2,0.2,0.4,0.4}'


class Edited:
    def __init__(self, pg: Any, project: uuid.UUID, item: int, box_key: int) -> None:
        self.pg = pg
        self.project = project
        self.item = item
        self.box_key = box_key
        self.crop = seed.wire(project, 'i0').hex

    def one(self, sql: str, *params: Any) -> Any:
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            row = conn.execute(sql, params).fetchone()
        return None if row is None else row[0]

    def revision(self) -> int:
        return self.one('SELECT region_revision FROM item_state WHERE item_key = %s', self.item)

    def boxes(self) -> int:
        return self.one('SELECT count(*) FROM box_state WHERE item_key = %s', self.item)

    def operations(self) -> int:
        return self.one('SELECT count(*) FROM label_operations WHERE project_id = %s', self.project)

    def vectors(self) -> int:
        return self.one(f'SELECT count(*) FROM {SCRATCH}')


def _fold(project: uuid.UUID, keys: list[int]) -> None:
    async def run() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            await apply(
                session, project, item_keys=keys, context=await fold_context(session, project)
            )

    asyncio.run(run())


@pytest.fixture
def edited(pg_env: Any, world: uuid.UUID) -> Edited:
    """One detected item with a machine box ``b1`` (accepted) that has a vector row, folded."""
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            f'CREATE TABLE IF NOT EXISTS {SCRATCH} (subject_key bigint PRIMARY KEY, '
            'project_id uuid NOT NULL, input_rev integer NOT NULL, embedding real[])'
        )
        conn.execute(f'TRUNCATE {SCRATCH}')
        det = seed.analyser(conn, name='primary')
        photo = seed.photo(conn, world, 'p0')
        item = seed.item(conn, world, photo, 'i0')
        seed.detection(conn, world, photo, item, det)
        row = conn.execute(
            'INSERT INTO region_boxes (project_id, item_key, box_id, analyser_id, region_seq, '
            "bbox, state) VALUES (%s, %s, 'b1', %s, 1, %s::real[], 'accepted') RETURNING box_key",
            (world, item, det, BOX),
        ).fetchone()
        assert row is not None
        box_key = row[0]
        conn.execute(
            f'INSERT INTO {SCRATCH} VALUES (%s, %s, 0, %s::real[])', (box_key, world, '{1,2}')
        )
    _fold(world, [item])
    return Edited(pg_env, world, item, box_key)


def _delete_every_box(edited: Edited, expected: int | None = None) -> Any:
    return asyncio.run(
        write_one(
            edited.crop,
            kind='region_edit',
            writer='human:set_crop_regions',
            params={},
            make=lambda op_id: put_builder(
                [], frame='source', whole_set_status=None, expected_revision=expected, op_id=op_id
            ),
        )
    )


def test_a_deleted_box_keeps_no_vector_row(edited: Edited) -> None:
    assert (edited.boxes(), edited.vectors()) == (1, 1)
    _delete_every_box(edited)
    assert edited.boxes() == 0
    with psycopg.connect(edited.pg.conninfo('super'), autocommit=True) as conn:
        dropped = conn.execute(
            drop_vectors_of_dropped_boxes_sql(SCRATCH)
            .replace(':items', '%(items)s')
            .replace(':states', '%(states)s'),
            {'items': [edited.item], 'states': list(EMBEDDED_BOX_STATES)},
        ).rowcount
    assert dropped == 1, 'the box is gone from box_state, so its vector row goes'
    assert edited.vectors() == 0


def test_a_rejected_box_loses_its_vector_and_an_accepted_one_keeps_it(edited: Edited) -> None:
    with psycopg.connect(edited.pg.conninfo('super'), autocommit=True) as conn:
        params = {'items': [edited.item], 'states': list(EMBEDDED_BOX_STATES)}
        sql = (
            drop_vectors_of_dropped_boxes_sql(SCRATCH)
            .replace(':items', '%(items)s')
            .replace(':states', '%(states)s')
        )
        assert conn.execute(sql, params).rowcount == 0, 'an accepted box keeps its vector'
    asyncio.run(
        write_one(
            edited.crop,
            kind='region_edit',
            writer='human:patch_crop_region_box',
            params={},
            make=lambda op_id: patch_builder(
                'b1', state='rejected', text=None, expected_revision=None, op_id=op_id
            ),
        )
    )
    with psycopg.connect(edited.pg.conninfo('super'), autocommit=True) as conn:
        assert conn.execute(sql, params).rowcount == 1


def test_a_stale_revision_is_refused_under_the_lock_and_leaves_no_operation(
    edited: Edited,
) -> None:
    revision = edited.revision()
    _delete_every_box(edited)  # the first editor wins: the revision grows
    assert edited.revision() > revision
    operations = edited.operations()
    with pytest.raises(RequestRejectedError) as refused:
        _delete_every_box(edited, expected=revision)  # the second still holds the old one
    assert refused.value.status_code == 409
    assert refused.value.detail['error'] == 'region_conflict'
    assert refused.value.detail['current_region_revision'] == edited.revision()
    assert edited.operations() == operations, 'a refusal rolls its operation row back'


def test_a_box_drawn_by_the_person_has_no_vector_subject(edited: Edited) -> None:
    asyncio.run(
        write_one(
            edited.crop,
            kind='region_edit',
            writer='human:set_crop_regions',
            params={},
            make=lambda op_id: put_builder(
                [{'box_id': 'b1'}, {'bbox_norm': (0.5, 0.5, 0.7, 0.7)}],
                frame='source',
                whole_set_status=None,
                expected_revision=None,
                op_id=op_id,
            ),
        )
    )
    assert edited.boxes() == 2
    keyed = edited.one(
        'SELECT count(*) FROM box_state WHERE item_key = %s AND box_key IS NOT NULL', edited.item
    )
    assert keyed == 1, 'only the machine box has an identity row to key a vector on'


# --- plans -------------------------------------------------------------------------------------


def _plan(conn: Any, sql: str, params: dict[str, Any]) -> str:
    named = sql
    for name in params:
        named = named.replace(f':{name}', f'%({name})s')
    named = named.replace('CAST(%(items)s AS bigint[])', '%(items)s::bigint[]')
    return '\n'.join(r[0] for r in conn.execute('EXPLAIN ' + named, params).fetchall())


@pytest.fixture
def planner(edited: Edited):
    with psycopg.connect(edited.pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('ANALYZE')
        conn.execute('SET enable_seqscan = off')
        yield conn, edited


def test_the_missing_vector_read_uses_the_item_and_primary_key_indexes(planner) -> None:
    conn, edited = planner
    plan = _plan(
        conn,
        boxes_without_current_vector_sql(SCRATCH),
        {'project': edited.project, 'items': [edited.item], 'states': list(EMBEDDED_BOX_STATES)},
    )
    assert 'uq_box_state_item_box' in plan, plan
    assert 'zz_box_vectors_pkey' in plan, plan
    assert 'Seq Scan' not in plan, plan


def test_the_drop_of_dropped_boxes_reaches_boxes_by_item_and_vectors_by_key(planner) -> None:
    conn, edited = planner
    plan = _plan(
        conn,
        drop_vectors_of_dropped_boxes_sql(SCRATCH),
        {'items': [edited.item], 'states': list(EMBEDDED_BOX_STATES)},
    )
    assert 'uq_region_boxes_item_box' in plan, plan
    assert 'Seq Scan' not in plan, plan


def test_the_edit_s_own_reads_hold_no_scan_of_items_or_claims(planner) -> None:
    conn, edited = planner
    photo = conn.execute(
        'SELECT photo_key FROM items WHERE item_key = %s', (edited.item,)
    ).fetchone()[0]
    for sql in (
        'SELECT item_key FROM items WHERE project_id = %(p)s AND crop_id = ANY(%(k)s::uuid[])',
        'SELECT item_key FROM items WHERE item_key = ANY(%(i)s::bigint[]) ORDER BY item_key FOR UPDATE',
        'SELECT region_revision FROM item_state WHERE item_key = ANY(%(i)s::bigint[])',
        'SELECT claim_id FROM claims WHERE photo_key = ANY(%(ph)s::bigint[]) ORDER BY claim_id',
    ):
        plan = '\n'.join(
            r[0]
            for r in conn.execute(
                'EXPLAIN ' + sql,
                {
                    'p': edited.project,
                    'k': [uuid.UUID(edited.crop)],
                    'i': [edited.item],
                    'ph': [photo],
                },
            ).fetchall()
        )
        assert 'Seq Scan' not in plan, f'{sql}\n{plan}'
